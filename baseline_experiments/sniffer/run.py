"""Prepare POGER samples, extract proxy likelihoods, train and evaluate Sniffer."""
from __future__ import annotations
from provenance.archive import validate_code_identity, ensure_writable_run
from provenance.paths import resolve_config

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import time

# Generic data helpers are reused; no watermark class or detector is imported.
from colorfp_experiments.data import atomic_json, atomic_jsonl, fingerprint, load_groups, load_jsonl
from .features import align, extract_features, feature_names, fit_normalizer

HERE = Path(__file__).resolve().parent


def log(message):
    print(datetime.now(timezone.utc).isoformat(), message, flush=True)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def code_hashes():
    return {str(p.relative_to(HERE)): digest(p) for p in
            [Path(__file__), HERE / "features.py", HERE / "upstream/sniffer_ppl_calculation.py"]}


def read_run(directory):
    root = Path(directory).resolve()
    manifest = json.loads((root / "manifest.json").read_text())
    validate_code_identity(manifest["code_sha256"], code_hashes(), root / "manifest.json")
    return root, manifest, resolve_config(manifest["config"])


def prepare(args):
    ensure_writable_run(args.run_dir)
    cfg = resolve_config(json.loads(Path(args.config).read_text()))
    data = Path(cfg["dataset_dir"])
    groups = load_groups(data)
    for direction in ("QA2W", "W2QA"):
        official = load_groups(Path(cfg["ood_dir"]) / direction)
        for split, rows in official.items():
            domain = "QA" if (direction == "QA2W") == (split != "test") else "Writing"
            expected = {g["source_rows_sha256"] for g in groups[split] if domain_of(g["source"]) == domain}
            if {g["source_rows_sha256"] for g in rows} != expected:
                raise ValueError("Official OOD split does not match the multiclass domain subset")
    samples = {}
    for split, gs in groups.items():
        rows = load_jsonl(data / f"{split}.jsonl")
        samples[split] = [{"sample_id": f"{split}:{i:05d}", "group_id": gs[i//8]["group_id"],
                           "label": r["label"], "source": r["source"], "domain": domain_of(r["source"]),
                           "text": r["text"], "text_sha256": hashlib.sha256(r["text"].encode()).hexdigest()}
                          for i, r in enumerate(rows) if r["label"] in cfg["labels"]]
    manifest = {"config": cfg, "code_sha256": code_hashes(),
                "dataset_sha256": {s: digest(data / f"{s}.jsonl") for s in groups},
                "samples_sha256": {s: fingerprint(rows) for s, rows in samples.items()},
                "counts": {s: dict(Counter(r["label"] for r in rows)) for s, rows in samples.items()},
                "upstream": json.loads((HERE / "upstream/SOURCE_MANIFEST.json").read_text()),
                "exact_paper_reproduction": False}
    manifest["run_id"] = fingerprint(manifest)
    root = Path(args.run_dir)
    if (root / "manifest.json").exists() and json.loads((root / "manifest.json").read_text())["run_id"] != manifest["run_id"]:
        raise ValueError("Run directory already belongs to another experiment")
    atomic_json(root / "manifest.json", manifest)
    for split, rows in samples.items():
        atomic_jsonl(root / "samples" / f"{split}.jsonl", rows)
    log(f"PREPARED {root}: { {s:len(v) for s,v in samples.items()} }")


def domain_of(source):
    if source in ("Quora-SAID", "ELI5"):
        return "QA"
    if source in ("IELTS", "BBC-News"):
        return "Writing"
    raise ValueError(f"Unknown source {source}")


def load_samples(root, manifest, split):
    rows = load_jsonl(root / "samples" / f"{split}.jsonl")
    if fingerprint(rows) != manifest["samples_sha256"][split]:
        raise ValueError("Prepared sample file changed")
    return rows


def extract(args):
    ensure_writable_run(args.run_dir)
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, LlamaTokenizer
    root, manifest, cfg = read_run(args.run_dir)
    torch.set_num_threads(6)
    if not torch.cuda.is_available() or "A800" not in torch.cuda.get_device_name(0):
        raise RuntimeError("Select an A800 by CUDA_VISIBLE_DEVICES")
    spec = cfg["models"][args.model]
    marker = json.loads((Path(spec["path"]) / "COLORFP_DOWNLOAD.json").read_text())
    if marker["status"] != "complete" or marker["revision"] != spec["revision"]:
        raise ValueError("Proxy model download incomplete or wrong revision")
    if spec["tokenizer"] == "llama":
        tokenizer = LlamaTokenizer.from_pretrained(spec["path"], local_files_only=True, legacy=True)
    else:
        tokenizer = AutoTokenizer.from_pretrained(spec["path"], local_files_only=True, use_fast=True)
    tokenizer.padding_side = "right"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    log(f"LOADING {args.model}")
    model = AutoModelForCausalLM.from_pretrained(spec["path"], local_files_only=True,
                torch_dtype=torch.float16, low_cpu_mem_usage=True, attn_implementation="eager").to("cuda").eval()
    identity = {"run_id": manifest["run_id"], "model": args.model, "revision": marker["revision"],
                "files": sorted(marker["verified_files"], key=lambda x:x["file"]),
                "torch": str(torch.__version__), "dtype": cfg["dtype"], "batch_size": cfg["batch_size"],
                "device": torch.cuda.get_device_name(0)}
    identity["identity_sha256"] = fingerprint(identity)
    identity_path = root / "model_manifests" / (args.model + ".json")
    if identity_path.exists() and json.loads(identity_path.read_text()) != identity:
        raise ValueError("Proxy inference identity changed")
    atomic_json(identity_path, identity)
    for split in ("train", "val", "test"):
        rows = load_samples(root, manifest, split)
        for offset in range(0, len(rows), cfg["batch_size"]):
            batch = rows[offset:offset+cfg["batch_size"]]
            path = root / "raw" / args.model / split / f"batch_{offset:05d}.jsonl"
            if path.exists():
                saved = load_jsonl(path)
                if ([r["sample_id"] for r in saved] != [r["sample_id"] for r in batch]
                        or any(r["identity_sha256"] != identity["identity_sha256"] for r in saved)):
                    raise ValueError("Stale likelihood shard")
                continue
            inputs = tokenizer([r["text"] for r in batch], padding=True, truncation=True,
                               max_length=cfg["max_tokens"], return_tensors="pt").to("cuda")
            lengths = inputs.attention_mask.sum(dim=1).tolist()
            with torch.inference_mode():
                logits = model(**inputs, use_cache=False).logits
                # FP32 cross-entropy avoids FP16 underflow without changing weights.
                losses = torch.nn.functional.cross_entropy(logits[:, :-1, :].float().reshape(-1, logits.shape[-1]),
                         inputs.input_ids[:, 1:].reshape(-1), reduction="none").reshape(len(batch), -1).cpu()
            ids = inputs.input_ids.cpu()
            result = []
            for i, row in enumerate(batch):
                n = lengths[i]
                if n < 2:
                    raise ValueError(f"Too few model tokens: {row['sample_id']}")
                values = align(row["text"], ids[i, :n].tolist(), losses[i, :n-1].tolist(), tokenizer, spec["tokenizer"])
                result.append({"sample_id": row["sample_id"], "text_sha256": row["text_sha256"],
                               "identity_sha256": identity["identity_sha256"], **values})
            atomic_jsonl(path, result)
            del logits, losses, inputs
            if offset % (cfg["batch_size"]*25) == 0 or offset+len(batch) == len(rows):
                log(f"EXTRACTED {args.model} {split} {offset+len(batch)}/{len(rows)}")
    log(f"EXTRACTION_DONE {args.model}")


def raw_for(root, cfg, split, samples):
    from .features import aligned_arrays
    columns = []
    for name in cfg["models"]:
        identity = json.loads((root / "model_manifests" / f"{name}.json").read_text())["identity_sha256"]
        rows = [r for path in sorted((root / "raw" / name / split).glob("batch_*.jsonl")) for r in load_jsonl(path)]
        index = {r["sample_id"]:r for r in rows}
        if len(rows) != len(index) or set(index) != {r["sample_id"] for r in samples}:
            raise ValueError(f"Incomplete proxy likelihoods: {name}/{split}")
        for sample in samples:
            r = index[sample["sample_id"]]
            if r["text_sha256"] != sample["text_sha256"] or r["identity_sha256"] != identity:
                raise ValueError("Likelihood provenance mismatch")
        columns.append(index)
    result = {s["sample_id"]:[col[s["sample_id"]] for col in columns] for s in samples}
    for row in result.values():
        aligned_arrays(row)
    return result


def scenario_rows(rows, scenario, split):
    if scenario == "in_distribution":
        return rows
    source = "QA" if scenario == "QA2W" else "Writing"
    domain = source if split != "test" else ("Writing" if source == "QA" else "QA")
    return [r for r in rows if r["domain"] == domain]


def classification(truth, predicted, labels):
    from sklearn.metrics import precision_recall_fscore_support, accuracy_score, confusion_matrix
    p, r, f, n = precision_recall_fscore_support(truth, predicted, labels=labels, zero_division=0)
    return {"macro_f1": float(f.mean()), "accuracy": float(accuracy_score(truth, predicted)),
            "num_samples": len(truth), "labels": labels,
            "classes": {label:{"precision":float(p[i]), "recall":float(r[i]), "f1":float(f[i]), "support":int(n[i])}
                        for i,label in enumerate(labels)},
            "confusion_matrix": confusion_matrix(truth, predicted, labels=labels).tolist()}


def train(args):
    ensure_writable_run(args.run_dir)
    import numpy as np
    import torch
    root, manifest, cfg = read_run(args.run_dir)
    torch.set_num_threads(6)
    device = "cuda" if torch.cuda.is_available() and "A800" in torch.cuda.get_device_name(0) else "cpu"
    samples = {s:load_samples(root, manifest, s) for s in ("train", "val")}
    raw = {s:raw_for(root, cfg, s, rows) for s,rows in samples.items()}
    reports = {}
    for scenario in cfg["scenarios"]:
        torch.manual_seed(cfg["seed"])
        if device == "cuda":
            torch.cuda.manual_seed_all(cfg["seed"])
        labels = cfg["labels"]
        selected = {s:scenario_rows(rows, scenario, s) for s,rows in samples.items() if s in ("train", "val")}
        normalizer = fit_normalizer([raw["train"][r["sample_id"]] for r in selected["train"]])
        out = root / "results" / scenario
        atomic_json(out / "normalizer.json", {"training_means":normalizer,
                    "training_sample_ids":[r["sample_id"] for r in selected["train"]],
                    "feature_names":feature_names(list(cfg["models"]))})
        tensors = {}
        for split,rows in selected.items():
            features = np.stack([extract_features(raw[split][r["sample_id"]], normalizer) for r in rows])
            tensors[split] = (torch.tensor(features, device=device),
                             torch.tensor([labels.index(r["label"]) for r in rows], device=device))
        model = torch.nn.Sequential(torch.nn.Linear(tensors["train"][0].shape[1], 300),
                 torch.nn.Dropout(cfg["dropout"]), torch.nn.ReLU(), torch.nn.Linear(300, 300),
                 torch.nn.Dropout(cfg["dropout"]), torch.nn.ReLU(), torch.nn.Linear(300, len(labels))).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=cfg["learning_rate"])
        best_key, best_state, best_epoch = None, None, None
        curve = []
        log(f"TRAIN_START {scenario} train={len(selected['train'])} val={len(selected['val'])} device={device}")
        for epoch in range(1, cfg["epochs"]+1):
            model.train()
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.cross_entropy(model(tensors["train"][0]), tensors["train"][1])
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite training loss")
            loss.backward(); optimizer.step()
            if epoch % cfg["validation_interval"] == 0 or epoch == cfg["epochs"]:
                model.eval()
                with torch.inference_mode():
                    logits = model(tensors["val"][0])
                    val_loss = float(torch.nn.functional.cross_entropy(logits, tensors["val"][1]))
                    predicted = [labels[i] for i in logits.argmax(dim=1).cpu().tolist()]
                metrics = classification([r["label"] for r in selected["val"]], predicted, labels)
                key = (metrics["macro_f1"], -val_loss, -epoch)
                if best_key is None or key > best_key:
                    best_key, best_epoch = key, epoch
                    best_state = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
                curve.append({"epoch":epoch, "train_loss":float(loss), "val_loss":val_loss, "val_macro_f1":metrics["macro_f1"]})
                if epoch % 1000 == 0:
                    log(f"TRAIN {scenario} epoch={epoch} best_val_F1={best_key[0]:.6f}")
        # Freeze the checkpoint and all selection metadata before loading target test features.
        torch.save(best_state, out / "classifier.pt")
        atomic_json(out / "selection.json", {"best_epoch":best_epoch, "validation_macro_f1":best_key[0],
                    "curve":curve, "selection_split":"val", "seed":cfg["seed"],
                    "validation_sample_ids":[r["sample_id"] for r in selected["val"]]})
        model.load_state_dict(best_state); model.eval()
        if "test" not in samples:
            samples["test"] = load_samples(root, manifest, "test")
            raw["test"] = raw_for(root, cfg, "test", samples["test"])
        testing = scenario_rows(samples["test"], scenario, "test")
        features = np.stack([extract_features(raw["test"][r["sample_id"]], normalizer) for r in testing])
        with torch.inference_mode():
            logits = model(torch.tensor(features, device=device))
            predicted = [labels[i] for i in logits.argmax(dim=1).cpu().tolist()]
        metrics = classification([r["label"] for r in testing], predicted, labels)
        atomic_jsonl(out / "test_predictions.jsonl", [{"sample_id":r["sample_id"], "group_id":r["group_id"],
                    "source":r["source"], "true_label":r["label"], "predicted_label":pred}
                    for r,pred in zip(testing,predicted)])
        report = {"scenario":scenario, "run_id":manifest["run_id"], "test":metrics,
                  "best_epoch":best_epoch, "validation_macro_f1":best_key[0],
                  "train_n":len(selected["train"]), "val_n":len(selected["val"])}
        atomic_json(out / "metrics.json", report)
        reports[scenario] = report
        log(f"EVALUATED {scenario} test_macro_F1={metrics['macro_f1']:.6f}")
    atomic_json(root / "results/summary.json", reports)
    lines = ["# Sniffer — POGER 八分类黑盒设置复现", "",
             "使用 POGER 原始无水印文本；非 ColorFP 续写数据，不能直接与其三／五分类比较。", "",
             "| 场景 | Macro-F1 (%) | 相对域内变化 | Test N | 选中 epoch |", "|---|---:|---:|---:|---:|"]
    base = reports["in_distribution"]["test"]["macro_f1"]
    for name,r in reports.items():
        change = 100*(r["test"]["macro_f1"]/base-1) if base else None
        delta = f"{change:+.2f}%" if change is not None else "undefined"
        lines.append(f"| {name} | {100*r['test']['macro_f1']:.2f} | {delta} | {r['test']['num_samples']} | {r['best_epoch']} |")
    lines += ["", "| 类别 | In-Dist. F1 | QA→Writing F1 | Writing→QA F1 |", "|---|---:|---:|---:|"]
    for label in cfg["labels"]:
        lines.append("| " + label + " | " + " | ".join(f"{100*reports[s]['test']['classes'][label]['f1']:.2f}" for s in cfg["scenarios"]) + " |")
    lines += ["", "公开 Sniffer 字节对齐代码 + 公开 MLP 结构；缺失的特征后端按论文及公开字段重建。",
              "FP16 推理、FP32 交叉熵；模型 checkpoint、代码、数据划分及参数见 manifest 和 model_manifests。",
              "每个方向仅用源域 train 拟合归一化及分类器、源域 val 选 checkpoint；测试标签不参与选择。",
              "预处理和量化精度等细节无法确认与 POGER 完全一致，结果不是逐数值完全复现承诺。",
              "已知官方数据存在少量 train/val 和 train/test 原文重复，保持官方划分，未重排。", ""]
    (root / "results/RESULTS.md").write_text("\n".join(lines))
    log(f"COMPLETE {root / 'results/RESULTS.md'}")


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare"); p.add_argument("--run-dir", required=True)
    p.add_argument("--config", default=str(HERE / "protocol.json")); p.set_defaults(func=prepare)
    p = sub.add_parser("extract"); p.add_argument("--run-dir", required=True)
    p.add_argument("--model", required=True); p.set_defaults(func=extract)
    p = sub.add_parser("train"); p.add_argument("--run-dir", required=True); p.set_defaults(func=train)
    args = parser.parse_args(); args.func(args)


if __name__ == "__main__":
    main()

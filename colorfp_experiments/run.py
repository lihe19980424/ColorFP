"""Prepare, generate, score and evaluate ColorFP on the POGER group splits.

Run with python -m colorfp_experiments.run. Training is unnecessary for the
watermark detector. The official train groups are reserved, never used to tune
on test labels. Validation selects tau; test predictions include abstentions.
"""
from __future__ import annotations
from provenance.archive import validate_code_identity, ensure_writable_run
from provenance.paths import resolve_config

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import time

from .data import (SPLITS, assign_prompts, atomic_json, atomic_jsonl, filter_reason,
                   fingerprint, load_groups, load_jsonl, source_counts)
from .metrics import calibrate, evaluate_records

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = Path(__file__).with_name("protocol.json")


def log(message):
    print(datetime.now(timezone.utc).isoformat(), message, flush=True)


def code_hashes():
    paths = [ROOT / "watermark/colorfp/colorfp.py", ROOT / "watermark/colorfp/attribution.py",
             Path(__file__), Path(__file__).with_name("data.py"),
             Path(__file__).with_name("metrics.py")]
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def read_run(run_dir):
    root = Path(run_dir)
    manifest = json.loads((root / "manifest.json").read_text())
    validate_code_identity(manifest["code_sha256"], code_hashes(), root / "manifest.json")
    return root, manifest, resolve_config(manifest["config"])


def load_tokenizer(spec):
    spec = resolve_config(spec)
    from transformers import AutoConfig, AutoTokenizer, LlamaTokenizer
    if spec.get("tokenizer") == "llama":
        tokenizer = LlamaTokenizer.from_pretrained(spec["path"], local_files_only=True,
                                                  legacy=True)
        vocab_size = AutoConfig.from_pretrained(spec["path"], local_files_only=True).vocab_size
        outside = {word: index for word, index in tokenizer.get_vocab().items() if index >= vocab_size}
        if outside:
            # The public NousResearch mirror adds an orphan <pad>=32000 although
            # the original Llama-2 embeddings/SentencePiece vocabulary have 32000
            # entries. Use the unchanged original SentencePiece vocabulary; never
            # resize pretrained embeddings or silently drop arbitrary token IDs.
            if (spec["repo"] != "NousResearch/Llama-2-13b-chat-hf"
                    or outside != {"<pad>": vocab_size}
                    or tokenizer.sp_model.get_piece_size() != vocab_size):
                raise ValueError(f"Unsupported tokenizer/embedding mismatch: {outside}")
            tokenizer = LlamaTokenizer(
                vocab_file=str(Path(spec["path"]) / "tokenizer.model"),
                legacy=True, add_bos_token=True, add_eos_token=False,
                clean_up_tokenization_spaces=False, pad_token="<unk>")
    else:
        tokenizer = AutoTokenizer.from_pretrained(spec["path"], local_files_only=True,
                                                 use_fast=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def make_watermark(cfg, setting, model_id, tokenizer, model=None, device="cpu"):
    cfg = resolve_config(cfg)
    from transformers import AutoConfig
    from utils.transformers_config import TransformersConfig
    from watermark.colorfp import ColorFP, ColorFPConfig
    spec = cfg["models"][model_id]
    model_config = model.config if model is not None else AutoConfig.from_pretrained(
        spec["path"], local_files_only=True)
    tc = TransformersConfig(model, tokenizer, vocab_size=model_config.vocab_size, device=device)
    target = cfg["fingerprints"][setting][model_id]
    wc = ColorFPConfig(str(ROOT / "config/ColorFP.json"), tc,
                       num_bits=int(setting), num_models=1, fingerprint=target,
                       fingerprint_registry={model_id: target}, delta=cfg["delta"],
                       hash_key=cfg["hash_key"], z_threshold=4.0,
                       min_tokens=cfg["min_detection_tokens"],
                       temperature_inner=cfg["temperature"], exclude_special_tokens=True)
    return ColorFP(wc)


def prepare(args):
    ensure_writable_run(args.run_dir)
    cfg = resolve_config(json.loads(Path(args.config).read_text()))
    mode = args.prompt_mode or cfg["prompt_mode"]
    cfg["prompt_mode"] = mode
    cfg["original_prompts"] = args.original_prompts or cfg.get("original_prompts")
    if cfg["prefix_words"] < 1:
        raise ValueError("prefix_words must be positive")
    groups = load_groups(cfg["dataset_dir"])
    if args.limit_groups:
        groups = {split: rows[:args.limit_groups] for split, rows in groups.items()}
    groups = assign_prompts(groups, mode, cfg["prefix_words"], cfg["original_prompts"])
    dataset_hashes = {split: hashlib.sha256(
        (Path(cfg["dataset_dir"]) / f"{split}.jsonl").read_bytes()).hexdigest() for split in SPLITS}
    protocol = {
        "config": cfg, "dataset_sha256": dataset_hashes, "code_sha256": code_hashes(),
        "groups_sha256": fingerprint(groups), "limit_groups": args.limit_groups,
        "prompt_protocol": "human-prefix-continuation" if mode == "prefix" else "provided-original-prompts",
        "exact_paper_reproduction": False,
        "differences": [
            "Original ColorFP generation seeds, bias settings and raw outputs were not released.",
            "POGER does not specify the exact Alpaca checkpoint; a documented public candidate is used.",
            "The Llama-2 mirror's orphan added <pad> token is excluded by loading its original SentencePiece vocabulary.",
            "Refusal detection is an explicit heuristic, not the unpublished original filter.",
            "Prompt/group IDs are inferred from validated contiguous blocks of eight rows.",
        ] + (["Original questions are absent; the first 50 words of the human answer are used as continuation prompts."]
             if mode == "prefix" else []),
        "split_counts": {s: {"groups": len(rows), "sources": source_counts(rows)}
                         for s, rows in groups.items()},
    }
    protocol["run_id"] = fingerprint(protocol)
    root = Path(args.run_dir)
    if (root / "manifest.json").exists():
        previous = json.loads((root / "manifest.json").read_text())
        if previous["run_id"] != protocol["run_id"]:
            raise ValueError("Existing run uses another protocol; select a new run directory")
    atomic_json(root / "manifest.json", protocol)
    for split, rows in groups.items():
        atomic_jsonl(root / "groups" / f"{split}.jsonl", rows)
    log(f"PREPARED {root}: {protocol['split_counts']}; protocol={protocol['prompt_protocol']}")


def preflight(args):
    import torch
    import transformers
    cfg = resolve_config(json.loads(Path(args.config).read_text()))
    report = {"torch": torch.__version__, "transformers": transformers.__version__, "models": {}}
    for name, spec in cfg["models"].items():
        if args.models and name not in args.models:
            continue
        try:
            tokenizer = load_tokenizer(spec)
            result = {"path": spec["path"], "tokenizer_class": type(tokenizer).__name__,
                      "tokenizer_size": len(tokenizer)}
            marker = Path(spec["path"]) / "COLORFP_DOWNLOAD.json"
            if marker.exists():
                download = json.loads(marker.read_text())
                result.update(repo=download["repo"], revision=download["revision"],
                              download_status=download["status"])
            for setting in cfg["fingerprints"]:
                if name in cfg["fingerprints"][setting]:
                    result[setting + "_partition"] = make_watermark(
                        cfg, setting, name, tokenizer).utils.manifest
            report["models"][name] = result
        except Exception as exc:
            report["models"][name] = {"error": repr(exc)}
    if args.output:
        atomic_json(args.output, report)
    print(json.dumps(report, indent=2))


def shard_path(root, setting, model_id, split, index):
    return root / "generations" / setting / model_id / split / f"batch_{index:05d}.jsonl"


def generate(args):
    ensure_writable_run(args.run_dir)
    import torch
    from transformers import AutoModelForCausalLM, LogitsProcessorList, SuppressTokensLogitsProcessor
    root, manifest, cfg = read_run(args.run_dir)
    if not torch.cuda.is_available():
        raise RuntimeError("Use the tested A800 CUDA environment for full generation")
    if "A800" not in torch.cuda.get_device_name(0):
        raise RuntimeError("Select an A800 using CUDA_VISIBLE_DEVICES before launching")
    torch.set_num_threads(8)
    model_id = args.model
    spec = cfg["models"][model_id]
    marker = Path(spec["path"]) / "COLORFP_DOWNLOAD.json"
    if marker.exists() and json.loads(marker.read_text())["status"] != "complete":
        raise RuntimeError(f"Model download not complete: {model_id}")
    dtype = {"float16": torch.float16, "bfloat16": torch.bfloat16}[args.dtype]
    tokenizer = load_tokenizer(spec)
    log(f"LOADING {model_id} on {torch.cuda.get_device_name(0)}")
    model = AutoModelForCausalLM.from_pretrained(
        spec["path"], local_files_only=True, torch_dtype=dtype,
        low_cpu_mem_usage=True, attn_implementation="eager").to("cuda").eval()
    generation_identity = {"run_id": manifest["run_id"], "model_id": model_id,
                           "dtype": args.dtype, "batch_size": args.batch_size,
                           "torch": str(torch.__version__), "device": torch.cuda.get_device_name(0)}
    if marker.exists():
        download = json.loads(marker.read_text())
        generation_identity["weights"] = {"repo": download["repo"], "revision": download["revision"],
                                            "files": download["verified_files"]}
    else:
        generation_identity["weights"] = {"path": spec["path"], "files": [
            {"name": p.name, "size": p.stat().st_size, "mtime_ns": p.stat().st_mtime_ns}
            for p in sorted(Path(spec["path"]).glob("*.bin"))]}
    identity_hash = fingerprint(generation_identity)
    identity_file = root / "model_manifests" / f"{model_id}.json"
    if identity_file.exists() and json.loads(identity_file.read_text())["identity_sha256"] != identity_hash:
        raise ValueError("Generation identity changed; choose a new run directory")
    atomic_json(identity_file, {**generation_identity, "identity_sha256": identity_hash})
    for setting in args.settings:
        if model_id not in cfg["fingerprints"][setting]:
            continue
        wm = make_watermark(cfg, setting, model_id, tokenizer, model, "cuda")
        atomic_json(root / "partitions" / setting / f"{model_id}.json", wm.utils.manifest)
        processors = LogitsProcessorList()
        if wm.utils.invalid_output_ids.numel():
            processors.append(SuppressTokensLogitsProcessor(wm.utils.invalid_output_ids.tolist(), device="cuda"))
        processors.append(wm.logits_processor)
        for split in args.splits:
            groups = load_jsonl(root / "groups" / f"{split}.jsonl")
            for index, start in enumerate(range(0, len(groups), args.batch_size)):
                batch = groups[start:start + args.batch_size]
                output_path = shard_path(root, setting, model_id, split, index)
                if output_path.exists():
                    rows = load_jsonl(output_path)
                    if ([r["group_id"] for r in rows] != [g["group_id"] for g in batch]
                            or any(r["identity_sha256"] != identity_hash for r in rows)):
                        raise ValueError(f"Stale/incomplete shard {output_path}")
                    continue
                seed = int(fingerprint([cfg["seed"], setting, model_id, split,
                                        [g["group_id"] for g in batch]])[:8], 16)
                torch.manual_seed(seed)
                torch.cuda.manual_seed_all(seed)
                raw_prompts = [g["prompt"] for g in batch]
                encoded = tokenizer(raw_prompts, padding=True, return_tensors="pt",
                                    add_special_tokens=True, truncation=False)
                if encoded["input_ids"].shape[1] > cfg["max_prompt_tokens"]:
                    raise ValueError("Prompt exceeds max_prompt_tokens; avoid silent truncation")
                encoded = encoded.to("cuda")
                prompt_width = encoded["input_ids"].shape[1]
                t0 = time.monotonic()
                with torch.inference_mode():
                    outputs = model.generate(
                        **encoded, logits_processor=processors, do_sample=True,
                        temperature=cfg["temperature"], top_k=cfg["top_k"], top_p=cfg["top_p"],
                        max_new_tokens=cfg["max_new_tokens"], min_new_tokens=cfg["min_new_tokens"],
                        repetition_penalty=1.0, no_repeat_ngram_size=0, num_beams=1,
                        pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id)
                continuations = outputs[:, prompt_width:].cpu()
                texts = tokenizer.batch_decode(continuations, skip_special_tokens=True)
                seconds = time.monotonic() - t0
                records = []
                for group, ids, text in zip(batch, continuations.tolist(), texts):
                    # Trim EOS padding; save exact continuation IDs for debugging only.
                    if tokenizer.eos_token_id in ids:
                        ids = ids[:ids.index(tokenizer.eos_token_id) + 1]
                    records.append({
                        "run_id": manifest["run_id"], "identity_sha256": identity_hash,
                        "setting": setting, "model_id": model_id, "split": split,
                        "group_id": group["group_id"], "source": group["source"],
                        "prompt_sha256": group["prompt_sha256"], "text": text,
                        "continuation_ids": ids, "word_count": len(text.split()),
                        "filter_reason": filter_reason(text, cfg["max_words"]),
                        "partition_id": wm.utils.partition_id,
                        "batch_seed": seed, "batch_seconds": seconds,
                    })
                atomic_jsonl(output_path, records)
                log(f"GENERATED {setting}-class {model_id} {split} {start+len(batch)}/{len(groups)} ({seconds:.1f}s)")
    log(f"GENERATION_DONE {model_id}; peak GPU MiB={torch.cuda.max_memory_allocated()/1024**2:.1f}")


def collect_records(root, cfg, setting, split):
    groups = load_jsonl(root / "groups" / f"{split}.jsonl")
    run_id = json.loads((root / "manifest.json").read_text())["run_id"]
    prompts = {g["group_id"]: g["prompt_sha256"] for g in groups}
    wanted = {g["group_id"] for g in groups}
    by_group = {key: {} for key in wanted}
    for model_id in cfg["fingerprints"][setting]:
        folder = root / "generations" / setting / model_id / split
        records = [row for path in sorted(folder.glob("batch_*.jsonl")) for row in load_jsonl(path)]
        if len(records) != len(wanted) or {r["group_id"] for r in records} != wanted:
            raise ValueError(f"Incomplete generation: {setting}/{model_id}/{split}: {len(records)}/{len(wanted)}")
        for row in records:
            if row["model_id"] != model_id or row["setting"] != setting or row["split"] != split:
                raise ValueError("Mislabeled generation shard")
            if row["run_id"] != run_id or row["prompt_sha256"] != prompts[row["group_id"]]:
                raise ValueError("Generation shard belongs to another run or prompt")
            by_group[row["group_id"]][model_id] = row
    rejected = []
    accepted = []
    for group in groups:
        records = by_group[group["group_id"]]
        reasons = {name: r["filter_reason"] for name, r in records.items() if r["filter_reason"]}
        if reasons:
            rejected.append({"group_id": group["group_id"], "source": group["source"], "reasons": reasons})
        else:
            accepted.extend(records[name] for name in cfg["fingerprints"][setting])
    audit = {"input_groups": len(groups), "accepted_groups": len(groups) - len(rejected),
             "rejected_groups": rejected, "accepted_samples": len(accepted)}
    return accepted, audit


def score(args):
    ensure_writable_run(args.run_dir)
    root, manifest, cfg = read_run(args.run_dir)
    for setting in args.settings:
        # Load only tokenizers, one candidate per model. Never select by true label.
        detectors = {}
        for model_id in cfg["fingerprints"][setting]:
            detector = make_watermark(cfg, setting, model_id, load_tokenizer(cfg["models"][model_id]))
            expected = json.loads((root / "partitions" / setting / f"{model_id}.json").read_text())
            if detector.utils.partition_id != expected["partition_id"]:
                raise ValueError(f"Generation/detection partition mismatch: {model_id}")
            detectors[model_id] = detector
        for split in args.splits:
            records, audit = collect_records(root, cfg, setting, split)
            atomic_json(root / "filter_audits" / setting / f"{split}.json", audit)
            scored = []
            for index, record in enumerate(records):
                scores = {}
                for candidate, detector in detectors.items():
                    result = detector.detect_watermark(record["text"])
                    scores[candidate] = {key: result[key] for key in (
                        "z_scores", "color_counts", "num_tokens", "sufficient_evidence", "partition_id")}
                scored.append({"group_id": record["group_id"], "model_id": record["model_id"],
                               "source": record["source"], "text_sha256": hashlib.sha256(record["text"].encode()).hexdigest(),
                               "scores": scores})
                if (index + 1) % 100 == 0:
                    log(f"SCORED {setting}-class {split} {index+1}/{len(records)}")
            atomic_jsonl(root / "scores" / setting / f"{split}.jsonl", scored)
            log(f"SCORING_DONE {setting}-class {split}: {audit['accepted_groups']}/{audit['input_groups']} groups")


def evaluate(args):
    ensure_writable_run(args.run_dir)
    root, manifest, cfg = read_run(args.run_dir)
    reports = {}
    for setting in args.settings:
        # The API deliberately calibrates before reading any test scores.
        validation = load_jsonl(root / "scores" / setting / "val.jsonl")
        threshold, curve = calibrate(validation, cfg["fingerprints"][setting], cfg["threshold_grid"])
        calibration = {"selected_threshold": threshold, "selection_split": "val", "curve": curve,
                       "validation_scores_sha256": fingerprint(validation),
                       "selection": "max macro-F1, then coverage, then closest to 4, then smaller tau"}
        atomic_json(root / "results" / setting / "calibration.json", calibration)
        test = load_jsonl(root / "scores" / setting / "test.jsonl")
        metrics, predictions = evaluate_records(test, cfg["fingerprints"][setting], threshold)
        validation_metrics, _ = evaluate_records(validation, cfg["fingerprints"][setting], threshold)
        fixed_metrics, _ = evaluate_records(test, cfg["fingerprints"][setting], 4.0)
        report = {"run_id": manifest["run_id"], "setting": setting, "threshold": threshold,
                  "test": metrics, "validation": validation_metrics, "test_at_default_tau_4": fixed_metrics,
                  "filter_audits": {split: json.loads((root / "filter_audits" / setting / f"{split}.json").read_text())
                                    for split in ("val", "test")}}
        atomic_json(root / "results" / setting / "metrics.json", report)
        atomic_jsonl(root / "results" / setting / "test_predictions.jsonl", [
            {"group_id": r["group_id"], "true_model": r["model_id"], "predicted_model": p,
             "source": r["source"], "threshold": threshold}
            for r, p in zip(test, predictions)])
        reports[setting] = report
    atomic_json(root / "results" / "summary.json", reports)
    lines = ["# ColorFP(fixed) — POGER experiment", "",
             f"Protocol: {manifest['prompt_protocol']}. Exact paper reproduction: false.", "",
             "Validation selects the threshold; the test split is evaluated once with that threshold.",
             "Abstentions/ambiguities count as false negatives; no true-label tokenizer routing.", "",
             "| Setting | GPT2-XL | GPT-J | LLaMA2 | Vicuna | Alpaca | Macro-F1 | Test N | tau |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    order = ["gpt2-xl", "gpt-j-6b", "Llama-2-13b-chat-hf", "vicuna-13b-v1.5", "alpaca-7b"]
    for setting, report in reports.items():
        metrics = report["test"]
        values = [f"{metrics['classes'][m]['f1']*100:.2f}" if m in metrics["classes"] else "—" for m in order]
        lines.append("| " + " | ".join([setting + "-class"] + values + [
            f"{metrics['macro_f1']*100:.2f}", str(metrics["num_samples"]), str(report["threshold"])]) + " |")
    lines.extend(["", "## Differences and scope", ""] + ["- " + d for d in manifest["differences"]])
    lines += ["", "Training groups are reserved: the fixed watermark detector requires no training.",
              "Only ColorFP(fixed) is evaluated; no baseline or ColorFP(prefix) result is fabricated.", ""]
    (root / "results" / "RESULTS.md").write_text("\n".join(lines))
    print("\n".join(lines))


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--config", default=str(DEFAULT_CONFIG))
    p.add_argument("--run-dir", required=True)
    p.add_argument("--prompt-mode", choices=["prefix", "original"])
    p.add_argument("--original-prompts")
    p.add_argument("--limit-groups", type=int)
    p.set_defaults(func=prepare)
    p = sub.add_parser("preflight")
    p.add_argument("--config", default=str(DEFAULT_CONFIG))
    p.add_argument("--models", nargs="+")
    p.add_argument("--output")
    p.set_defaults(func=preflight)
    p = sub.add_parser("generate")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--settings", nargs="+", choices=["3", "5"], default=["3", "5"])
    p.add_argument("--splits", nargs="+", choices=["train", "val", "test"], default=["val", "test"])
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--dtype", choices=["float16", "bfloat16"], default="float16")
    p.set_defaults(func=generate)
    p = sub.add_parser("score")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--settings", nargs="+", choices=["3", "5"], default=["3", "5"])
    p.add_argument("--splits", nargs="+", choices=["val", "test"], default=["val", "test"])
    p.set_defaults(func=score)
    p = sub.add_parser("evaluate")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--settings", nargs="+", choices=["3", "5"], default=["3", "5"])
    p.set_defaults(func=evaluate)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()

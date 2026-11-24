"""POGER Table 4 domain transfer using frozen ColorFP generation and raw scores.

The watermark has no trained classifier. Transfer therefore calibrates tau on
source-domain validation only, then evaluates the untouched target test subset.
Official OOD groups must match the parent multiclass split by full-row hash.
"""
from __future__ import annotations
from provenance.paths import resolve_config

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

from .data import atomic_json, atomic_jsonl, fingerprint, load_groups, load_jsonl
from .metrics import calibrate, evaluate_records
from .run import collect_records, read_run


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def relative_change(value, reference):
    return 100 * (value - reference) / reference if reference else None


def map_groups(official, parent, sources):
    """Use all eight original rows, not only a possibly repeated human prefix."""
    index = {}
    for group in parent:
        key = group["source_rows_sha256"]
        if key in index:
            raise ValueError("Ambiguous parent group hash")
        index[key] = group
    matched = []
    for group in official:
        if group["source"] not in sources:
            raise ValueError("Official OOD split contains the wrong domain")
        candidate = index.get(group["source_rows_sha256"])
        if candidate is None or candidate["source"] != group["source"]:
            raise ValueError("Official OOD group does not match the parent split")
        matched.append({"official_group_id": group["group_id"],
                        "parent_group_id": candidate["group_id"],
                        "source": group["source"],
                        "source_rows_sha256": group["source_rows_sha256"]})
    if len({m["parent_group_id"] for m in matched}) != len(matched):
        raise ValueError("Repeated official OOD group")
    return matched


def subset(records, mappings, labels):
    """Keep complete accepted groups; reject missing classes or stale metadata."""
    wanted = {m["parent_group_id"]: m["source"] for m in mappings}
    selected = [r for r in records if r["group_id"] in wanted]
    seen = {}
    for row in selected:
        if row["source"] != wanted[row["group_id"]]:
            raise ValueError("Wrong source in cached scores")
        seen.setdefault(row["group_id"], []).append(row["model_id"])
    if not selected or any(Counter(values) != Counter(labels) for values in seen.values()):
        raise ValueError("Incomplete class group in scores")
    return selected


def calibrate_direction(validation, mappings, labels, grid):
    # Target-domain scores are not an input to this function.
    rows = subset(validation, mappings, list(labels))
    tau, curve = calibrate(rows, labels, grid)
    return {"threshold": tau, "curve": curve, "num_samples": len(rows),
            "num_groups": len({r['group_id'] for r in rows}),
            "group_ids": sorted({r['group_id'] for r in rows}),
            "validation_scores_sha256": fingerprint(rows)}


def checked_scores(root, cfg, setting, split):
    generated, audit = collect_records(root, cfg, setting, split)
    scores = load_jsonl(root / "scores" / setting / (split + ".jsonl"))
    texts = {(r["group_id"], r["model_id"]): r for r in generated}
    keys = [(r["group_id"], r["model_id"]) for r in scores]
    if len(keys) != len(set(keys)) or set(keys) != set(texts):
        raise ValueError("Cached scores do not cover the accepted generation groups")
    partitions = {name: json.loads((root / "partitions" / setting / (name + ".json")).read_text())
                  for name in cfg["fingerprints"][setting]}
    for row in scores:
        generated_row = texts[(row["group_id"], row["model_id"])]
        if (row["text_sha256"] != hashlib.sha256(generated_row["text"].encode()).hexdigest()
                or row["source"] != generated_row["source"]
                or set(row["scores"]) != set(partitions)):
            raise ValueError("Cached score provenance mismatch")
        if any(row["scores"][name]["partition_id"] != p["partition_id"] for name, p in partitions.items()):
            raise ValueError("Cached scores use different partitions")
    return scores, audit


def predictions(rows, labels, tau, out):
    metrics, predicted = evaluate_records(rows, labels, tau)
    atomic_jsonl(out, [
        {"group_id": row["group_id"], "source": row["source"],
         "true_model": row["model_id"], "predicted_model": result, "threshold": tau}
        for row, result in zip(rows, predicted)])
    return metrics


def write_report(output, report):
    lines = ["# ColorFP(fixed) OOD — 续写协议复现", "",
             "五分类为 ColorFP 论文 Table 2 的对应实验，三分类为补充。"
             "QA=Quora+ELI5；Writing=IELTS+BBC News。", "",
             "In-Dist. 使用上一轮混合域验证集校准、混合域测试集评估的 Macro-F1。"
             "每个 OOD 方向独立用源域验证集选阈值，锁定后用于目标域测试。", "",
             "F1 单位为 %；括号为相对 In-Dist. 的有符号变化，负数为下降、正数为提升，"
             "公式为 100×(OOD−In-Dist.)/In-Dist.。", "",
             "| 设置 | In-Dist. | QA→Writing | Writing→QA |",
             "|---|---:|---:|---:|"]
    for setting, result in report["settings"].items():
        cells = []
        for direction in ("QA2W", "W2QA"):
            r = result["directions"][direction]
            change = r["relative_change_vs_pooled_id_percent"]
            delta = f"{change:+.2f}%" if change is not None else "未定义"
            cells.append(f"{100*r['target_test']['macro_f1']:.2f} ({delta})")
        lines.append(f"| {setting} 分类 | {100*result['pooled_in_distribution']['macro_f1']:.2f} | "
                     + " | ".join(cells) + " |")
    lines += ["", "## 阈值、样本量及归因覆盖率", "",
              "| 设置 | 方向 | 源域验证样本 | 目标域测试样本 | τ | 覆盖率 | 拒判数 | 固定 τ=4 F1 |",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
    for setting, result in report["settings"].items():
        for direction, r in result["directions"].items():
            m = r["target_test"]
            lines.append(f"| {setting} | {direction} | {r['calibration']['num_samples']} | "
                         f"{m['num_samples']} | {r['threshold']} | {100*m['coverage']:.2f}% | "
                         f"{sum(m['rejections'].values())} | {100*r['fixed_tau_4']['macro_f1']:.2f} |")
    lines += ["", "## 各模型 F1", "",
              "| 设置 | 方向 | GPT2-XL | GPT-J | LLaMA2 | Vicuna | Alpaca |", "|---|---|---:|---:|---:|---:|---:|"]
    order = ["gpt2-xl", "gpt-j-6b", "Llama-2-13b-chat-hf", "vicuna-13b-v1.5", "alpaca-7b"]
    for setting, result in report["settings"].items():
        for direction, r in result["directions"].items():
            classes = r["target_test"]["classes"]
            values = [f"{100*classes[m]['f1']:.2f}" if m in classes else "—" for m in order]
            lines.append(f"| {setting} | {direction} | " + " | ".join(values) + " |")
    lines += ["", "## 相同目标测试集上的域内对照", "",
              "此表固定目标测试集，仅比较源域校准与目标域自身校准，"
              "帮助区分域迁移与测试集难度差异；该对照不用于调整 OOD 阈值。", "",
              "| 设置 | 方向 | OOD F1 | 目标域自身校准 F1 | 相对变化 |",
              "|---|---|---:|---:|---:|"]
    for setting, result in report["settings"].items():
        for direction, r in result["directions"].items():
            change = r["relative_change_vs_target_id_percent"]
            delta = f"{change:+.2f}%" if change is not None else "未定义"
            lines.append(f"| {setting} | {direction} | {100*r['target_test']['macro_f1']:.2f} | "
                         f"{100*r['target_in_distribution']['macro_f1']:.2f} | {delta} |")
    lines += ["", "## 协议及复现差异", ""] + ["- " + x for x in report["differences"]]
    lines += ["", "官方文件与上一轮数据的完整八行分组哈希一致；匹配明细见 dataset_mapping.json。",
              "参数、输入文件及代码哈希见 manifest.json；验证曲线见 calibration.json；"
              "逐样本预测和混淆矩阵见各设置目录。", ""]
    (output / "RESULTS.md").write_text("\n".join(lines))


def run(args):
    root, parent_manifest, cfg = read_run(args.parent_run)
    root = root.resolve()
    protocol = resolve_config(json.loads(Path(args.protocol).read_text()))
    output = Path(args.output).resolve()
    official_root = Path(protocol["official_data"])
    download = json.loads((official_root / "SOURCE_MANIFEST.json").read_text())
    input_hashes = {}
    for item in download["files"]:
        path = official_root / item["relative_path"]
        actual = sha256(path)
        if actual != item["sha256"]:
            raise ValueError("Official dataset changed since download")
        input_hashes[str(path)] = actual
    parent_groups = {s: load_jsonl(root / "groups" / f"{s}.jsonl") for s in ("train", "val", "test")}
    if fingerprint(parent_groups) != parent_manifest["groups_sha256"]:
        raise ValueError("Parent group files changed")
    mappings = {}
    for direction, spec in protocol["directions"].items():
        official = load_groups(official_root / direction)
        mappings[direction] = {}
        for split, groups in official.items():
            if len(groups) != spec["expected_groups"][split]:
                raise ValueError("Unexpected official OOD split size")
            domain = spec["target"] if split == "test" else spec["source"]
            mappings[direction][split] = map_groups(groups, parent_groups[split], protocol["domains"][domain])
    # Both directions must form disjoint, exhaustive partitions of every split.
    for split, groups in parent_groups.items():
        ids = [m["parent_group_id"] for d in mappings.values() for m in d[split]]
        if len(ids) != len(set(ids)) or set(ids) != {g["group_id"] for g in groups}:
            raise ValueError("Official OOD domains do not partition the parent split")
    for setting in protocol["settings"]:
        for split in ("val", "test"):
            path = root / "scores" / setting / f"{split}.jsonl"
            input_hashes[str(path)] = sha256(path)
    manifest = {"parent_run": str(root), "parent_run_id": parent_manifest["run_id"],
                "parent_manifest_sha256": sha256(root / "manifest.json"), "protocol": protocol,
                "generation_config": cfg, "input_sha256": input_hashes,
                "ood_code_sha256": sha256(__file__), "parent_code_sha256": parent_manifest["code_sha256"],
                "dataset_mapping_sha256": fingerprint(mappings), "protocol_label": "续写协议复现"}
    manifest["run_id"] = fingerprint(manifest)
    if (output / "manifest.json").exists():
        if json.loads((output / "manifest.json").read_text())["run_id"] != manifest["run_id"]:
            raise ValueError("OOD output already contains a different protocol; choose a new directory")
    atomic_json(output / "manifest.json", manifest)
    atomic_json(output / "dataset_mapping.json", mappings)

    # Finish and persist all source-domain calibration before loading test scores.
    locked = {}
    filter_audits = {}
    for setting in protocol["settings"]:
        labels = cfg["fingerprints"][setting]
        validation, audit = checked_scores(root, cfg, setting, "val")
        filter_audits[setting] = {"val": audit}
        pooled_tau, pooled_curve = calibrate(validation, labels, cfg["threshold_grid"])
        locked[setting] = {"pooled": {"threshold": pooled_tau, "curve": pooled_curve},
                           "directions": {d: calibrate_direction(validation, mapping["val"], labels,
                                                                 cfg["threshold_grid"])
                                          for d, mapping in mappings.items()}}
    atomic_json(output / "calibration.json", locked)
    results = {}
    for setting in protocol["settings"]:
        labels = cfg["fingerprints"][setting]
        test, audit = checked_scores(root, cfg, setting, "test")
        filter_audits[setting]["test"] = audit
        pooled_tau = locked[setting]["pooled"]["threshold"]
        pooled = predictions(test, labels, pooled_tau, output / setting / "pooled_test_predictions.jsonl")
        old = json.loads((root / "results" / setting / "metrics.json").read_text())
        if pooled != old["test"] or pooled_tau != old["threshold"]:
            raise ValueError("In-distribution reference differs from the original experiment")
        directions = {}
        for direction, spec in protocol["directions"].items():
            calibration = locked[setting]["directions"][direction]
            tau = calibration["threshold"]
            target = subset(test, mappings[direction]["test"], list(labels))
            other = next(d for d in mappings if protocol["directions"][d]["source"] == spec["target"])
            target_id_tau = locked[setting]["directions"][other]["threshold"]
            target_metrics = predictions(target, labels, tau, output / setting / direction / "test_predictions.jsonl")
            target_id, _ = evaluate_records(target, labels, target_id_tau)
            fixed, _ = evaluate_records(target, labels, protocol["fixed_threshold_control"])
            source = subset(test, mappings[other]["test"], list(labels))
            source_id, _ = evaluate_records(source, labels, tau)
            result = {"source": spec["source"], "target": spec["target"], "threshold": tau,
                      "calibration": calibration, "target_test": target_metrics,
                      "source_in_distribution": source_id, "target_in_distribution": target_id,
                      "target_in_distribution_threshold": target_id_tau, "fixed_tau_4": fixed,
                      "relative_change_vs_pooled_id_percent": relative_change(target_metrics["macro_f1"], pooled["macro_f1"]),
                      "relative_change_vs_target_id_percent": relative_change(target_metrics["macro_f1"], target_id["macro_f1"])}
            atomic_json(output / setting / direction / "metrics.json", result)
            directions[direction] = result
        results[setting] = {"pooled_in_distribution": pooled, "pooled_threshold": pooled_tau,
                            "directions": directions}
    report = {"run_id": manifest["run_id"], "protocol_label": "续写协议复现", "settings": results,
              "filter_audits": filter_audits, "differences": [
                  "采用用户确认的人类文本前 50 词续写；只检测新生成正文，不能视为原始问题／写作指令的逐样本复现。",
                  "使用 POGER 官方 QA2W/W2QA 文件，逐组匹配原 multiclass 的完整八行内容；保留官方划分，不重新随机拆分。",
                  "POGER 发布的 OOD 数据包含 human 和七个模型；本次按 ColorFP Table 2 保留五个开源模型，三分类另作补充。",
                  "ColorFP 无需训练分类器，源域 train 仅保留分组审计；仅以源域 val 选检测阈值，不用目标域调参。",
                  "阈值网格沿用上一轮 0..8、步长 0.25 和固定平局规则，不在看到 OOD 分数后扩大搜索区间。",
                  "POGER 的 k=10、N=100、Δ=1.2 是其重采样检测参数，不是 ColorFP 指纹位数或水印偏置；本次沿用 ColorFP 的 k=5/3、δ=2、温度=1、固定种子和最多 256 个新 token。",
                  "复用上一轮原始 Z 分数，每条文本均经过全部候选 tokenizer；唯一精确指纹匹配才归因，拒判计入 FN。",
                  "In-Dist. 主表参照为混合域原实验测试 F1，不是两个域的 F1 算术平均；另报相同目标测试集的域内对照，避免混淆测试集难度与迁移效果。",
                  "POGER Table 4 未完整说明 In-Dist. 的额外运行细节；不将本次参照值冒充论文原始 In-Dist. 数值。",
                  "模型镜像、Alpaca 检查点不完全可确认、拒答启发式及原始文本重复等限制沿用上一轮 PROTOCOL_DIFFERENCES.md。",
                  "本轮是单次固定种子的域迁移评估，不包含对抗替换或改写，也不重跑 baselines。",
              ]}
    atomic_json(output / "summary.json", report)
    write_report(output, report)
    atomic_json(output / "STATUS.json", {"phase": "complete", "run_id": manifest["run_id"],
                                        "completed_at": datetime.now(timezone.utc).isoformat()})
    print((output / "RESULTS.md").read_text())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--parent-run", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--protocol", default=str(Path(__file__).with_name("ood_protocol.json")))
    run(parser.parse_args())

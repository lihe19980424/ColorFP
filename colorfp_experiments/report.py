"""Attach the explicit continuation label and protocol notes to measured results."""
import argparse
import json
from pathlib import Path


def finalize(run_dir):
    root = Path(run_dir)
    summary = json.loads((root / "results/summary.json").read_text())
    manifest = json.loads((root / "manifest.json").read_text())
    if set(summary) != {"3", "5"}:
        raise ValueError("Both class settings must finish before the final report")
    if any(r["run_id"] != manifest["run_id"] for r in summary.values()):
        raise ValueError("Result belongs to a different run")
    path = root / "results/RESULTS.md"
    contents = path.read_text()
    if manifest["prompt_protocol"] == "human-prefix-continuation":
        contents = contents.replace("# ColorFP(fixed) — POGER experiment",
                                    "# ColorFP(fixed) — 续写协议复现", 1)
    marker = "\n## 补充统计与复现差异\n"
    contents = contents.split(marker)[0]
    lines = [contents.rstrip(), marker,
             "F1 和覆盖率均以百分数表示。短文本和拒判计入分母。", "",
             "| 设置 | 测试组数（保留/原始） | 覆盖率 | 固定 tau=4 Macro-F1 | 拒判数量 |",
             "|---|---:|---:|---:|---:|"]
    for setting, report in summary.items():
        audit = report["filter_audits"]["test"]
        metrics = report["test"]
        lines.append(f"| {setting} 分类 | {audit['accepted_groups']}/{audit['input_groups']} | "
                     f"{metrics['coverage']*100:.2f} | "
                     f"{report['test_at_default_tau_4']['macro_f1']*100:.2f} | "
                     f"{sum(metrics['rejections'].values())} |")
    notes = Path(__file__).with_name("PROTOCOL_DIFFERENCES.md").read_text()
    lines.extend(["", notes.partition("\n")[2].strip(), ""])
    temporary = path.with_suffix(".md.tmp")
    temporary.write_text("\n".join(lines))
    temporary.replace(path)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    print(finalize(parser.parse_args().run_dir))

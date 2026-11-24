# 实验结果索引

指标文件保存实验实际数值，F1 的 JSON 原值为 0…1，Markdown／LaTeX 展示为百分数。`SOURCES.json` 记录每份导出文件的原路径、字节数与 SHA-256。`experiments/` 镜像原目录结构，包含各实验 manifest、模型身份、指标、置信区间与逐样本预测。完整训练状态、原文、特征和攻击审计保留在本机对应 runs 中。

| 内容 | 整理后的文件 | 论文产物 |
|---|---|---|
| 所有方法与分类设置 | class_settings.json、baseline_results.md | ../paper/tables/additional_class_settings.tex、reproduced_results.tex |
| fixed/prefix 主实验与 OOD | prefix_full.json、prefix_results.md | ../paper/tables/prefix_full_results.tex |
| 完整配对攻击 | experiments/colorfp_prefix_experiments/runs/paired_attacks_seed2026/summary.json | ../paper/tables/prefix_fixed_paired_attacks.tex |
| baseline 攻击 pilot | experiments/comparison_experiments/runs/attack_pilot/results/ | ../paper/tables/attack_pilot.tex |
| k=8 有效位数消融 | ablation_results.md、experiments/colorfp_ablation/runs/k8_h1to7_seed2026/ | ../paper/figures/colorfp_ablation/ |
| Table 4 定性实例 | ../paper/qualitative_examples/colorfp_fixed_table4/ | ../paper/tables/colorfp_qualitative_examples.tex |
| prefix 独立复核 | prefix_validation.json | 各表共用原始指标 |

结果使用单个生成／训练种子。ColorFP 是前 50 词续写协议，baseline 是原始回答。原始问题、部分模型 checkpoint 和作者历史特征提取参数无法完全核对，差异记录在方法 README 与 manifest 中。

攻击主表保留所有尝试，编辑失败按未成功归因处理。完整 JSON 还报告两臂均成功编辑的共同完整组上的检测指标。两组 pilot 的分数保留其实际样本量。POGER 的攻击文本需要重新提取七来源特征，目前未以干净特征替代该实验。

可用 `python -m provenance.render_tables` 从这些导出文件重新生成四类结果表。LaTeX 编译器未在本机安装，当前只完成表格结构与指标验证。

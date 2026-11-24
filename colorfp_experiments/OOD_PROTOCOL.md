> 迁移后的路径配置和新一轮实验命令见根目录 README.md 与 docs/REPRODUCING.md。下文的 seed2026 目录用于定位已归档实验。

# ColorFP OOD：续写协议复现

对应 `paper/samplepaper.tex` Table 2 的 QA→Writing / Writing→QA 两列。
参照本地 POGER PDF 第 6 页 Section 5.3 与 Table 4：源域用于训练，目标域用于测试；
Table 4 括号给出相对 In-Dist. 的变化。POGER 第 3 页列出 QA=Quora+ELI5、
Writing=IELTS+BBC News，按主题组采用约 7:2:1 划分。

本次下载了官方 Google Drive `data/OOD/QA2W` 和 `data/OOD/W2QA` 的全部六个文件，
保存到 `${DATA_ROOT}/POGER/data/OOD`，来源与 SHA-256 见其中的 SOURCE_MANIFEST.json。
这六个文件与已下载 multiclass 文件在对应 split 内的完整八行组逐组哈希一致。

| 方向 | 源域 train 组 | 源域 val 组 | 目标域 test 组 |
|---|---:|---:|---:|
| QA→Writing | 574 | 165 | 51 |
| Writing→QA | 355 | 100 | 81 |

每个官方组包括 human 和七模型；按 ColorFP Table 2，主实验仅评估五个开源模型。
三分类是使用上一轮三位水印样本的补充结果。

ColorFP 不训练分类器，域迁移体现为**阈值迁移**：只用源域 val 搜索 τ，锁定后在目标域 test
计算每类 F1 和 Macro-F1。源域 train 保留用于数据审计，不生成额外训练文本。
既有指纹、分区种子、delta=2、temperature=1、最多 256 个新 token 均保持不变。
检测使用全部候选 tokenizer 的原始颜色分数，不按真实标签选择 tokenizer；拒判进入 FN。
阈值网格和并列规则沿用上一轮；本次没有在看到目标域分数后调整搜索区间。

POGER 的 k=10（代表词数量）、N=100（重采样次数）和 Δ=1.2（误差容忍）属于 POGER 检测器，
不能移作 ColorFP 的指纹位数和水印偏置。共同采用的采样温度为 1.0。

主表 In-Dist. 沿用上一轮混合 QA+Writing 的验证集校准与测试集评估。
括号采用 `100*(OOD_F1-InDist_F1)/InDist_F1`：负数为相对下降，正数为相对提升，
不是百分点差值。原论文没有完整说明 Table 4 In-Dist. 的额外运行细节，因此明确记录本次定义。
完整报告另外固定同一个目标测试集，比较源域校准与目标域自身校准，辅助区分域迁移和样本难度。

仍使用用户确认的前 50 词共同续写协议；其他偏离见 [PROTOCOL_DIFFERENCES.md](PROTOCOL_DIFFERENCES.md)。
官方原始 AI 回答只用于验证分组身份；指标来自上一轮实际生成的 ColorFP 水印文本。
复用逐文本颜色分数避免随机重新采样导致额外变化，运行时验证文本哈希、全部候选分区、代码哈希和分组覆盖。

运行命令：

```bash
cd ${REPO_ROOT}
python3 -B -m colorfp_experiments.download_ood_data
python3 -B -m unittest colorfp_experiments.test_ood -v
python3 -B -m colorfp_experiments.ood \
  --parent-run colorfp_experiments/runs/poger_prefix50_seed2026 \
  --output colorfp_experiments/runs/poger_ood_prefix50_seed2026
```

本次已完成，结果见 [RESULTS.md](runs/poger_ood_prefix50_seed2026/RESULTS.md)。
5 项 OOD 单元测试通过，另用 sklearn 独立核对了四个场景的逐类 F1 和 Macro-F1，均一致。
代码、协议、数据和分数文件哈希保存于新运行目录，上一轮结果及 baseline 代码未改动。

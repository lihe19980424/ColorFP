# ColorFP prefix 完整主实验、OOD 与配对攻击

主实验为 prefix h=1；matched 为与 fixed 使用相同半数码本的独立对照。原始提示词缺失，采用已确认的人类文本前50词续写协议。
三分类完整验证／测试目标为795／396条，五分类为1325／660条；如预定拒答规则剔除整组，报告实际数量和审计，不在攻击后挑选样本。

| 方法 | 类别 | h | 测试N | Macro-F1 (%) | Accuracy (%) | Coverage (%) | QA→Writing F1 (%) | Writing→QA F1 (%) | 状态 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| ColorFP(fixed) | 3 | 2 | 396 | 88.67 | 79.80 | 79.80 | 85.57 | 89.52 | complete |
| ColorFP(fixed) | 5 | 3 | 660 | 81.14 | 71.67 | 74.70 | 74.84 | 83.26 | complete |
| ColorFP(prefix, 1-bit) | 3 | 1 | 396 | 94.88 | 90.66 | 90.91 | 91.97 | 96.32 | complete |
| ColorFP(prefix, 1-bit) | 5 | 1 | 660 | 89.49 | 82.12 | 82.58 | 82.98 | 92.98 | complete |
| ColorFP(prefix, matched) | 3 | 2 | 396 | 95.06 | 91.16 | 91.67 | 93.67 | 96.55 | complete |
| ColorFP(prefix, matched) | 5 | 3 | 660 | 89.87 | 82.73 | 83.48 | 85.10 | 92.49 | complete |

## 完整配对攻击

同一对照内以相同提示词组和来源模型配对。原始生成文本因水印方案不同，不要求逐字相同。攻击后不删样本，不重新选择阈值。

| 比较 | 类别 | 方法 | N | 原文 F1 / Acc (%) | 替换 F1 / Acc (%) | 改写 F1 / Acc (%) | 攻击失败数 Sub / Para |
|---|---:|---|---:|---|---|---|---|
| Paper h=1 | 3 | ColorFP(fixed) | 396 | 88.67 / 79.80 | 85.88 / 75.76 | 65.32 / 51.01 | 10 / 0 |
| Paper h=1 | 3 | ColorFP(prefix, 1-bit) | 396 | 94.88 / 90.66 | 83.39 / 72.47 | 45.50 / 31.57 | 13 / 0 |

成功编辑的共同整组对照（两种方案该组全部编辑成功，原始全量统计仍保留）：

| 攻击 | 方法 | N | 同组干净 F1 / Acc (%) | 攻击后 F1 / Acc (%) |
|---|---|---:|---|---|
| substitution | ColorFP(fixed) | 336 | 89.22 / 80.65 | 87.80 / 78.87 |
| substitution | ColorFP(prefix, 1-bit) | 336 | 94.77 / 90.48 | 85.94 / 76.49 |
| paraphrase | ColorFP(fixed) | 396 | 88.67 / 79.80 | 65.32 / 51.01 |
| paraphrase | ColorFP(prefix, 1-bit) | 396 | 94.88 / 90.66 | 45.50 / 31.57 |
| Paper h=1 | 5 | ColorFP(fixed) | 660 | 81.14 / 71.67 | 66.43 / 54.70 | 33.46 / 22.58 | 25 / 1 |
| Paper h=1 | 5 | ColorFP(prefix, 1-bit) | 660 | 89.49 / 82.12 | 68.48 / 56.67 | 28.07 / 17.27 | 12 / 0 |

成功编辑的共同整组对照（两种方案该组全部编辑成功，原始全量统计仍保留）：

| 攻击 | 方法 | N | 同组干净 F1 / Acc (%) | 攻击后 F1 / Acc (%) |
|---|---|---:|---|---|
| substitution | ColorFP(fixed) | 490 | 82.30 / 73.06 | 67.76 / 56.33 |
| substitution | ColorFP(prefix, 1-bit) | 490 | 89.60 / 82.45 | 70.18 / 58.78 |
| paraphrase | ColorFP(fixed) | 655 | 81.18 / 71.76 | 33.65 / 22.75 |
| paraphrase | ColorFP(prefix, 1-bit) | 655 | 89.71 / 82.44 | 28.25 / 17.40 |
| Matched h | 3 | ColorFP(fixed) | 396 | 88.67 / 79.80 | 85.88 / 75.76 | 65.32 / 51.01 | 10 / 0 |
| Matched h | 3 | ColorFP(prefix, matched) | 396 | 95.06 / 91.16 | 78.51 / 66.16 | 37.35 / 25.00 | 12 / 0 |

成功编辑的共同整组对照（两种方案该组全部编辑成功，原始全量统计仍保留）：

| 攻击 | 方法 | N | 同组干净 F1 / Acc (%) | 攻击后 F1 / Acc (%) |
|---|---|---:|---|---|
| substitution | ColorFP(fixed) | 339 | 89.52 / 81.12 | 87.75 / 78.76 |
| substitution | ColorFP(prefix, matched) | 339 | 95.17 / 91.45 | 80.37 / 69.03 |
| paraphrase | ColorFP(fixed) | 396 | 88.67 / 79.80 | 65.32 / 51.01 |
| paraphrase | ColorFP(prefix, matched) | 396 | 95.06 / 91.16 | 37.35 / 25.00 |
| Matched h | 5 | ColorFP(fixed) | 660 | 81.14 / 71.67 | 66.43 / 54.70 | 33.46 / 22.58 | 25 / 1 |
| Matched h | 5 | ColorFP(prefix, matched) | 660 | 89.87 / 82.73 | 62.07 / 47.73 | 18.98 / 10.91 | 17 / 0 |

成功编辑的共同整组对照（两种方案该组全部编辑成功，原始全量统计仍保留）：

| 攻击 | 方法 | N | 同组干净 F1 / Acc (%) | 攻击后 F1 / Acc (%) |
|---|---|---:|---|---|
| substitution | ColorFP(fixed) | 490 | 82.45 / 73.47 | 67.73 / 56.53 |
| substitution | ColorFP(prefix, matched) | 490 | 90.39 / 83.27 | 64.42 / 50.20 |
| paraphrase | ColorFP(fixed) | 655 | 81.18 / 71.76 | 33.65 / 22.75 |
| paraphrase | ColorFP(prefix, matched) | 655 | 89.96 / 82.75 | 18.62 / 10.69 |

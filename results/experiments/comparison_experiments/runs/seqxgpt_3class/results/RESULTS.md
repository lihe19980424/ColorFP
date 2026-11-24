# SeqXGPT — POGER 八分类黑盒复现

| 场景 | Macro-F1 (%) | 相对 In-Dist. 变化 | Test N |
|---|---:|---:|---:|
| in_distribution | 67.34 | +0.00% | 396 |
| QA2W | 62.60 | -7.03% | 153 |
| W2QA | 65.42 | -2.86% | 243 |

| 类别 | In-Dist. F1 | QA→Writing F1 | Writing→QA F1 |
|---|---:|---:|---:|
| gpt2-xl | 97.04 | 98.04 | 91.53 |
| Llama-2-13b-chat-hf | 52.87 | 36.78 | 51.39 |
| vicuna-13b-v1.5 | 52.11 | 52.99 | 53.33 |

以两个代理的原始词级 NLL 训练 CNN+Transformer BMES 序列标注器，受约束解码后多数投票。
每个方向仅源域 train/val 拟合和选 checkpoint；公开四通道结构适配为两个通道，细节与差异见 README.md。

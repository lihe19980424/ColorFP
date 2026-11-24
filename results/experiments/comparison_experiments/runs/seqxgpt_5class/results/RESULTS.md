# SeqXGPT — POGER 八分类黑盒复现

| 场景 | Macro-F1 (%) | 相对 In-Dist. 变化 | Test N |
|---|---:|---:|---:|
| in_distribution | 61.26 | +0.00% | 660 |
| QA2W | 62.79 | +2.50% | 255 |
| W2QA | 53.89 | -12.03% | 405 |

| 类别 | In-Dist. F1 | QA→Writing F1 | Writing→QA F1 |
|---|---:|---:|---:|
| gpt2-xl | 92.59 | 94.12 | 83.24 |
| gpt-j-6b | 91.19 | 94.23 | 85.71 |
| Llama-2-13b-chat-hf | 35.45 | 47.76 | 12.12 |
| vicuna-13b-v1.5 | 40.00 | 36.36 | 40.00 |
| alpaca-7b | 47.06 | 41.46 | 48.37 |

以两个代理的原始词级 NLL 训练 CNN+Transformer BMES 序列标注器，受约束解码后多数投票。
每个方向仅源域 train/val 拟合和选 checkpoint；公开四通道结构适配为两个通道，细节与差异见 README.md。

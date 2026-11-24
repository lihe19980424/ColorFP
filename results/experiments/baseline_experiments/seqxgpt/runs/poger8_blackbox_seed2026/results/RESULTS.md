# SeqXGPT — POGER 八分类黑盒复现

| 场景 | Macro-F1 (%) | 相对 In-Dist. 变化 | Test N |
|---|---:|---:|---:|
| in_distribution | 61.02 | +0.00% | 1056 |
| QA2W | 58.69 | -3.81% | 408 |
| W2QA | 55.59 | -8.90% | 648 |

| 类别 | In-Dist. F1 | QA→Writing F1 | Writing→QA F1 |
|---|---:|---:|---:|
| human | 91.73 | 83.02 | 94.48 |
| gpt2-xl | 90.77 | 92.00 | 82.76 |
| gpt-j-6b | 88.24 | 94.23 | 78.57 |
| Llama-2-13b-chat-hf | 23.96 | 13.89 | 21.37 |
| vicuna-13b-v1.5 | 44.30 | 39.13 | 47.46 |
| alpaca-7b | 42.91 | 37.21 | 32.56 |
| gpt-3.5-turbo | 43.85 | 44.66 | 34.73 |
| gpt-4-1106-preview | 62.40 | 65.42 | 52.78 |

以两个代理的原始词级 NLL 训练 CNN+Transformer BMES 序列标注器，受约束解码后多数投票。
每个方向仅源域 train/val 拟合和选 checkpoint；公开四通道结构适配为两个通道，细节与差异见 README.md。

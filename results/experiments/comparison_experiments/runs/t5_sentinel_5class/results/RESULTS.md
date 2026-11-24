# T5-Sentinel — POGER 八分类复现

| 场景 | Macro-F1 (%) | 相对 In-Dist. 变化 | Test N |
|---|---:|---:|---:|
| in_distribution | 66.06 | +0.00% | 660 |
| QA2W | 43.84 | -33.64% | 255 |
| W2QA | 41.35 | -37.41% | 405 |

| 类别 | In-Dist. F1 | QA→Writing F1 | Writing→QA F1 |
|---|---:|---:|---:|
| gpt2-xl | 79.70 | 49.48 | 57.63 |
| gpt-j-6b | 86.27 | 51.76 | 49.01 |
| Llama-2-13b-chat-hf | 55.17 | 39.51 | 30.67 |
| vicuna-13b-v1.5 | 56.20 | 32.18 | 38.42 |
| alpaca-7b | 52.94 | 46.25 | 31.01 |

使用官方原始无水印八分类数据；T5-small、15 epochs、lr=1e-4、有效 batch=128。
每个方向仅源域 train 更新权重、源域 val 按 accuracy 选择 checkpoint。
适配差异：八个 sentinel 类别、FP32 训练、正确平均梯度累积、推理提供 attention mask；保留完整 POGER 回答，不套用 SnifferBench 的 LLaMA 专用裁剪。
POGER 未公开其完整 T5-Sentinel 训练配置，本次采用原方法官方参数，不能保证逐数值一致。

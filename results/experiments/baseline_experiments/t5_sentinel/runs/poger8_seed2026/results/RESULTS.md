# T5-Sentinel — POGER 八分类复现

| 场景 | Macro-F1 (%) | 相对 In-Dist. 变化 | Test N |
|---|---:|---:|---:|
| in_distribution | 64.91 | +0.00% | 1056 |
| QA2W | 28.30 | -56.40% | 408 |
| W2QA | 37.03 | -42.96% | 648 |

| 类别 | In-Dist. F1 | QA→Writing F1 | Writing→QA F1 |
|---|---:|---:|---:|
| human | 78.34 | 27.12 | 42.99 |
| gpt2-xl | 75.25 | 41.38 | 45.20 |
| gpt-j-6b | 83.19 | 45.95 | 55.17 |
| Llama-2-13b-chat-hf | 45.92 | 5.88 | 9.26 |
| vicuna-13b-v1.5 | 43.11 | 26.09 | 18.18 |
| alpaca-7b | 62.26 | 39.07 | 42.50 |
| gpt-3.5-turbo | 61.18 | 30.77 | 35.71 |
| gpt-4-1106-preview | 70.05 | 10.17 | 47.20 |

使用官方原始无水印八分类数据；T5-small、15 epochs、lr=1e-4、有效 batch=128。
每个方向仅源域 train 更新权重、源域 val 按 accuracy 选择 checkpoint。
适配差异：八个 sentinel 类别、FP32 训练、正确平均梯度累积、推理提供 attention mask；保留完整 POGER 回答，不套用 SnifferBench 的 LLaMA 专用裁剪。
POGER 未公开其完整 T5-Sentinel 训练配置，本次采用原方法官方参数，不能保证逐数值一致。

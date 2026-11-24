# Sniffer — POGER 八分类黑盒设置复现

使用 POGER 原始无水印文本；非 ColorFP 续写数据，不能直接与其三／五分类比较。

| 场景 | Macro-F1 (%) | 相对域内变化 | Test N | 选中 epoch |
|---|---:|---:|---:|---:|
| in_distribution | 65.42 | +0.00% | 396 | 400 |
| QA2W | 64.06 | -2.08% | 153 | 1200 |
| W2QA | 61.43 | -6.09% | 243 | 8100 |

| 类别 | In-Dist. F1 | QA→Writing F1 | Writing→QA F1 |
|---|---:|---:|---:|
| gpt2-xl | 92.59 | 94.12 | 89.14 |
| Llama-2-13b-chat-hf | 56.12 | 59.50 | 47.30 |
| vicuna-13b-v1.5 | 47.54 | 38.55 | 47.85 |

公开 Sniffer 字节对齐代码 + 公开 MLP 结构；缺失的特征后端按论文及公开字段重建。
FP16 推理、FP32 交叉熵；模型 checkpoint、代码、数据划分及参数见 manifest 和 model_manifests。
每个方向仅用源域 train 拟合归一化及分类器、源域 val 选 checkpoint；测试标签不参与选择。
预处理和量化精度等细节无法确认与 POGER 完全一致，结果不是逐数值完全复现承诺。
已知官方数据存在少量 train/val 和 train/test 原文重复，保持官方划分，未重排。

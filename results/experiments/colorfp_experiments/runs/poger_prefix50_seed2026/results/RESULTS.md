# ColorFP(fixed) — 续写协议复现

Protocol: human-prefix-continuation. Exact paper reproduction: false.

Validation selects the threshold; the test split is evaluated once with that threshold.
Abstentions/ambiguities count as false negatives; no true-label tokenizer routing.

| Setting | GPT2-XL | GPT-J | LLaMA2 | Vicuna | Alpaca | Macro-F1 | Test N | tau |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 3-class | 93.12 | — | 87.18 | 85.71 | — | 88.67 | 396 | 0.75 |
| 5-class | 89.54 | 91.13 | 70.87 | 86.15 | 68.00 | 81.14 | 660 | 0.0 |

## Differences and scope

- Original ColorFP generation seeds, bias settings and raw outputs were not released.
- POGER does not specify the exact Alpaca checkpoint; a documented public candidate is used.
- The Llama-2 mirror's orphan added <pad> token is excluded by loading its original SentencePiece vocabulary.
- Refusal detection is an explicit heuristic, not the unpublished original filter.
- Prompt/group IDs are inferred from validated contiguous blocks of eight rows.
- Original questions are absent; the first 50 words of the human answer are used as continuation prompts.

Training groups are reserved: the fixed watermark detector requires no training.
Only ColorFP(fixed) is evaluated; no baseline or ColorFP(prefix) result is fabricated.

## 补充统计与复现差异

F1 和覆盖率均以百分数表示。短文本和拒判计入分母。

| 设置 | 测试组数（保留/原始） | 覆盖率 | 固定 tau=4 Macro-F1 | 拒判数量 |
|---|---:|---:|---:|---:|
| 3 分类 | 132/132 | 79.80 | 63.49 | 80 |
| 5 分类 | 132/132 | 74.70 | 37.42 | 167 |

本实验对应 samplepaper.tex 的 Table 1 类别设置，但不是原始提示词协议的逐样本复现。
结果标题必须标注 **“续写协议复现”**。不直接与采用原始问题的 baseline 数值比较优劣。

| 项目 | 论文描述／公开材料 | 本次实验 |
|---|---|---|
| 输入 | 原始问题或写作指令；POGER 发布文件未包含它们 | 同组人类文本前 50 个空白分隔词，保留原文空白和标点，所有候选模型共用同一字符串；不足 50 词则用全文 |
| 模型调用 | 未完全公开各模型提示模板 | 直接续写，不套用聊天／instruction 模板；这样保证共同续写输入一致，但可能影响聊天模型表现 |
| 检测文本 | 指纹嵌入的生成回答 | 只检测新生成的正文，不将人类前缀计入 T，不使用 POGER 现成的无水印模型回答 |
| 类别 | Table 1 三分类／五分类 | 三分类 GPT2-XL、LLaMA2-13B-Chat、Vicuna-13B-v1.5；五分类另加 GPT-J-6B、Alpaca-7B；不包含 human 类 |
| 权重 | POGER 公开代码使用 LLaMA2 Chat、Vicuna v1.5，未标明 Alpaca 精确检查点 | LLaMA2 使用 NousResearch 镜像，Alpaca 使用 chavinlo/alpaca-native；仓库 revision 和文件 SHA-256 单独记录，不能确认 Alpaca 与原论文完全一致 |
| 词表 | LLaMA2 镜像有超出模型嵌入表的附加 pad token | 加载同一原始 SentencePiece 词表，使用已有 unk 作 padding，不扩展嵌入；生成／检测共用分区 |
| 数据量 | POGER 的 9,282 条模型回答来自七种模型；samplepaper 写成五种 | 本次从官方人类文本恢复主题组，重新生成五模型子集；未将 9,282 当作五模型数量 |
| 划分 | 公开 train/val/test 文件约 7:2:1 | 保留官方 929/265/132 组，不重新随机划分；固定水印无需训练，默认仅生成验证／测试集 |
| 分组证据 | 没有显式 group_id | 根据连续八行的标签顺序及共同 source 验证并推断分组，保存整组哈希；该检查不能证明未公开的原始问题完全一致 |
| 重复样本 | 官方文本存在少量跨划分精确重复 | 保留原文件；test/train 有 2 个、train/val 有 2 个重复文本，test/val 为 0；这不是完整主题泄漏审计 |
| 采样 | 温度为 1.0，其余参数和全部种子未完整公开 | FP16、temperature=1、top_k=0、top_p=1、最多 256 个新 token、允许 EOS 提前结束、无重复惩罚、batch_size=8、seed=2026；各批种子保存到输出 |
| 水印 | 固定分区、半位指纹 | 固定 hash_key=15485863、delta=2、三／五位各自生成，h=ceil(k/2)，各颜色采用实际 gamma 和完整有效 T |
| 过滤 | 拒答或超过 350 词的回答被过滤，规则未完整公开 | 使用预先固定的拒答启发式；同设置中任一模型触发过滤则剔除整组，并保存审计；短／空输出保留为证据不足 |
| 阈值 | 网格搜索的具体划分和区间未完全明确 | 仅在 val 上搜索 0..8、步长 0.25；锁定后评估 test，另报告固定 tau=4；不按测试结果调参 |
| 归因 | 多颜色 Z 分数恢复指纹 | 遍历全部候选 tokenizer，不用真实标签选择 tokenizer；唯一精确匹配才归因，歧义／不匹配／证据不足保留为拒判并计入 FN |

每种设置过滤前：验证集 265 组、测试集 132 组。
三分类应生成 795+396=1,191 条，五分类应生成 1,325+660=1,985 条，合计 3,176 条。
最终报告必须同时列出过滤后测试量、各类别 F1、Macro-F1、覆盖率、阈值及拒判数量。

四个缺失模型下载约 91 GB 是磁盘权重总量，不是显存需求：
GPT-J 约 12.1 GB、LLaMA2 约 26.0 GB、Vicuna 约 26.0 GB、Alpaca 约 27.0 GB。
Alpaca 公开权重以 FP32 存储，但推理加载为 FP16。实验按 GPU 分配逐个加载模型。

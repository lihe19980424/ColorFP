> 迁移后的路径配置和新一轮实验命令见根目录 README.md 与 docs/REPRODUCING.md。下文的 seed2026 目录用于定位已归档实验。

# Baseline 复现目录

每种方法独立维护配置、来源、特征缓存、训练模型、日志和结果，不修改 MarkLLM 原有水印／baseline 流水线。

| 方法 | 目录 | 首轮任务 |
|---|---|---|
| Sniffer | [sniffer](sniffer/README.md) | POGER 八分类黑盒主实验、QA→Writing、Writing→QA |
| T5-Sentinel | [t5_sentinel](t5_sentinel/README.md) | POGER 八分类主实验、QA→Writing、Writing→QA |
| SeqXGPT | [seqxgpt](seqxgpt/README.md) | POGER 八分类黑盒主实验、QA→Writing、Writing→QA |
| DNA-GPT | [dna_gpt](dna_gpt/README.md) | White 五分类主实验、Black 本地五分类补充实验 |
| POGER | [poger](poger/README.md) | 作者公开七模型特征的八分类主实验、QA→Writing、Writing→QA |

必须区分类别数量和模型访问设置。POGER Table 2 的大多数方法和 Table 4 是八分类，
包括 human 与七种生成模型；其中概率提供模型可以只是两个代理。
不能把八分类结果中的五列求平均，当作重新训练的五分类 baseline。
本轮 Sniffer 使用 POGER 原始无水印文本，其结果也不应直接与 ColorFP 带水印续写的三／五分类比较。

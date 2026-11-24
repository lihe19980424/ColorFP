> 迁移后的路径配置和新一轮实验命令见根目录 README.md 与 docs/REPRODUCING.md。下文的 seed2026 目录用于定位已归档实验。

# DNA-GPT：POGER 原始文本上的独立复现

实现位置：`baseline_experiments/dna_gpt/`。不修改 MarkLLM 水印代码或其他 baseline。
使用 POGER 原始、无水印 test 文本，不使用 ColorFP 的带水印续写。

## 当前运行：K=3 加速版本

按用户要求，当前五个候选模型统一使用 **K=3**，其余参数不变。
配置 `protocol_k3.json`；目录 `runs/poger5_k3_seed2026`；日志 `run_poger5_k3.log`。
原 `protocol.json` 的 K=10 及 `runs/poger5_seed2026` 已完成结果保留用于对照。
K=3 相比 K=10 减少70%的采样条数，实际耗时收益取决于批量并行与模型大小；
平均分数的采样方差会增大，结果应标注“K=3 加速协议”，不能称为 K=10 精确复现。

GPT2-XL 已存的 K=10 样本仅保留固定顺序的前3条，重新计算全部 W/B 分数。
未按正确率、标签或分数挑选续写。剩余样本和其他模型直接生成3条，五个候选均以3条评分。
旧样本的首3条不保证与同种子、新批量3的重新运行逐字节相同，二者都来自原采样分布。
来源、样本哈希和索引保存在新 run 的 `REUSE_MANIFEST.json` 和各记录的 `reuse` 字段。
迁移脚本位于 `baseline_experiments/dna_gpt_reduce_sampling.py`，没有修改归档算法代码。
复用条目的 `seconds=0` 表示本轮未重新生成；历史耗时保存在 `reuse.original_compute_seconds`。

恢复当前任务：

```bash
CUDA_VISIBLE_DEVICES=0 \
python -u -m baseline_experiments.dna_gpt.run \
  --config baseline_experiments/dna_gpt/protocol_k3.json \
  --run-dir baseline_experiments/dna_gpt/runs/poger5_k3_seed2026
```

下文 K=10 参数和原始命令描述保留为最初协议，当前使用本节 K=3 配置。


## 任务与范围

- 主任务为 DNA-GPT White 五分类：GPT2-XL、GPT-J-6B、Llama-2-13B-chat、Vicuna-13B-v1.5、Alpaca-7B。
- 排除 human、GPT-3.5、GPT-4。共 132 个测试组 × 5 类 = 660 条。
- 同批重新生成结果计算 DNA-GPT Black **五分类补充实验**，不是 POGER 的 Black 七分类。
- POGER Table 2 对照宏 F1：White 五分类 49.91%；Black 七分类 40.53%。后一个值不能与本地 Black 五分类直接比较。
- 无训练、无验证集调参；对所有候选模型独立计算分数，再取 argmax 归因。相同最高分按预先固定的类顺序决策，同时报告 tie 数量。缺失／非法分数返回证据不足，计入评估。
- 输出 QA、Writing 的测试集子集指标。这是无训练算法的领域分组评估，不声称复现有训练迁移过程；POGER Table 4 未报告 DNA-GPT。

## 来源及公式选择

论文：[DNA-GPT: Divergent N-Gram Analysis for Training-Free Detection of GPT-Generated Text](https://arxiv.org/abs/2305.17359)，ICLR 2024。
官方仓库：https://github.com/Xianjun-Yang/DNA-GPT ，固定提交 `4130c939f1e302c8bf6fd0c9fea0d939a46fdd40`。
`upstream/` 保留原始参考文件、MIT 许可证和逐文件 SHA256 来源清单。

- WScore：原始后半文本的平均 token log-prob，减去 K 条续写各自平均 token log-prob 的均值，越高越倾向此来源。使用官方白盒 notebook 的长度归一化，FP32 cross-entropy 计算原始模型概率，不使用经过温度／top-k 调整的采样概率。额外输出不按 token 数归一化的论文形式 `wscore_sum` 作敏感性检查。
- BScore：采用论文 Eq. 3.1，n=4..25（含25），权重 n log(n)，集合交集除以原始后半文本的不同 n-gram 数及续写词数，最后除以 K。采用官方 ROUGE 风格小写、字母数字、Porter stemming 分词，不移除停用词。
- 官方 UI 脚本与论文不同：使用 multiset、只遍历1..24，另有非零项归一化及字典序号参与权重的问题。本实现不直接照搬这些行为；额外报告 `bscore_multiset`，仅替换为多重集合统计，其余遵循论文，**不称为官方脚本精确复现**。
- 空续写的黑盒贡献为0，仍计入 K 分母。白盒包含模型实际生成的第一个 EOS，不包含后面的批处理 padding。Black 解码时去除特殊 token。

## 固定协议及与论文的差异

配置见 `protocol.json`，seed=2026，前缀为每条被检测文本前50%的**字符**，K=10，temperature=0.7，top_k=50，top_p=1.0，max_new_tokens=300，不强制最短长度。不使用 chat template 或水印偏置。

1. POGER 未发布 DNA-GPT 多分类适配源码，本文采用跨候选来源分数 argmax；不能声称与原作者私有实现完全一致。
2. 数据没有原问题。使用被检测文本自己的前半部分作为续写输入，不额外加入原问题，和此前 ColorFP 的“人类文本前50词”协议不同。
3. 原仓库局部脚本将名为 max_new_tokens 的参数传给 max_length，而论文仅写最大 token 长度300。本次明确解释为最多生成300个新 token，保留前缀；这项选择会影响长度及计算量。
4. 原文按字符切分可能切断单词。本实现分别 tokenize prefix（含模型默认 BOS）和 suffix（不添加特殊 token），拼接后仅评分 suffix。明确固定 token 边界，不悄悄丢弃跨边界 token。对 SentencePiece，分段编码可能引入边界空格，这是可记录的协议差异。
5. 长前缀仅在超出模型上下文预算时从左裁剪，逐条记录。对长目标用滑动上下文评分，保留全部目标 token。
6. top_k=50、top_p=1 显式固定，避免各模型 generation_config 隐式改变采样分布。原论文未详细公开这些设置。
7. Llama-2 使用 NousResearch 公共镜像及既有 tokenizer 修复：原始 SentencePiece 词表，移除镜像孤立的越界 pad。Alpaca 使用 chavinlo/alpaca-native；POGER 未明确其原始 checkpoint。模型身份保存在 manifest。
8. 仅测试未加水印的原始 POGER 文本。不重新生成整个 POGER 数据集，也不使用测试标签选择参数或候选。

以上限制使本结果属于**有明确协议说明的复现**，不是逐项完全一致的论文重跑。

## 运行

在 `${REPO_ROOT}` 下，使用支持 A800 的 markllm 环境：

```bash
python -m unittest baseline_experiments.dna_gpt.test_dna_gpt -v
CUDA_VISIBLE_DEVICES=0 \
python -u -m baseline_experiments.dna_gpt.run \
  --run-dir baseline_experiments/dna_gpt/runs/poger5_seed2026
```

重复同一命令恢复运行。`--candidate gpt2-xl` 可仅运行一个候选来源；`--evaluate-only` 仅重建指标。
修改配置、数据或代码必须建立新 run，防止混用缓存。同目录使用文件锁防止并发写入。

`smoke_protocol.json` 是 K=2、生成16个新 token 的管线检查配置，**不能作为论文实验结果**。

产物：

- `manifest.json`：数据／代码哈希、参数、模型来源；`samples.jsonl`：文本切分和原始标签。
- `candidates/<model>/test_*.json`：每次续写文本／token IDs、前缀／目标 IDs、逐续写 log-prob、W/B 分数、随机种子、耗时。
- `predictions.jsonl`：所有候选分数、最终预测、并列情况；`metrics.json`：宏 F1、各类 F1、混淆矩阵、证据不足数。
- 每样本每候选完成后原子写入。最终指标要求所有候选／样本齐全，不用部分结果冒充完整结果。

## K=3 正式结果

北京时间2026-11-17 22:59全部完成。White五分类 Macro-F1 **57.32%**，
Black五分类补充 **35.75%**。3300个候选／样本记录均按3条续写评分，已复核逐样本预测和F1。
Black结果并列88/660条；K=3、类别数量及其他协议差异见上文。
完整结果：[RESULTS.md](runs/poger5_k3_seed2026/RESULTS.md)；
核验：[VALIDATION_REPORT.json](runs/poger5_k3_seed2026/VALIDATION_REPORT.json)。

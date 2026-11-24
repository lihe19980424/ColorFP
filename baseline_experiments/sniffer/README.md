> 迁移后的路径配置和新一轮实验命令见根目录 README.md 与 docs/REPRODUCING.md。下文的 seed2026 目录用于定位已归档实验。

# Sniffer：POGER 八分类黑盒设置复现

首轮使用 POGER 的原始无水印文本，完成八分类主实验及 QA→Writing、Writing→QA。
包含 human、GPT2-XL、GPT-J、LLaMA2、Vicuna、Alpaca、GPT-3.5、GPT-4。
这不是 ColorFP 前 50 词续写实验；也不是 SnifferBench 原始语料上的实验。
当前进度以 [STATUS.json](runs/poger8_blackbox_seed2026/STATUS.json) 为准。
完整 F1 仅在所有代理特征、训练及测试完成后写入 `results/RESULTS.md`。

## 来源与实现选择

- 原论文：[Origin Tracing and Detecting of LLMs](https://arxiv.org/abs/2304.14072)，方法见 Section 3.1。
- 官方代码：[OpenLMLab/Sniffer](https://github.com/OpenLMLab/Sniffer)，固定 commit
  `002659bf15ace5b8db0c77c2bc48fc12947ccd64`。
- 已保存只读参考源码、Apache-2.0 LICENSE 及逐文件哈希到 [upstream](upstream/SOURCE_MANIFEST.json)。
- 数据和黑盒代理设置：[POGER](https://github.com/ICTMCG/POGER)，
  IJCAI 2024 Section 5.1、5.3，Table 2、4。

Sniffer 论文描述“线性分类器”和每对模型的 3 类特征；公开代码 `sniffer/train.py`
使用 300→300 两层隐藏层、Dropout=0.5 的 MLP，并额外使用差值标准差。
本次选择**公开代码版 MLP 和四种两两特征**，不将其冒充与论文文字完全一致的线性版本。

官方仓库提供 PPL 计算和分类器，但训练脚本调用的完整特征后端没有包含在固定版本中。
因此词级对齐直接调用原版 `sniffer_ppl_calculation.py`，特征组合按论文和公开字段重建：

1. 获取每个代理的逐 token 负对数概率（NLL）和序列平均 NLL。源码虽称 PPL，实际返回的是 NLL，未取指数。
2. 调用官方 BBPE/SentencePiece 字节对齐，保留其单词及空白字符分段。
3. 取各模型共同有效区间，跳过没有条件概率的首 token 所覆盖的词。
4. 数据集均值只在当前场景的训练集拟合，再对每条文本每个模型的对齐 NLL 做 L1 归一化。
   对齐曲线的正标量均值归一化会被后续 L1 抵消；原始序列平均 NLL 仍单独作为特征保留。
5. 每对模型计算 `mean(a < b)`、`std(a-b, ddof=0)`、Pearson、Spearman；常量曲线相关系数定义为 0。
   Spearman 使用平均并列秩。字段顺序与公开训练代码一致。

本次两个代理共 `2 + 4*C(2,2) = 6` 维特征。
归一化组合、std 具体定义及常量曲线处理是明确记录的重建选择，POGER 没有公开其 Sniffer 完整适配代码，
不能保证逐数值复现论文中的 58.04／57.50／53.16。

## 数据与模型

原始文本：`${DATA_ROOT}/POGER/data/multiclass`，保留 7,432／2,120／1,056 条 train/val/test。
OOD：`${DATA_ROOT}/POGER/data/OOD`。已验证六个官方文件的完整八行分组哈希，
与 multiclass 的对应域子集一致，不重新划分：

| 场景 | train | val | test |
|---|---:|---:|---:|
| In-Dist. | 7,432 | 2,120 | 1,056 |
| QA→Writing | 4,592 | 1,320 | 408 |
| Writing→QA | 2,840 | 800 | 648 |

QA 为 Quora-SAID、ELI5；Writing 为 IELTS、BBC-News。
官方数据存在少量 train/test 和 train/val 精确重复文本；本次保留官方划分，并在结果中说明。

按 POGER 黑盒协议使用两个代理，而非五个候选模型的内部概率：

| 代理 | 仓库 | revision | 磁盘权重 |
|---|---|---|---:|
| GPT-Neo 2.7B | EleutherAI/gpt-neo-2.7B | e24fa291132763e59f4a5422741b424fb5d59056 | 约 10.7 GB |
| LLaMA 7B | huggyllama/llama-7b | 4782ad278652c7c71b72204d462d6d01eaaf7549 | 约 13.5 GB |

使用 LLaMA 1 代 7B，不替换成 LLaMA2 或 Alpaca。
POGER 未标明其 LLaMA 7B 转换仓库的精确 commit，因此将本次公开转换版本单独记录。
下载重用项目中已测试的断点续传工具，校验 Hugging Face LFS SHA-256；不重复下载两种权重格式。
推理使用 FP16 权重和 FP32 交叉熵，单模型 batch=4、最多 1,024 token。
全部 10,608 条文本的两个 tokenizer 预检查均未触发截断。
原始文本不套聊天模板、不重新生成；不调用 GPT-3.5／GPT-4 API。

## 训练与评估

沿用公开代码的 MLP、全批次 Adam、lr=0.001、10,000 epochs，固定 seed=2026。
每 100 epochs 在验证集评估，最高 Macro-F1 优先，然后较低交叉熵、较早 epoch。
**纠正公开示例中的评估方式**：评估时关闭 dropout，使用独立 val 选 checkpoint，
不反复查看 test 来选训练轮次。保存 checkpoint 后才评估对应 test。

三个场景分别初始化分类器和训练集归一化；OOD 仅使用源域 train/val，目标域不参与拟合或选模型。
每类 precision/recall/F1、Macro-F1、accuracy、混淆矩阵和逐条预测均保存。
所有类别是正常 softmax 分类，没有水印检测器的拒判逻辑。

## 命令

```bash
cd ${REPO_ROOT}
python3 -B -m colorfp_experiments.download_models \
  --config baseline_experiments/sniffer/protocol.json --workers 3 --range-workers 8

python -B -m unittest \
  baseline_experiments.sniffer.test_sniffer -v

python -B -m baseline_experiments.sniffer.run prepare \
  --run-dir baseline_experiments/sniffer/runs/poger8_blackbox_seed2026

python -B -m baseline_experiments.sniffer.orchestrate \
  --run-dir baseline_experiments/sniffer/runs/poger8_blackbox_seed2026 \
  --gpu 0 --download-models
```

调度程序等待代理文件校验完成，依次提取两模型的三份 split 特征，最后训练与评估。
`--download-models` 让调度程序管理断点续传：网络错误导致下载器退出后间隔 60 秒重试，
默认最多 6 次；已完成模型保持不变，所有权重仍须通过 SHA-256 校验。
使用此选项时无需运行前面的独立下载命令，也不要同时启动另一个下载器。
只使用 A800 第 1 张，避开已被其他任务占用的第 0 张；每批原子写入并可断点恢复。
代码、数据及配置哈希发生变化时需要新建 run，避免混合不同实验。

日志：[download_models.log](logs/download_models.log)、[orchestrator.log](logs/orchestrator.log)。
恢复后的受管下载日志位于 `runs/poger8_blackbox_seed2026/logs/download_models.log`；
该路径和当前重试次数也会写入运行目录的 STATUS.json。
运行目录包含 samples、raw、model_manifests、每场景的 classifier.pt／normalizer.json、
验证曲线、逐样本预测及最终报告。复用的项目通用部分仅为 JSON/分组工具及下载器，未调用水印检测逻辑。

## 已完成验证

- 7 项单元／端到端测试通过，覆盖特征数值、共同对齐区间、常量相关系数、分域拟合和 checkpoint 保存。
- 全部 10,608 条文本的两种 tokenizer 对齐预检查通过，见 [tokenizer_preflight.json](logs/tokenizer_preflight.json)。
- A800 实测微型随机 GPT-Neo/LLaMA 架构：批量与逐条 NLL 一致，和原版 PPL 对齐结果一致。
  FP32 与原版 FP16 交叉熵最大差异小于 0.004，见 [gpu_smoke.json](logs/gpu_smoke.json)。
  这些是工程验证，不是正式 Sniffer 检测分数。

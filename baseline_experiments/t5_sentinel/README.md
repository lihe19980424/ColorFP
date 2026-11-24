> 迁移后的路径配置和新一轮实验命令见根目录 README.md 与 docs/REPRODUCING.md。下文的 seed2026 目录用于定位已归档实验。

# T5-Sentinel：POGER 八分类主实验及 OOD

采用原始 POGER 无水印文本，类别为 Human、GPT2-XL、GPT-J、LLaMA2、Vicuna、Alpaca、GPT-3.5、GPT-4。
每个类别对应 `<extra_id_0>` 至 `<extra_id_7>`，微调 T5 输出“类别 sentinel token + EOS”。
测试时比较第一个 decoder step 在这八个 token 上的 logits；没有额外分类头。

原论文：[Token Prediction as Implicit Classification to Identify LLM-Generated Text](https://aclanthology.org/2023.emnlp-main.810/)。
官方实现：[MarkChenYutian/T5-Sentinel-public](https://github.com/MarkChenYutian/T5-Sentinel-public)，
固定 commit `cd600a0c577fb73592eacedd7cd5aae2e0950e5e`，源码及 MIT LICENSE 保存在 upstream。
来源和逐文件 SHA-256 见 [SOURCE_MANIFEST.json](upstream/SOURCE_MANIFEST.json)。

## 训练协议

使用官方 `settings.yaml` 的 T5-small、512 token 上限、15 epochs、AdamW、lr=1e-4、
weight_decay=5e-5、micro batch=16、有效 batch=128。
原始 T5-small 使用 `google-t5/t5-small` 的固定 revision，详见 [protocol.json](protocol.json)。
该模型约 242 MB；推理和训练使用 FP32，seed=2026，无学习率 scheduler。

每个场景独立从原始 T5-small 初始化，按官方 criterion 选择**验证 accuracy 最高**的 epoch，
并列保留更早 checkpoint；同时记录验证 Macro-F1，最终报告测试集逐类 F1、Macro-F1、accuracy、混淆矩阵。
test 不参与 checkpoint 选择。

| 场景 | train 样本 | val 样本 | test 样本 |
|---|---:|---:|---:|
| In-Dist. | 7,432 | 2,120 | 1,056 |
| QA→Writing | 4,592 | 1,320 | 408 |
| Writing→QA | 2,840 | 800 | 648 |

QA=Quora-SAID+ELI5，Writing=IELTS+BBC-News。
验证 POGER 官方 OOD 六个文件的完整八行分组哈希与域子集一致，不重新划分。
域迁移的训练与 checkpoint 选择均限源域，测试为目标域。

## 与公开实现／论文的差异

- POGER 未发布其完整 T5-Sentinel 适配配置；本次采用 T5-Sentinel 原作者公开参数，适配 POGER 八类。
  因而不能保证逐数值复现 POGER 的 77.08／47.23／53.19。
- 公开脚本含 SnifferBench 特定的 LLaMA 裁剪（移除 75 词、限制后续 256 词）；本次对 POGER 各类原始完整回答统一 tokenize，最多 512 token，记录截断数。
- 公开训练代码累积 microbatch loss 直接相加；本次按各 microbatch 样本数加权平均，
  包括末尾不足 128 的 batch。已用数值测试验证等价于完整 batch 平均梯度。
- 官方推理调用 generate 时未传 attention mask；本次提供 mask，并直接计算首个 decoder step。
  已验证该结果与传 mask 的 `generate(max_new_tokens=1)` 完全一致。
- 公开推理会额外返回 hidden states；本次不申请未使用的 hidden states，保留同一类别 token logits。
- 原始官方数据存在少量跨 train/val/test 精确重复文本，保留原划分；当前仅固定一个随机种子。
- 不把五／三分类 ColorFP 带水印续写结果与此八分类原始无水印结果视作直接公平比较。

## 运行与状态

```bash
cd ${REPO_ROOT}
python3 -B -m colorfp_experiments.download_models \
  --config baseline_experiments/t5_sentinel/protocol.json --workers 3 --range-workers 8

python -B -m unittest \
  baseline_experiments.t5_sentinel.test_sentinel -v

CUDA_VISIBLE_DEVICES=0 \
python -B -m baseline_experiments.t5_sentinel.run \
  --run-dir baseline_experiments/t5_sentinel/runs/poger8_seed2026
```

当前运行在 A800 第 1 张，避开第 0 张已有任务。
实时状态：[STATUS.json](runs/poger8_seed2026/STATUS.json)。
日志：[train.log](logs/train.log)。
每 epoch 保存可恢复的 optimizer／RNG／model checkpoint，验证最优权重保存为 best.pt。
每场景完整验证曲线、选中 epoch、逐样本类别概率和混淆矩阵保存在 results 目录。
三场景结束后生成 `results/RESULTS.md` 和 `results/summary.json`。
恢复命令与启动命令相同；代码或配置改变时须新建 run。

## 正式运行完成

北京时间 2026-11-17 16:16 完成。主实验／QA→Writing／Writing→QA Macro-F1 分别为 64.91%、28.30%、37.03%。
逐样本 F1 和验证集 checkpoint 选择已复核一致。

完整结果：[RESULTS.md](runs/poger8_seed2026/results/RESULTS.md)。
论文差值和诊断：[PAPER_COMPARISON.md](runs/poger8_seed2026/results/PAPER_COMPARISON.md)。

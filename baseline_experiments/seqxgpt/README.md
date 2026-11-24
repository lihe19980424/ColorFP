> 迁移后的路径配置和新一轮实验命令见根目录 README.md 与 docs/REPRODUCING.md。下文的 seed2026 目录用于定位已归档实验。

# SeqXGPT：POGER 八分类黑盒设置复现

任务：八分类 In-Dist.、QA→Writing、Writing→QA。类别为 human 与七模型。
采用 POGER 原始无水印文本，官方 train/val/test 不重排。
每个 OOD 方向仅源域训练／验证、目标域测试。

## 官方来源

[Jihuai-wpy/SeqXGPT](https://github.com/Jihuai-wpy/SeqXGPT)，固定 commit
`da2f264160c12a95c9573c4820fefaa75a68a0f9`，源码和 Apache-2.0 LICENSE 保存于 upstream。
逐文件哈希见 [SOURCE_MANIFEST.json](upstream/SOURCE_MANIFEST.json)。
参考官方 `SeqXGPT/SeqXGPT/model.py`、`dataloader.py`、`train.py`。

## 模型与数据

POGER 黑盒设置使用 GPT-Neo 2.7B 与 LLaMA 7B 两个代理。
复用已完成 Sniffer 实验的**原始词级 NLL**，不使用 Sniffer 聚合特征或分类结果。
已验证 SeqXGPT 官方 `backend_utils.py` 与 Sniffer 官方 `sniffer_ppl_calculation.py`
逐字节相同，词级对齐一致。
运行时核验缓存代码哈希、样本集合、原文 SHA-256、代理推理身份和各个对齐序列。
共同区间取最大有效起点及最短有效终点，保留词及空白字符位置，不做 L1 归一化（与官方 dataloader 一致）。
原始代理 NLL 使用 FP16 权重、FP32 交叉熵，代理 checkpoint 固定到 Sniffer 的 model_manifests。

| 场景 | train | val | test |
|---|---:|---:|---:|
| In-Dist. | 7,432 | 2,120 | 1,056 |
| QA→Writing | 4,592 | 1,320 | 408 |
| Writing→QA | 2,840 | 800 | 648 |

QA=Quora-SAID+ELI5，Writing=IELTS+BBC-News，官方 OOD 子集已在缓存数据准备阶段逐组验证。
原始公开文件存在少量跨 split 精确重复文本，保留官方划分。
不把此八分类原始文本实验当作 ColorFP 三／五分类续写协议的直接对比。

## 序列标注与训练

共享五层 CNN：64(kernel 5)、128(kernel 3)×3、64(kernel 3)，ReLU，stride=1，无 bias。
每个代理分别通过同一个 CNN，拼接后输入 LayerNorm、两层 Transformer、Dropout=0.1、32 类 BMES 输出头。
两个代理的拼接宽度为 128，16 heads，feedforward=512。
保留官方位置编码公式（其指数与标准 sinusoidal encoding 不同），并采用官方固定 1024 位置 padding。
训练对有效位置计算 cross-entropy，padding 标签为 -1。
无原始人类前缀标注：POGER 文件为独立回答，全文属于当前类别，完整共同特征区间标为对应 BMES。

公开代码的 CRF 转移初值为 0，训练 loss 只包含 token CE，CRF 参数不参与 loss，因此转移始终为 0。
本次直接用 BMES 合法转移约束的零转移 Viterbi 解码，避免安装 fastNLP 及其无关依赖。
与官方默认一样不额外添加 start/end 可训练分数；非法转移分数为 -10000。
多数投票只计算来源类别，去掉 BMES 前缀；并列采用最先出现的类别（与官方 Counter 规则一致）。
类别名包含连字符，本次使用 tag_id//4 映射来源，修正公开脚本 `tag.split('-')[-1]`
会错误截断 `gpt-j-6b` 等 POGER 名称的问题。

沿用官方默认：20 epochs、batch=32、lr=5e-5、AdamW betas=(0.9,0.98)、eps=1e-8、
weight_decay=0.1、10% warmup + linear decay。沿用公开代码的 no_decay 名称匹配规则。
seed=2026，FP32 训练；三个场景分别初始化。
每个 epoch 在 val 上计算文档 Macro-F1，最高优先，并列取较低序列 CE、再取较早 epoch。
checkpoint 锁定后只评估 test；公开示例每轮查看 test 的流程未沿用。
保存文档预测、BMES 序列、逐类 F1 和混淆矩阵。

## 复现差异与限制

- 原 SeqXGPT 为四代理，公开网络将输入数和 embedding_size 固定为 4／256。
  本次按 POGER 两代理协议改为 2／128，保持每通道 64 维输出及共享 CNN。
  POGER 没有公开其具体 SeqXGPT 双代理适配方式，无法确认是否采用相同宽度，不能保证逐数值复现 61.02／59.07／54.94。
- 重用官方对齐且已验证内容的 NLL 缓存，原始概率由本次固定的两个代理 checkpoint 计算；精确模型转换版本与 POGER 未完全可核对。
- 两个代理序列取共同有效起点后才构造 BMES，避免按未裁剪原文长度生成标签导致错位。
- 使用直接实现的等价零转移 Viterbi，保留 CNN／Transformer 的数学结构与官方位置编码；未逐行调用官方 fastNLP 模型。
- 官方源码没有独立验证集 checkpoint 选择；本次按 val 选模型，防止测试集参与训练选择。
- 每个回答仅有一个来源类别，不运行 SeqXGPT 原论文的混合来源句子定位实验。

## 运行

```bash
cd ${REPO_ROOT}
python -B -m unittest \
  baseline_experiments.seqxgpt.test_seqxgpt -v

CUDA_VISIBLE_DEVICES=0 \
python -B -m baseline_experiments.seqxgpt.run \
  --run-dir baseline_experiments/seqxgpt/runs/poger8_blackbox_seed2026
```

状态：[STATUS.json](runs/poger8_blackbox_seed2026/STATUS.json)。
日志：[train.log](logs/train.log)。代码、缓存身份、配置和来源保存于 manifest。
每 epoch 原子保存 optimizer／scheduler／model／RNG，可用相同命令恢复。
全部场景结束生成 `results/RESULTS.md`、`results/summary.json`。
修改配置或代码须另开 run，以免混合不同协议。

已通过 4 项测试：BMES 构造、受约束解码与穷举一致且忽略 padding、投票并列规则、网络形状与有限梯度。

## 正式运行结果

北京时间 2026-11-17 17:05 完成。三个场景均训练 20 epochs。
域内／QA→Writing／Writing→QA Macro-F1 分别为 61.02%、58.69%、55.59%。
已复核逐样本 F1、BMES 合法转移、多数投票和验证集 checkpoint 选择。
完整结果：[RESULTS.md](runs/poger8_blackbox_seed2026/results/RESULTS.md)。

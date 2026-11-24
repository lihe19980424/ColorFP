> 迁移后的路径配置和新一轮实验命令见根目录 README.md 与 docs/REPRODUCING.md。下文的 seed2026 目录用于定位已归档实验。

# ColorFP(fixed)：POGER 三分类／五分类续写协议复现

本目录独立于原 MarkLLM 的 baseline 流水线，调用已有 ColorFP 配置、分区、
LogitsProcessor 和 detect_watermark 接口。批量生成使用 Hugging Face generate，
逐批保存续写正文；不对已经下载的无水印模型回答冒充水印检测实验。

## 范围与必要的复现差异

- 三分类：GPT2-XL、LLaMA2-13B-Chat、Vicuna-13B-v1.5。
- 五分类：以上三种，加 GPT-J 6B、Alpaca-7B；不包含 human 类。
- 仅运行 ColorFP(fixed)，不复现 baseline 或前缀版本。
- POGER 发布的是人类回答与七模型回答，没有原始问题／写作指令。
  用户已明确选择前 50 词续写协议，protocol.json 的 prompt_mode=prefix。
  正式结果标记为“续写协议复现”，不声称使用了论文的原始问题／写作指令。
- 可提供原始 prompt，或者明确选择人类文本前 50 个词的续写协议。
  后者保留所有模型共享同一输入，但不同于论文的原始问答／写作指令；报告会明确标注。
  完整差异见 [PROTOCOL_DIFFERENCES.md](PROTOCOL_DIFFERENCES.md)。
- POGER 官方代码只写 /path/to/alpaca-7b，没有公开精确 Alpaca 检查点；
  配置使用 chavinlo/alpaca-native 作为公开候选，不能声称权重完全一致。
- LLaMA2 使用 NousResearch 的公开镜像。镜像额外注册了超出嵌入表的
  <pad>=32000；实验适配器从同一 tokenizer.model 加载原始 SentencePiece
  词表，用已有 <unk> 作 padding，不扩展模型嵌入、不修改旧算法。
- 原论文未公开完整生成参数、ColorFP 原始输出和全部随机种子。
  本目录记录具体选择，因此结果不会被标为逐样本完全一致的复现。

## 数据与统计协议

输入：${DATA_ROOT}/POGER/data/multiclass/{train,val,test}.jsonl。
已核对每八行对应同一主题的 human + 七模型，标签次序和 source 全部一致。
恢复的 group_id 为 split:顺序编号，同时保存整组内容哈希与人类文本哈希。
官方划分保持不变：train 929 组、val 265 组、test 132 组。
这些是从文件排列验证的分组，不是作者发布的显式 group_id。

ColorFP 不训练分类器，因此 train 组保留但默认不生成。
在 val 上网格搜索同一个全局 tau（0..8，步长 0.25），选择最高 Macro-F1；
平局优先覆盖率高，再优先接近初始 tau=4，最后取较小 tau。
阈值锁定后才读取测试评分并计算结果，禁止根据测试 F1 调整参数。
另报告 tau=4 的固定阈值结果，便于理解校准的作用。

生成参数：delta=2、固定 hash_key=15485863、温度 1.0、top_k=0、top_p=1、
max_new_tokens=256、min_new_tokens=0、无重复惩罚和 beam search。
这些不是作者已公开的全部原始参数，具体值可在生成前修改 protocol.json。
每个 setting 使用 k 位指纹、ceil(k/2) 个 1；三分类与五分类分别生成，
不能把同一套三位水印文本当作五位实验复用。

同一 setting、split 内，若任一模型的生成输出拒答或超过 350 个词，
该主题整组剔除。拒答规则是 data.py 中预先固定的启发式，并非原论文未公开规则。
短文本／空生成不会因为低检测分数被剔除，而是计为证据不足，进入错误分母。
所有拒答、超长和组级过滤原因保存到 filter_audits。

检测只读续写正文，使用全部候选模型的 tokenizer 各自评分；
不按已知真实标签选择 tokenizer。唯一精确指纹匹配才归因；多个匹配为歧义，
无匹配或证据不足保留为拒判。拒判计入真实类别的 FN，不从 F1 分母删除。
报告每类 precision/recall/F1、Macro-F1、accuracy、coverage、混淆矩阵和拒判数量。

## 权重下载

当前已有 GPT2-XL；其余权重使用 protocol.json 中对应路径。
下载固定到仓库 commit，只取推理所需文件，不下载重复格式的权重。
每个 LFS 文件与官方 SHA-256 核对；完成前 COLORFP_DOWNLOAD.json 标记为 downloading。
大文件可按 HTTP Range 并行断点续传，不覆盖已有未登记模型目录。
四个缺失模型下载量约 91 GB（公开 Alpaca 是 FP32 存储，运行时加载为 FP16）。

```bash
cd ${REPO_ROOT}
python3 -B -m colorfp_experiments.download_models --workers 8 --range-workers 8
```

## 准备正式运行

续写协议需要明确选择：

```bash
python3 -B -m colorfp_experiments.run prepare \
  --run-dir colorfp_experiments/runs/poger_prefix50_seed2026 \
  --prompt-mode prefix
```

若提供原始 prompt，文件为 JSONL，每行包括 group_id 或 split/group_index，以及 prompt：

```json
{"group_id":"test:0000","prompt":"Original question or writing instruction"}
```

需要覆盖全部 train/val/test 组。

```bash
python3 -B -m colorfp_experiments.run prepare \
  --run-dir colorfp_experiments/runs/poger_original_seed2026 \
  --prompt-mode original --original-prompts /absolute/path/prompts.jsonl
```

两张 A800 各运行一个模型，依次处理其三位／五位设置，之后统一评分和评估：

```bash
python -B -m colorfp_experiments.orchestrate \
  --run-dir colorfp_experiments/runs/poger_prefix50_seed2026 \
  --batch-size 8 --wait-downloads
```

如需单独运行一阶段：

```bash
CUDA_VISIBLE_DEVICES=0 \
python -B -m colorfp_experiments.run generate \
  --run-dir colorfp_experiments/runs/poger_prefix50_seed2026 --model gpt2-xl

python -B -m colorfp_experiments.run score \
  --run-dir colorfp_experiments/runs/poger_prefix50_seed2026
python -B -m colorfp_experiments.run evaluate \
  --run-dir colorfp_experiments/runs/poger_prefix50_seed2026
python3 -B -m colorfp_experiments.report \
  --run-dir colorfp_experiments/runs/poger_prefix50_seed2026
```

运行目录包含 manifest、groups、逐批 generations、分区标识、模型来源、filter_audits、
全候选 scores、验证集阈值搜索曲线、test_predictions.jsonl 和 results/RESULTS.md。
每批随机种子固定，完成的 shard 原子写入，可断点续跑。
改变代码、prompt、batch_size、dtype 或模型来源时必须开新 run，避免混合实验。
固定同一硬件环境和执行方式才可比较逐次采样的完全一致性。

## 验证状态

```bash
python3 -B -m unittest colorfp_experiments.test_experiment -v
```

已完成分组、过滤、阈值校准和拒判计分的单元验证。
本地 GPT2-XL 在 A800 上实际完成三位／五位各两组 val、两组 test 的生成，
共 8 条；生成与检测分区标识一致。该结果只验证工程链路，不是多分类 F1。
工程样例位于 runs/gpt2_smoke_prefix，原始命令日志位于 logs/gpt2_smoke.log。
其 manifest 记录当时的代码哈希，后续代码校验增强后不覆写这个历史样例。

## 正式实验结果（续写协议复现）

已于北京时间 2026-11-16 22:27 完成全部 3,176 条生成、验证集阈值选择和测试集评估。
三分类测试集 Macro-F1 为 88.67%，五分类为 81.14%；阈值分别为 0.75 和 0.0。
固定 tau=4 时分别为 63.49% 和 37.42%，说明结果对阈值敏感。
全部测试样本保留；拒判计入 FN。已复核样本数量、过滤记录、阈值、指标和逐样本预测。

完整结果：[RESULTS.md](runs/poger_prefix50_seed2026/results/RESULTS.md)。

## OOD 实验（QA↔Writing）

已按 POGER Table 4 官方 OOD 分组完成五分类主实验和三分类补充实验。
源域验证集校准阈值后锁定到目标域测试，全部复用已核验的带水印续写与原始颜色分数。
五分类 QA→Writing Macro-F1=74.84%，Writing→QA=83.26%。
相对混合域 In-Dist.=81.14% 的变化分别为 -7.77%、+2.61%。

协议和复运行命令：[OOD_PROTOCOL.md](OOD_PROTOCOL.md)。
完整结果、逐类 F1、固定阈值和目标域自身校准对照：
[OOD RESULTS.md](runs/poger_ood_prefix50_seed2026/RESULTS.md)。

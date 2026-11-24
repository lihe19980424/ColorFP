# 从新目录运行复现

以下命令在 `Model_Provenance` 根目录执行。先按 README 配置数据、模型目录并安装依赖。新一轮输出使用 `rerun` 名称，避免混入本机已归档结果。随机种子仍由 protocol.json 的 seed=2026 决定，目录名仅用于区分运行。

## 接口

```python
from utils.transformers_config import TransformersConfig
from watermark.auto_watermark import AutoWatermark

# model 与 tokenizer 由调用者从配置指定的本地目录加载。
tc = TransformersConfig(model, tokenizer, device="cuda")
watermark = AutoWatermark.load("ColorFP", transformers_config=tc)
text = watermark.generate_watermarked_text(prompt, return_full_text=False)
result = watermark.detect_watermark(text)
```

核心默认配置分别是 `config/ColorFP.json`、`ColorFPPrefix.json`、`ColorFPFlexible.json`。fixed 要求 h=ceil(k/2)，prefix/flexible 支持显式恒重。通过配置类可覆盖指纹、注册表、k、h、delta、阈值等。跨 tokenizer 归因可使用 `watermark.colorfp.ColorFPAttributor`，实验入口会评估全部候选 tokenizer。

## fixed 三／五分类和 OOD

```bash
python -m colorfp_experiments.run preflight --output runs/preflight.json
python -m colorfp_experiments.run prepare \
  --run-dir colorfp_experiments/runs/fixed_rerun --prompt-mode prefix
python -m colorfp_experiments.orchestrate \
  --run-dir colorfp_experiments/runs/fixed_rerun --gpus 0
python -m colorfp_experiments.ood \
  --parent-run colorfp_experiments/runs/fixed_rerun \
  --output colorfp_experiments/runs/fixed_ood_rerun
```

`--gpus` 接受本机 CUDA 索引或 UUID。入口沿用已验证的 A800 生成检查。检测与表格导出可在 CPU 上执行。OOD 阈值使用来源域验证集。

## prefix 主实验、OOD 和完整配对攻击

先完成上一节 fixed 新实验。所有相关终端设置相同环境变量。

```bash
export MODEL_PROVENANCE_FIXED_RUN=colorfp_experiments/runs/fixed_rerun
export MODEL_PROVENANCE_FIXED_OOD_RUN=colorfp_experiments/runs/fixed_ood_rerun
export MODEL_PROVENANCE_RUN_TAG=rerun
python -m colorfp_prefix_experiments.adapter prepare \
  --variant prefix_onebit --run-dir colorfp_prefix_experiments/runs/prefix_onebit_rerun
python -m colorfp_prefix_experiments.adapter prepare \
  --variant prefix_half --run-dir colorfp_prefix_experiments/runs/prefix_half_rerun
```

攻击器需要本地 `roberta-base`、`dipper-paraphraser-xxl`、`t5-v1_1-xxl`。可在模型父目录使用对应上游 checkpoint。原实验身份记录在导出的 paired attack manifest 中。两个 GPU 终端分别执行以下命令。

```bash
CUDA_VISIBLE_DEVICES=0 python -m colorfp_prefix_experiments.orchestrate generate
CUDA_VISIBLE_DEVICES=1 python -m colorfp_prefix_experiments.orchestrate attack0
```

`generate` 完成两种 prefix 的全部生成，启动 CPU 主实验和 OOD，随后执行 matched prefix 攻击。`attack0` 顺序处理 fixed 与 one-bit prefix 攻击。来源生成未完成时会等待。也可在单张空闲 A800 上依次运行。

两个任务结束后执行数值汇总。

```bash
python -m colorfp_prefix_experiments.orchestrate finalize
```

新 prefix 生成保存在 `runs/prefix_*_rerun`，完整攻击保存在 `runs/paired_attacks_rerun`。状态、日志按 RUN_TAG 建立子目录。专用报告读取当前 RUN_TAG、FIXED_RUN 和 FIXED_OOD_RUN。发布的历史主表通过 `provenance.render_tables` 从整理后的历史结果生成。

## 五种 baseline

各方法的超参数、上游来源、近似项和模型身份见各自 README 与 protocol.json。以下为新八分类运行入口。

```bash
python -m baseline_experiments.sniffer.run prepare \
  --run-dir baseline_experiments/sniffer/runs/sniffer_rerun
python -m baseline_experiments.sniffer.orchestrate \
  --run-dir baseline_experiments/sniffer/runs/sniffer_rerun --gpu 0
CUDA_VISIBLE_DEVICES=0 python -m baseline_experiments.t5_sentinel.run \
  --run-dir baseline_experiments/t5_sentinel/runs/t5_rerun
CUDA_VISIBLE_DEVICES=0 python -m baseline_experiments.poger.run \
  --run-dir baseline_experiments/poger/runs/poger_rerun
CUDA_VISIBLE_DEVICES=0 python -m baseline_experiments.dna_gpt.run \
  --config baseline_experiments/dna_gpt/protocol_k3.json \
  --run-dir baseline_experiments/dna_gpt/runs/dna_rerun
```

SeqXGPT 复用 Sniffer 的代理特征。复制其 `protocol.json`，将 `cache_run` 改为 `baseline_experiments/sniffer/runs/sniffer_rerun`，通过 `--config` 与新的 `--run-dir` 运行 `baseline_experiments.seqxgpt.run`。

三／五分类重训适配器支持选择新的父缓存和输出位置。

```bash
export MODEL_PROVENANCE_SNIFFER_RUN=baseline_experiments/sniffer/runs/sniffer_rerun
export MODEL_PROVENANCE_POGER_RUN=baseline_experiments/poger/runs/poger_rerun
export MODEL_PROVENANCE_DNA_RUN=baseline_experiments/dna_gpt/runs/dna_rerun
export MODEL_PROVENANCE_COMPARISON_DIR=comparison_experiments/runs/rerun
CUDA_VISIBLE_DEVICES=0 python -m comparison_experiments.subsets --method sniffer --classes 3
```

method 支持 `sniffer`、`t5_sentinel`、`seqxgpt`、`dna_gpt`、`poger`，classes 支持 3 或 5。SeqXGPT 应先完成同类数 Sniffer。POGER 使用作者七通道特征与 frozen RoBERTa 缓存。DNA-GPT 复用同一候选集合的生成记录再计算子集 argmax。

## k=8 消融与定性实例

```bash
python -m colorfp_ablation.run prepare --run-dir colorfp_ablation/runs/ablation_rerun
CUDA_VISIBLE_DEVICES=0 python -m colorfp_ablation.orchestrate \
  --run-dir colorfp_ablation/runs/ablation_rerun \
  --models gpt2-xl gpt-j-6b Llama-2-13b-chat-hf vicuna-13b-v1.5 alpaca-7b
python -m colorfp_ablation.run evaluate --run-dir colorfp_ablation/runs/ablation_rerun
python -m colorfp_ablation.plot \
  --run-dir colorfp_ablation/runs/ablation_rerun --publish-paper-assets
```

Table 4 已有实际生成记录、token 着色和一致性审计，位于 `paper/qualitative_examples/colorfp_fixed_table4/`。`python -m qualitative_experiments.table4 --render-only` 可从现有原始记录重新排版。重新生成定性文本需要为新轮次另设输出位置，现有论文实例保留生成时身份。

## 读取发布结果

```bash
python -m provenance.verify
python -m provenance.render_tables
```

这些命令使用整理后的指标和逐样本预测，不需要重新加载大语言模型。`provenance.export_results` 用于维护者从完整本地历史 runs 重新整理发布结果，它需要本机原始产物。

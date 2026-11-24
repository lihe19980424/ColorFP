# Model Provenance — ColorFP Reproduction

本机项目目录为 `/home/lihe/Model_Provenance`。

ColorFP 的多模型溯源复现项目，包含 ColorFP(fixed)、ColorFP(prefix)、恒重编码消融，以及 Sniffer、T5-Sentinel、SeqXGPT、DNA-GPT、POGER 的本地复现代码与结果。代码从 MarkLLM 中提取，保留所需的接口依赖，可以在此目录独立运行。

实验使用 POGER 官方划分。ColorFP 采用人类文本前 50 词作为共同输入，只检测新生成正文，结果标为**续写协议复现**。baseline 使用 POGER 原始无水印回答。两种文本协议的差异在结果与论文表格中保留。

## 目录

```text
Model_Provenance/
├── watermark/                  ColorFP 核心与接口工厂
│   ├── colorfp/                fixed、跨 tokenizer 归因
│   └── colorfp_prefix/         prefix、flexible
├── config/                     三种核心方法配置
├── colorfp_experiments/        fixed 三／五分类与 OOD
├── colorfp_prefix_experiments/ prefix 主实验、OOD、全量配对攻击
├── colorfp_ablation/           k=8、h=1…7，PPL 与归因 F1
├── baseline_experiments/       五种多模型溯源 baseline
├── comparison_experiments/     三／五分类重训、攻击 pilot、结果汇总
├── qualitative_experiments/    Table 4 真实实例生成和导出
├── provenance/                 路径、数据下载、结果整理与表格生成
├── results/                    可上传的指标、逐样本预测与来源索引
├── paper/                      论文 LaTeX、自有图表、结果表和定性实例
├── resources/                  官方数据文件来源与校验值
├── tests/                      核心与迁移测试
├── migration/                  迁移校验、文件清单
└── docs/                       复现命令、路径与迁移说明
```

完整历史 `runs/` 随目录迁移并保留在本机。GitHub 文件选择由 `.gitignore` 控制，发布结果从 `results/` 读取。

## 环境与外部资源

已验证环境为 Python 3.12、PyTorch 2.5.1+cu124、Transformers 4.51.3，生成实验使用 A800。所有已执行实验均使用本地模型。

```bash
cd Model_Provenance
python -m pip install -r requirements.txt
cp paths.example.json paths.local.json
```

在 `paths.local.json` 填写数据和模型父目录，也可使用环境变量。

```bash
export MODEL_PROVENANCE_DATA_ROOT=/path/to/dataset
export MODEL_PROVENANCE_MODEL_ROOT=/path/to/models
```

配置中的 `${DATA_ROOT}`、`${MODEL_ROOT}` 和 `${REPO_ROOT}` 由 Python 解析。本机 `paths.local.json` 已指向 `/home/lihe/dataset` 与 `/home/lihe/models`，该文件已排除上传。外部数据与权重按原位置使用。

下载官方数据、OOD 划分和 POGER 特征的入口如下。下载会验证数据来源或分组身份。

```bash
python -m provenance.download_data
python -m colorfp_experiments.download_ood_data
python -m baseline_experiments.poger.download_features
```

模型名称、来源及版本见各 `protocol.json` 与已归档的模型身份。生成模型下载入口为 `python -m colorfp_experiments.download_models`，其 `--config` 参数也支持 baseline 配置。

## 已完成结果

| ColorFP 版本 | 类别 | ID Macro-F1 (%) | QA→Writing (%) | Writing→QA (%) |
|---|---:|---:|---:|---:|
| fixed | 3 | 88.67 | 85.57 | 89.52 |
| prefix，h=1 | 3 | 94.88 | 91.97 | 96.32 |
| prefix，matched h | 3 | 95.06 | 93.67 | 96.55 |
| fixed | 5 | 81.14 | 74.84 | 83.26 |
| prefix，h=1 | 5 | 89.49 | 82.98 | 92.98 |
| prefix，matched h | 5 | 89.87 | 85.10 | 92.49 |

完整 baseline 主实验与 OOD、攻击、PPL 消融和定性实例的入口见 [结果索引](results/README.md)。三／五分类监督 baseline 已分别重训。DNA-GPT 使用 K=3，本地三／五分类。原始八分类下 DNA-GPT 与 ColorFP 尚缺少所需来源或水印数据，对应单元格保留缺失状态。baseline 攻击为两组 pilot，ColorFP fixed/prefix 攻击使用完整测试集。

本次消融中 fixed 的最高 F1 出现在 h=3，prefix 的最高 F1 出现在 h=1。半数编码的普遍最优性没有从这些结果中得到验证。

## 验证与复现

```bash
python -B -m unittest tests.test_colorfp colorfp_ablation.test_variants tests.test_portability -v
python -m provenance.render_tables
```

第二条命令只需已整理的 `results/` 和 Python 依赖，重新生成主表、分类设置表、prefix/OOD 表与配对攻击表。原始完整实验目录中的内容不会被该命令写入。

运行新的生成、训练、OOD 与攻击实验，请使用 [复现命令](docs/REPRODUCING.md)。已有运行保存了原 manifest 与 run_id，迁移后的新计算应指定新的输出目录。

路径优先级、旧 manifest 的读取方式、GitHub 文件范围和迁移记录见 [路径与迁移说明](docs/PATHS_AND_MIGRATION.md)。第三方代码来源及许可证见 [来源说明](THIRD_PARTY_NOTICES.md)。

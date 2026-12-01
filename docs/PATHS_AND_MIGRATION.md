# 路径与迁移记录

项目最初位于 `/home/lihe/MarkLLM/Model_Provenance`，独立迁移后曾使用 `/home/lihe/Model_Provenance`，现位于 `/home/lihe/ColorFP`。根目录通过源码位置自动识别。历史路径由解析器兼容，历史 manifest 按原字节保存。

项目根目录由 `provenance/paths.py` 根据自身位置确定，移动仓库后无需修改源码。命令默认在项目根目录执行。

| 配置形式 | 含义 | 选择顺序 |
|---|---|---|
| `${DATA_ROOT}` | 外部数据集父目录，内部有 `POGER/` | `MODEL_PROVENANCE_DATA_ROOT` 环境变量 → paths.local.json 的 data → 仓库 data/ |
| `${MODEL_ROOT}` | 外部模型父目录 | `MODEL_PROVENANCE_MODEL_ROOT` → paths.local.json 的 models → 仓库 models/ |
| `${REPO_ROOT}` 或内部相对路径 | 代码、配置和实验目录 | 当前项目根目录 |

`paths.example.json` 是模板，复制为 `paths.local.json` 后填写实际目录。后者已加入 `.gitignore`。本机采用 `/home/lihe/dataset` 和 `/home/lihe/models`，外部资源无需搬动。模型路径继续指向本地权重，模型来源的 Hugging Face repo 与 revision 字段保留。路径解析没有联网操作。

以下目录已整体移动到本项目。baseline_experiments、colorfp_ablation、colorfp_experiments、colorfp_prefix_experiments、comparison_experiments、qualitative_experiments。原 `watermark/paper` 移到 `paper/`。规范 ColorFP 核心在 `watermark/colorfp`、prefix 和 flexible 在 `watermark/colorfp_prefix`。三份配置移到本项目 `config/`。原错误 ColorMark 实现留在父 MarkLLM 中。

为独立运行，复制了所需 MarkLLM 接口依赖。原 MarkLLM 的两个工厂仅移除了 ColorFP 的三个注册项，其余算法注册保留。两个 DNA-GPT 缓存链接改为相对链接。本项目工厂保留原有 AutoWatermark/AutoConfig 调用方式。通用 Python 包名沿用已有写法，因此请在本目录运行，避免在同一 Python 进程同时导入父 MarkLLM 的同名包。

`migration/before.json` 记录迁移前源码和全部历史 run、paper 文件的 SHA-256。`migration/original_source/` 保存原始源码快照，仅本地保留。`migration/code_map.json` 逐文件记录迁移前后源码哈希。旧 manifest、run_id、模型身份和原始实验文件保留原字节，其内部历史绝对路径作为生成时元数据保留。读取配置时仅在内存中解析历史路径。

历史结果读取同时校验原 manifest 的哈希，以及代码变更是否逐文件对应登记的迁移版本。新的未登记源码变更仍会触发身份错误。新生成、训练和评分应选择新的 run 目录。原目录的身份校验避免将迁移前后产物混在一起。报告导出从已有指标文件读取，保留其原始数值。迁移没有重跑大模型实验。

GitHub 默认文件选择包含代码、便携配置、论文源文件、自有图表、`results/` 中整理后的指标和逐样本预测，以及文件来源索引。完整历史 runs、checkpoint、特征缓存、原始语料、日志和本机路径配置保留在本地。默认排除原论文 zip 和第三方 POGER PDF。实际候选文件与大小见 `migration/release_inventory.json`。

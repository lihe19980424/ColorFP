# 迁移验证

验证日期为 2026-11-24，环境为现有 markllm Python 3.12、PyTorch 2.5.1+cu124、Transformers 4.51.3。

- 本机运行 67 项核心、实验协议、baseline 和路径测试，66 项通过，1 项 CUDA 条件测试跳过。
- 按 `.gitignore` 选择候选文件后，复制到独立临时目录，并将数据、模型环境变量指向不存在的目录。相同 67 项测试中 62 项通过，5 项因缺少外部数据、归档生成或 CUDA 条件跳过。结果 SHA 校验、F1 重算与 LaTeX 表格生成全部成功。
- 对迁移前记录的 24,845 个历史 run 和 paper 文件完成字节数与 SHA-256 校验，全部一致。详细记录在 artifact_validation.json。
- 从导出的逐样本预测重算 fixed、one-bit prefix、matched prefix 的三／五分类 Macro-F1、accuracy 与样本量，均与原指标一致。
- fixed、Sniffer、消融和两种 prefix 的归档读取通过代码迁移身份校验。三种完整攻击来源均恢复出 1,056 条测试记录。
- 在独立临时输出目录准备 fixed、one-bit prefix、matched prefix 的小规模新实验，配置与分组读取成功。保存的 prefix 协议使用路径占位符。
- 使用本地真实 GPT2 tokenizer 验证三／五分类的 fixed partition_id，与原归档完全一致。
- 在临时输出目录重新执行 fixed OOD 评估，QA→Writing 与 Writing→QA 的三／五分类目标指标和原结果完全一致。
- 父 MarkLLM 的两个工厂与原快照逐行比较，差异仅为迁移的 ColorFP 三项注册。所需接口依赖副本保留原来源与许可说明。

本次验证覆盖代码迁移、独立运行、路径解析、数据分组、分区身份与结果一致性。大模型实验数值沿用此前完成并校验的实验产物。LaTeX 表格已验证生成与结构，PDF 编译因本机缺少编译器而仍待验证。

release_inventory.json 是本机生成的候选文件清单，已排除其自身上传，避免自引用。完整 runs、模型 checkpoint、特征缓存、日志与原始语料均由 .gitignore 排除。results/SOURCES.json 记录发布结果的来源及 SHA-256。

## 项目移至 /home/lihe/Model_Provenance 后的复核

项目根目录现由新位置自动识别，旧的嵌套项目路径由历史路径解析器兼容。README 与路径说明已同步，路径回归测试增加了旧项目位置与根目录占位符的断言。历史 manifest 仍保存生成时的原始记录。

再次运行 67 项测试，66 项通过，1 项因默认 GPU 架构与现有 PyTorch 内核不兼容跳过。另使用空闲 A800 和本地 GPT2-XL，分别对 fixed、prefix、flexible 实际生成 40 个新 token，再经接口检测，三种流程均成功。40-token 检查用于验证运行链路，其归因状态不作为新的准确率实验。

24,845 个历史文件及 326 份导出结果完成一致性校验。新实验准备、真实 tokenizer 分区、归档读取、两处相对缓存链接及表格生成均通过。详细记录见 relocation_validation.json、relocation_artifact_validation.json 和 relocation_gpu_smoke.json。验证使用 markllm Conda 环境。

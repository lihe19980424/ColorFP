# 毕业论文第五章的新模型实验

主表采用三个生成随机种子，每个条件、每个种子共用240个验证输入和120个测试输入。五分类单次评估包含1,200条验证文本和600条测试文本。无水印、fixed、prefix三个条件合计，再乘三个种子，得到10,800条验证输出和5,400条测试输出。POGER公开八类划分有265个验证输入和132个测试输入，取其中五个模型时为1,325条验证文本和660条测试文本。

后续攻击与编码消融统一选用第一个生成种子2026。攻击覆盖全部120个测试输入、三种编辑和五个比例；消融对所有h使用同一批20个验证输入和40个测试输入，h=4与无水印对照复用主实验输出。单种子消融报告点估计及按问题分组的Macro-F1 bootstrap区间。主实验已完成后可用流水线参数`--resume-after-main`直接继续后续阶段。

攻击评分记录每条文本各候选检测器的实际耗时（秒）。主实验的阶段计时包含磁盘读写、缓存和多进程调度。干净文本另在已有测试集上按来源与模型分层抽样，单线程预热后每篇测一次完整检测并核对已保存的主表预测；三分类和五分类每个变体分别取12和20篇。

本目录用于2026年新模型上的毕业论文实验。输入采用用户已选择的真实问题／明确任务，ELI5与Quora组成问答域，IELTS文字作文题与XSum完整新闻输入组成写作域。每来源300个问题／原文组，按210/60/30分为训练、验证和测试，共840/240/120组。XSum使用其原生划分，其他来源按规范化问题分组后使用固定哈希划分。人类参考文本来自原始数据的人类字段，不使用HC3的ChatGPT回答或IELTS的chosen/rejected反馈。

五个模型为Qwen3.5-9B、MiniCPM4.1-8B、Ministral-3-8B-Instruct-2512-BF16、GLM-4-9B-0414、Phi-4-mini-instruct。三分类使用前三个模型。全部使用固定八位码本，主实验h=4；三／五分类共享原有指纹。生成种子为2026、2027、2028，分区种子固定为15485863，delta=2，温度1，top_k=0，top_p=1，最多256个新token。输入不含人类答案前缀，官方聊天模板关闭可关闭的思考模式，只检测生成正文。

完整问题或完整的150-650词新闻原文参与生成，输入预算2048token，超预算时显式报错，避免不同模型偷偷使用不同截断内容。原新闻到简报的任务指令由本实验明确构造，不称为POGER作者的原始指令。新语料与POGER发布子集不同，源版本、完整文件校验、原生ID、过滤和分组规则保存在data/manifest.json和results/DATASET_AUDIT.json。XSum参考摘要较短，负样本统计报告证据不足和长度差异。IELTS作文的人类来源遵循数据源标注，部分文本已与原公开人类语料核对，不宣称重新独立鉴别人类作者身份。

新环境位于`/home/lihe/anaconda3/envs/provenance_thesis`，模型通过项目的MODEL_PROVENANCE_MODEL_ROOT或paths.local.json定位。模型下载严格固定到官方commit，选择索引中唯一的一套BF16分片并核对SHA-256，总量约80.1 GB（含tokenizer和配置）。下载过程支持完整文件及分片内部的字节续传。旧PRICAI复现核心、环境和已完成结果使用原有目录与身份记录。

执行流程包含fixed/prefix配对主实验，源域校准的两个OOD方向，Sniffer/T5-Sentinel/SeqXGPT重新训练，DNA-GPT K=3，重新提取的POGER-local白盒概率特征适配，插入/删除/替换，实际检测耗时、拒识与k=8、h=1…7消融。POGER-local使用新文本的真实五候选概率特征，明确标注为白盒适配，不称为原POGER黑盒API估计协议。它与旧七通道作者特征实验分别记录。阈值在验证集上确定，攻击后不调阈值。拒判、歧义、空文本和编辑失败均有明确记录并进入相应分母。

全量文本生成在五模型小样本兼容性检查通过后启动。状态在status/，日志在logs/，原始生成和检测缓存在runs/，整理指标在results/，毕业论文专用LaTeX输出在tables/。本轮不调用付费模型API。

```bash
python -m thesis_ch5_2026.src.download
python -m thesis_ch5_2026.src.data
python -m thesis_ch5_2026.src.progress
python -m thesis_ch5_2026.src.pipeline --python /path/to/provenance_thesis/bin/python --gpu 1
```

source_ppl在对应源模型的无指纹原始logits上计算，条件为实际输入token，包含生成的EOS，按模型内token加权聚合。指纹归因始终评估全部候选tokenizer，所有颜色无条件计数，按实际颜色集合大小计算gamma。对每个h独立使用验证集选阈值，保留非单调与不支持半数最优的实际结果。

主流水线首先等待下载和独立环境就绪，再核对1,200组任务的完整分词、源文件校验和与跨运行时颜色映射；随后依次运行五模型小样本检查、主实验生成与表格、编辑攻击与表格、检测耗时、配对子集消融、监督基线特征与训练、POGER-local和DNA-GPT。中间指标完成后立即写入，不需要等待整个长流程。后台状态位于`status/pipeline.json`，每个阶段有单独日志，失败会明确停止并保留已有缓存。`--main-only`执行主实验、攻击和检测耗时，不执行消融和基线。任何表格均从实际指标生成，未完成阶段不会填入虚构分数。

`--gpu`表示优先使用的nvidia-smi编号；每个GPU阶段启动前选择至少空闲45,000 MiB的A800，如果该卡繁忙则选另一张A800，两张均繁忙时等待。编号会解析为GPU UUID，避免混合架构服务器上CUDA编号与nvidia-smi编号不一致。程序不会终止其他任务。

运行时采用PyTorch 2.6.0+cu124与Transformers 5.24.0。MiniCPM官方代码依赖4.x内部接口，单独安装于`.runtime/minicpm`：`transformers==4.56.1`、`tokenizers==0.22.1`、`huggingface-hub==0.36.0`（使用`pip install --target ... --no-deps`）。主环境的其他依赖包含`mistral-common`、`sentencepiece`、`pyarrow`、`scikit-learn`、`nltk`。流水线仅为MiniCPM进程设置该目录的PYTHONPATH，并自动发现继承环境中的NVIDIA动态库目录。MiniCPM模型目录名中的点会触发Transformers 4.x的相对导入问题，因此在`.runtime/model_paths`建立名称规范的符号链接，不修改下载的模型文件。两套环境须对全部输入和人类参考文本产生完全相同的token序列及颜色映射，否则停止。

单独执行某个模块时，可使用包装入口，例如：

```bash
python -m thesis_ch5_2026.src.launch --python /path/to/provenance_thesis/bin/python preflight
python -m thesis_ch5_2026.src.launch --python /path/to/provenance_thesis/bin/python --model-runtime minicpm4.1-8b generation --model minicpm4.1-8b --smoke --run-dir thesis_ch5_2026/runs/smoke_authentic_prompts
```

OOD相对变化使用相同目标域测试文本，域内参考阈值仅用目标域验证集校准；迁移阈值仅用源域验证集校准。监督基线另训练QA→QA和Writing→Writing作为目标域内参考，避免用混合域训练结果替代。半数编码消融中，h=4也重新在同一小验证/测试子集上统计；PPL按模型分别保存，跨模型汇总使用相对无指纹文本的PPL比值，不混合不同tokenizer的绝对PPL。

攻击比例以原始文本的空白分词词数为分母，分别测10%到50%的插入、删除和上下文MLM替换，不称为跨模型统一token比例。插入供体只取独立训练组中的同域人类参考文本。失败的编辑仍进入错误分母。所有结果完整保存；论文正文是否选用某类攻击，在结果齐全后决定。

数据、权重、原始生成与临时运行环境不纳入Git；来源版本、源文件散列、样本ID、生成种子、代码散列和汇总指标单独记录。外部资源继续通过`MODEL_PROVENANCE_DATA_ROOT`、`MODEL_PROVENANCE_MODEL_ROOT`或不入库的`paths.local.json`定位。此目录不会改写PRICAI复现结果。

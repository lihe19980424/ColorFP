> 迁移后的路径配置和新一轮实验命令见根目录 README.md 与 docs/REPRODUCING.md。下文的 seed2026 目录用于定位已归档实验。

# ColorFP(prefix) 完整主实验、OOD 与 fixed 配对攻击

本目录独立保存新实验，原 fixed、baseline、8位消融及小规模攻击结果保持原样。
所有模型／攻击器本地运行，不调用付费 API。

## 三个比较对象

1. `fixed`：已有 ColorFP(fixed) 正式三／五分类结果，k=3/5、h=ceil(k/2)=2/3。
2. `prefix_onebit`：论文初步 prefix 方法，k=3/5、h=1，三个／五个来源依次使用 one-hot 指纹。作为主表 prefix 行。
3. `prefix_half`：独立控制组，使用 fixed 的完全相同码本和 h=2/3，仅将分区改为前缀分区。作为 matched prefix 行。

原论文 prefix h=1 对 fixed 半数编码的比较同时改变了分区和编码密度；不能把差异全部归因于固定分区。
因此增加 matched 控制组，但不把它冒充原论文一位 prefix。
两套 prefix 配置均在 configs/ 中，实验前固定，不按测试结果选择码本。

## 完整数据与主实验

- 沿用官方原始929/265/132组 train/val/test，保存整组哈希和提示词哈希。
- 不训练水印分类器，train 保留用于分组及 OOD 审计；生成全部 val/test。
- 三分类：GPT2-XL、Llama-2-13B-chat、Vicuna-13B-v1.5。
- 五分类：上述三类加 GPT-J-6B、Alpaca-7B。
- 每个 prefix 版本生成：795+396（三类val/test）+1325+660（五类val/test）=3176条，两个版本共6352条。
- 与 fixed 相同的人类文本前50词作为输入，不用聊天模板；温度1、top_k0、top_p1、delta2、最多256新 token、FP16、batch8、seed2026。
- 生成种子规则与 fixed 相同：seed、分类设置、来源模型、split、提示词批次哈希决定；不因变体变化而重新挑种子。
- Prefix 采用上一 token 哈希分区；独立检测跳过正文首个未知提示上下文 token，不跳过重复前缀，其余 token 无条件统计全部颜色。
- 全部候选 tokenizer 均参与检测，不能按真实模型选择 tokenizer；唯一精确指纹匹配才归因，歧义／拒判／证据不足计为失败。
- 继承 fixed 的拒答／超350词组过滤规则。预定过滤仅用于原始生成，保存被排除整组，**不根据攻击后表现筛选文本**。
- 阈值只在完整干净 val 上搜索0..8、步长0.25，锁定后评估 test。
- 固定生产代码未修改：adapter.py 在独立进程内复用原数据／生成／校准接口，并把 prefix 实现及适配器哈希写入新 run。

## 完整 OOD

使用官方 QA2W/W2QA 文件，经完整八行原文哈希匹配到父实验分组。
QA=Quora-SAID+ELI5，Writing=IELTS+BBC-News。
QA→Writing 在QA验证集选阈值后评估Writing测试集；Writing→QA反向操作，绝不在目标域 test 调参。
未过滤时，三类目标测试153／243条，五类255／405条；实际接受量和过滤原因写入报告。
完整参数和每个方向的校准曲线／预测在各 variant run 的 ood/ 中。

## 完整配对攻击

fixed 原测试全部1056条（396+660），不是之前每类2条的 pilot。
每种 prefix 完成生成后，按预定原始生成过滤得到其完整测试集。
每一对比较独立取共同 group_id，并核验来源模型和 prompt_sha256 一致。
不同生成方案无需逐字相同，但比较必须来自同一提示词和来源模型。
剔除的非共同组会报告；不按攻击是否成功改变配对样本。

- Substitution：复用已测试的本地 RoBERTa MLM 攻击；修改 floor(0.30*T) 个原始 RoBERTa BPE 位置，保留逐位置 before/after ID 及实际比例。目标检测器不参与选词。
- Paraphrase：本地 DIPPER-XXL、T5-v1_1-XXL tokenizer，lexical diversity60、order diversity0、top_p0.75、温度1，每窗口至多120词／256新 token，保留前128 token上下文，全文覆盖。
- 全量改写采用 batch4 和 bfloat16，以提高效率并避免大型T5的FP16溢出。参数对所有变体相同；随机种子和批次组成记录到每条输出。与旧 FP16、单条 pilot 的结果不是逐字相同的重采样。
- 图文窗口超过预算或编辑失败时记录失败；不把原文冒充攻击文本，也不丢弃这条样本。主指标按证据不足处理并保留分母，另报失败数量。
- 攻击后的 tokenization、分区、全部颜色计数及 Z 分数重新计算；不复用干净统计。
- 主实验干净验证集阈值在攻击评估前固定，攻击集不重新调参。
- 报告干净／替换／改写的 Macro-F1、accuracy、coverage、拒判、失败次数、逐条预测；相对下降以**同一配对干净子集**为基准。
- 配对提示词组 bootstrap 给出 prefix-minus-fixed 的 F1差值95%区间。

这是明确协议的复现：作者原始问题、种子、攻击器参数未完全公开，所以仍标注“续写协议复现”，不声称逐数值复现原论文。
模型来源和 tokenizer 修正沿用此前记录。

## 运行、状态和表格

运行环境为 `python`。
GPU1 顺序生成两个 prefix 版本，独立CPU进程完成主实验／OOD；随后在GPU1处理 matched 攻击。
GPU0处理 fixed 和原始一位 prefix 的全量攻击，单进程显存上限32GiB，启动前检查空间。
仅使用两张 A800，不占用GPU2／3。

入口：

```bash
python -m unittest colorfp_prefix_experiments.test_protocol -v
python -m colorfp_prefix_experiments.adapter generate --run-dir colorfp_prefix_experiments/runs/prefix_onebit_seed2026 --model gpt2-xl
python -m colorfp_prefix_experiments.orchestrate generate
python -m colorfp_prefix_experiments.orchestrate attack0
python -m colorfp_prefix_experiments.orchestrate finalize
```

状态在 status/*.json；日志在 logs/；批次／每条攻击原子写入，重复相同命令恢复。
生成数据身份由 adapter.py、prefix核心、原固定核心和数据哈希约束；攻击身份独立保存，不因排版代码变化重跑生成。
原报告脚本和近期表格已在 backups/ 保留快照。

自动更新：

- `paper/tables/reproduced_results.tex`：补 prefix 三／五类各模型 F1、主表 Macro-F1、OOD。
- `paper/tables/additional_class_settings.tex`：补 prefix 原始／matched 的 Macro-F1、accuracy 和 OOD。
- `paper/tables/prefix_full_results.tex`：固定／prefix／matched 三个对象的专用主表。
- `paper/tables/prefix_fixed_paired_attacks.tex`：全量配对攻击，含F1、准确率和相对下降。
- `paper/tables/attack_pilot.tex`：保留原小样本 baseline 表，再引用上述全量表，避免把完整结果伪装成 pilot 或将样本量混为一谈。

当前未完成的数值显式为 pending／--；不使用消融分数、旧 pilot 分数或论文原值填充。
完整汇总在 results/RESULTS.md，攻击原文、输出和审计在 runs/paired_attacks_seed2026/。

全量表首先报告“完整攻击尝试＋归因”的端到端统计；编辑失败并不等同于检测器误判。
因此最终 JSON／Markdown 另外报告两臂均成功编辑的共同完整组上的干净／攻击指标，并列出样本量。
这一区分保留全部尝试记录，也让读者能单独查看真正的攻击文本归因表现。

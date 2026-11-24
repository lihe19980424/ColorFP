> 迁移后的路径配置和新一轮实验命令见根目录 README.md 与 docs/REPRODUCING.md。下文的 seed2026 目录用于定位已归档实验。

# 补充分类设置与配对攻击试验

本目录保留之前的正式实验，新增分类训练、攻击文本、攻击后的特征及汇总表。
本任务使用本地 A800 和已有模型，不调用付费 API。

## 分类设置

- 三分类：GPT2-XL、Llama-2-13B-chat、Vicuna-13B-v1.5。
- 五分类：上述三类加 GPT-J-6B、Alpaca-7B。
- 原八分类：human、上述五模型、GPT-3.5、GPT-4。
- Sniffer、T5-Sentinel、SeqXGPT、POGER 各为三／五分类重新初始化并训练输出头，原八分类结果保留。
  不使用八分类预测子列求平均代替重训。
- Sniffer 复用原两个代理的原始词级概率，逐样本验证原文／概率来源后写出子集缓存；各场景重新拟合归一化和 MLP。
- SeqXGPT 使用对应子集原始概率重新训练 BMES 输出头，全部 train/val/test 仍按原分组。
- T5-Sentinel 沿用原训练器，只增加明确的类别筛选，保留原行索引和组 ID。适配代码保存至各 run 的 adapted_runner.py，适配器身份写入 config。
- POGER 保留作者公开的七个参考特征通道，重新训练三／五类头。不能确认公开通道的历史身份，因此不擅自截成三／五个通道。冻结 RoBERTa 语义缓存复用；仍固定20轮，不看 test 选 checkpoint。
- DNA-GPT 三分类使用已有 K=3 生成和分数，限定三个候选重新取 argmax；五分类保留。它是训练自由的方法，不重新训练。
- ColorFP 三／五分类沿用已完成的续写协议。

## 原八分类为什么有不能填写的格子

DNA-GPT 原归因算法要求向候选来源重采样，没有 human 生成器，原论文／POGER 也特意排除了 human。
本地没有原 GPT-3.5／GPT-4 生成器，因此不能将五模型归因直接称为原八类归因。
阈值增加 human 或通过代理分数训练八类分类器是需要另外验证的扩展，不是已经完成的原方法结果。

ColorFP 需要在生成时控制 logits 嵌入指纹；现有 GPT-3.5／GPT-4 回答没有水印，不能靠检测代码补出水印。
把拒判全部当 human 会将无水印 AI 文本误归到 human，不是合法的八分类补充。
改用七个本地模型加 human 是可做的另一套八分类，但改变了类别，须明确标注并重新生成数据。
当前汇总显式标记 unsupported_original_setting，不造数，不将论文数值填成本次实测。

## 攻击协议

`attacks.py` 使用固定的首个 QA 测试组和首个 Writing 测试组。
原始无水印八类共16条；对应 ColorFP 三／五类续写各6／10条，共32条输入。
所有选择在看检测器输出之前确定。标签表示攻击前文本的原来源，不表示 DIPPER 改写器的身份。

- Substitution：以中立的 RoBERTa BPE 分词定义 T，修改 floor(0.30*T) 个原始位置。
  从可用字母 token 位置确定性抽样，用本地 RoBERTa MLM 在原始上下文中给出最高分非原词替换。
  维持字词边界类型；每个位置独立 mask 推断，未查询目标检测器。
  记录每个位置的原／新 ID、实际修改比例及解码后重新分词长度。
  “30%”指原始 token 位置，不是空格词数；解码后 BPE 可能重新合并，不能据此称编辑距离恰好30%。
- Paraphrase：本地 DIPPER-XXL，配套 T5-v1_1-XXL tokenizer；lexical diversity60、order diversity0，top_p0.75。
  全文按不超过120词的窗口处理，保留最多128 token 的前文；每窗口最多256新 token。
  记录原文／改写窗口、长度比例和是否达到长度上限，不静默只处理全文开头。
  这是公开 MarkLLM DIPPER 接口的窗口化本地实现；ColorFP 论文没有提供足够细节确认攻击器和强度，故为明确协议的攻击试验，而非逐参数精确重跑。

`evaluate_attacks.py` 在每个攻击版本上重新计算代理概率、token 对齐及水印统计。
Sniffer、T5、SeqXGPT 固定干净训练的分类器，不在攻击样本上调参；DNA-GPT 对攻击文本重新 K=3 采样。
报告同批原文／替换／改写的来源准确率和 Macro-F1，同时保存逐条预测。
不足证据或歧义视为归因失败，保留分母。
本试验每类仅2条，是管线／趋势检查，不是完整测试集或统计显著结论。
ColorFP 使用带水印文本，baseline 使用原始无水印文本，不能把两个语料的结果当作严格同输入排名。

## POGER 攻击的必要限制

作者的公开概率只对应干净文本。攻击后必须重新选择代表词并对七个来源重采样；
不能将干净 est_prob_list、原代表词位置继续配在改写文本上，得到的数值不代表完整 POGER。
原 GPT-3.5／GPT-4 采样访问和公开特征历史通道身份均不可验证，因此本轮不报告这种伪攻击结果。
需要另行提供可用的原来源接口，或明确选择“固定本地提供者重新训练的 POGER 扩展”；后者不等同原公开特征实验。

## 运行与产物

```bash
python -m comparison_experiments.subsets --method sniffer --classes 3
python -m comparison_experiments.attacks --kind substitution
python -m comparison_experiments.attacks --kind paraphrase
python -m comparison_experiments.evaluate_attacks
python -m comparison_experiments.report
```

实际环境为 `python`，CUDA_VISIBLE_DEVICES 选择 A800。
`train_queue --lane train` 顺序训练 T5／SeqXGPT，`--lane fast` 跑 DNA 子集、POGER、Sniffer。
`attack_queue` 生成攻击并评估；`monitor` 自动更新表格，并在所有新模型完成后补评攻击。
日志和 PID 在 logs/ 和 *.pid；状态在 *_STATUS.json 与 STATUS.json。
汇总在 results/RESULTS.md、results/summary.json；论文表在 paper/tables/additional_class_settings.tex、attack_pilot.tex。
所有旧方法目录及原结果保留；新结果尚未完成的格子与原设定不支持的格子在 JSON 中明确区分。

> 迁移后的路径配置和新一轮实验命令见根目录 README.md 与 docs/REPRODUCING.md。下文的 seed2026 目录用于定位已归档实验。

# POGER：基于作者公开特征的八分类复现

独立实现于本目录，不修改原水印、其他 baseline 或 DNA-GPT 的运行配置。
范围为 POGER Table 2 的八分类 Black-Box 主实验及 Table 4 的两个 OOD 方向，
不是 POGER-Mixture，也不是二分类实验。类别为 human + 七种生成模型。

## 官方来源和数据核验

- [ICTMCG/POGER](https://github.com/ICTMCG/POGER)，固定提交 `1ce3eebf5ef254c38680fd06cb9e38a3fc6503a6`。
  `upstream/` 保存官方 Python 文件、README、Apache-2.0 LICENSE 和逐文件 SHA256。
- [作者官方特征目录](https://drive.google.com/drive/folders/1Cjejo-FgS2OOVzfho4Z26FsQUJK0leVE)。
  下载到 `${DATA_ROOT}/POGER/features/`，保留 SOURCE_MANIFEST.json。
- `train_poger_feature.jsonl` 7,432 行，`test_poger_feature.jsonl` 1,056 行。
  已与原始数据逐行核验 text、label、label_int；全部一致。
  每行七个通道、十个代表词位置。保留列顺序，不凭生成标签选择或重新排列概率通道。
- OOD train/test 按完整原始八行组的哈希定位，包含 proxy_prob 的完整记录逐组一致，
  不通过模糊文本匹配分组，不改动官方划分。

| 场景 | Train | Test | 论文 Macro-F1 (%) |
|---|---:|---:|---:|
| In-Dist. | 7,432 | 1,056 | 91.67 |
| QA→Writing | 4,592 | 408 | 89.00 |
| Writing→QA | 2,840 | 648 | 84.19 |

原始八分类文本没有水印。不能把结果直接当作 ColorFP 带水印续写三／五分类的公平对比。
原数据中少量跨 split 精确文本重复保留不变。

## 方法和实现

POGER 用代理概率选择低概率但估计误差可控的代表词，对七个候选生成模型重采样，
得到代表词概率矩阵，再用上下文补偿网络完成分类。
本轮复用作者已经公开的七模型概率特征，不重新调用 GPT-3.5／GPT-4，
不使用 Sniffer 或 SeqXGPT 的两代理概率替代七模型采样特征。

`selection.py` 独立提供论文的 error-aware bottom-k 选择和频率负对数概率估计：
保留 p≥1/(1+NΔ²) 的候选，再选其中最低概率的 k 项，恢复文本顺序。
支持 `public_code` 选择阈值作为显式对照；主实验输入为公开特征，**不重新选择代表词**。

网络沿用官方 `POGER/model/poger.py`：

- 每通道共享五层 CNN：64(kernel5)、128(kernel3)×3、64(kernel3)，无 bias，ReLU。
- 七通道拼接到448维，保留官方非标准位置编码；LayerNorm、两层 Transformer，4 heads、FFN256。
- 冻结 RoBERTa-base 提取代表位置的768维上下文；MLP 768→384→448。
- 两个单头 cross-attention；拼接后 MLP 896→128→32→8，在十个代表位置上求均值。
- 保留**官方顺序更新**：第一次 attention 更新的概率特征参与第二次 attention；
  论文图式可被理解为同时双向计算，但本轮不改成另一个网络。
- 官方源码仅适配 import 及硬编码 `.cuda()` 的设备移动；CPU 测试与未修改官方网络输出逐值完全一致。

固定 seed=2026，20 epochs，batch64，Adam lr=1e-4，weight_decay=0，MLP dropout0.2。
每场景独立初始化。保存每轮模型、优化器和 RNG，支持从最后完整 epoch 恢复。

## 验证集和 checkpoint

作者仅公开 train/test 特征，没有 val 特征。
官方训练代码固定训练20轮、每轮覆盖保存模型，最终返回最后一轮。
本轮同样**事先固定第20轮**，不从测试表现挑选 checkpoint；为防止测试集参与决策，
只在每个场景训练结束后评估 test。
不把 train/test 特征混合，也不把测试集切成验证集；原有 val 文件不参与本轮训练。
这与之前使用 val 选择 checkpoint 的其他 baseline 存在协议差异。

## 差异及可核实范围

1. 本轮是“作者公开特征 + 分类器训练”复现，不声称重新完成整个采样过程。
   论文写 N=100、k=10、Δ=1.2、temperature=1.0、前20词上下文、最多2个新 token。
   公开提取脚本却使用 temperature=1.5、最后20个 cl100k token，
   阈值还包含1.96因子；其 as_completed 汇总方式也不能保证生成器通道顺序。
   因此保存公开特征原顺序，不能反推其历史提取参数或逐列模型身份。
2. `FEATURE_AUDIT.json` 记录各列数值落在简单 count/100 频率格点之外的数量。
   文件存在较多连续值，不能仅凭文件名认定它们恰好由论文 Eq.1 的原始 N=100 频率产生。
   这一发现不用于修改／重估数值；结果须带上“作者公开特征”的限定。
3. 官方 RoBERTa 参数没有加入 optimizer，但没有切换到 eval，训练及评估时其 dropout 仍启用。
   本轮显式冻结并使用 eval，一次缓存全部代表位置语义向量，便于确定性评估和节省显存。
   这会与官方随机语义特征存在差异，不能保证逐数值复现论文 F1。
4. 使用本地 roberta-base，权重与 tokenizer 文件的 SHA256 写入 manifest。
   加载时出现未初始化 pooler 的提示；模型仅使用 last_hidden_state，不使用该 pooler。
5. seed=2026，官方默认2024。完整实验配置、数据／代码／权重身份写入 manifest；修改必须另开 run。

## 运行及资源

在 `${REPO_ROOT}` 下执行：

```bash
python -m baseline_experiments.poger.download_features
python -m unittest baseline_experiments.poger.test_poger -v
CUDA_VISIBLE_DEVICES=0 \
python -u -m baseline_experiments.poger.run \
  --run-dir baseline_experiments/poger/runs/poger8_official_features_seed2026
```

使用 A800 0号卡的可用显存，PyTorch 分配上限6GiB，启动前核验空闲显存。
DNA-GPT 继续独立运行于 A800 1号卡。
RoBERTa 使用 FP32、batch16提取并缓存选中位置；分类器 FP32 训练。
`smoke_protocol.json` / `--limit-groups 1` 是小规模管线检查，不能当正式结果。

产物：manifest.json、STATUS.json、逐块 semantic_cache、各场景 training_curve.json、
last.pt、final_model.pt、test_predictions.jsonl、metrics.json，以及 results/RESULTS.md / summary.json。
文件锁防止同目录并发写入，语义缓存和 checkpoint 验证实验身份。
重复命令即可恢复；已完成场景跳过训练，不将测试集用于调参。

三项测试覆盖：论文与公开代码选择阈值、8,488条特征对应和 OOD 组身份、
与未修改官方网络的逐值输出及有限梯度。三个场景的真实 RoBERTa/GPU 端到端检查已通过。

## 本次正式结果

北京时间2026-11-17 18:05完成，三个场景各训练20轮。
In-Dist.、QA→Writing、Writing→QA Macro-F1 分别为 **90.73%、82.44%、81.35%**。
逐条预测重算 F1、样本顺序、固定最终轮和代码哈希均已核验。
完整结果见 [RESULTS.md](runs/poger8_official_features_seed2026/results/RESULTS.md)，
核验记录见 [VALIDATION_REPORT.json](runs/poger8_official_features_seed2026/VALIDATION_REPORT.json)。

> 迁移后的路径配置和新一轮实验命令见根目录 README.md 与 docs/REPRODUCING.md。下文的 seed2026 目录用于定位已归档实验。

# ColorFP(prefix) 与 ColorFP(fixed)：8位编码有效位数实验

核心新增于 `watermark/colorfp_prefix/`，原 `watermark/colorfp/colorfp.py` 保持不变。
工厂接口新增 `ColorFPPrefix` 和用于控制实验的 `ColorFPFlexible`；配置位于 config 同名 JSON。
原 ColorFP 仍要求 h=ceil(k/2)，Flexible 显式允许指定 h，避免把消融条件混入生产默认值。

## Prefix 方法

按论文前缀公式 H_p(x_{t-1}) 采用最近1个 token：
`seed = int(SHA256(JSON([hash_key, previous_token_ids]))[:16],16) mod 2^63`。
局部 CPU PRNG 对 eligible token IDs 随机排列，按与 fixed 一致的 2k 个交替颜色／背景段切分。
每个颜色约占1/(2k)，背景合计约1/2；实际 gamma 以真实集合大小计算。
前缀决定分区、指纹决定加偏置颜色，分区不依赖模型的指纹身份。
生成与检测调用同一函数，计数全部颜色后恢复指纹。

独立检测只有续写正文，无法恢复第一个生成 token 之前的提示词：
因此 prefix 仅跳过正文前 context_width=1 个 token，之后使用正文的真实前一 token 计算分区。
不伪造隐藏的提示词，不按指纹挑选统计 token，也不跳过重复前缀。
fixed 仍统计全部有效 token。空／短文本输出稳定的证据不足结构。
Prefix 是将论文的一位初步方案推广到任意恒重指纹，用于控制比较，不能声称已有作者正式实现可逐行核对。

## 正式配置

`protocol.json`：

- 固定总位数 k=8，h=1,2,3,4,5,6,7；同时改变 prefix/fixed 的恒重码本有效位数。
- 五个现有本地模型：GPT2-XL、GPT-J-6B、Llama-2-13B-chat、Vicuna-13B-v1.5、Alpaca-7B。
  用户提到的 DeepSeek/GPT/GLM 是指纹示例，本轮延续论文及既有五模型，不另换模型或付费接口。
- 每个 h 固定相同的五个来源身份。码本由确定性 maximin 搜索选取，记录最小／总汉明距离及颜色负载。
  1/7、2/6、3/5 互为补码，保证这三个配对的模型间汉明距离相同。
  h=4 的码本在实验前固定，不按生成结果筛选。
- delta=2、temperature=1、top_k=0、top_p=1、max_new_tokens=256、batch8、seed2026。
  相同模型、提示词批次在各 h／方法共享采样种子，以控制随机性；不强制生成最短长度。
- 数据沿用 POGER 官方 val/test 组，四个来源分别选5／10组，共20验证组、40测试组。
  按 seed 和 group_id 的哈希排序选择；所有模型及条件使用同一组提示词。
- 每组人类文本前50词作为共同续写输入，只检测／评分新生成正文。
  全部模型／条件不剔除短文、拒答，不按测试表现筛选文本。
- 每个条件100条验证文本、200条测试文本；14种水印条件加1种未加水印控制，共4500条生成。
- 每个 h／方法仅在独立验证集上从0到8、步长0.25校准检测阈值；锁定后报告测试 Macro-F1。
  对全部候选 tokenizer 计算所有颜色分数，不用真实来源选择检测 tokenizer。
  唯一精确指纹匹配才归因，不匹配、歧义、证据不足计为失败，保留完整分母。

## 图(a)：PPL

对应来源模型作为未加水印的评分器，使用原始 logits（不加 bias，不使用经过温度或采样截断的概率）。
教师强制输入原始 prompt IDs 和实际生成 token IDs，仅累计生成部分，包括实际采样的首个 EOS，排除 prompt／padding。
显式处理左 padding 的 position_ids，避免生成与评分位置不一致。
每个模型分别聚合测试集 NLL，图上使用 exp(mean_model(mean_token_NLL))。
同时输出每模型 PPL 和相对未加水印控制 PPL 的比值，便于跨 tokenizer 情况下解释。
PPL 是对应模型的可预测性代理，不等同于人工语义／流畅性评分。

## 图(b)：F1及解释

横轴为 h，模型类别始终为同样五类。纵轴为来源归因 Macro-F1，不是仅判断是否带水印的二分类分数。
报告准确率、拒判、逐类 F1、阈值、token 数，以及95%提示词组 bootstrap 区间。
区间反映本次固定种子下的提示词采样不确定性，不代表多生成种子的方差。

“h=1检测不出，h=7质量最差，h=4最佳”是待验证假设，不是代码约束。
固定每颜色偏置时，每个有效颜色的概率提升还会随总有效颜色数量而变化；
更多有效位不必然让每一位的统计信号更强，PPL也不必单调变化。
码本的容量和汉明距离同样影响归因，故同时记录；不人工调整曲线以得到预期的半数最优。
图中只将 h=4 画为参考线，不自动标为最优点。

## 运行和产物

环境：`python`。选择 A800，不调用 API。

```bash
python -m unittest colorfp_ablation.test_variants -v
python -m colorfp_ablation.run prepare --run-dir colorfp_ablation/runs/k8_h1to7_seed2026
CUDA_VISIBLE_DEVICES=<A800 UUID> python -m colorfp_ablation.run generate \
  --run-dir colorfp_ablation/runs/k8_h1to7_seed2026 --model gpt2-xl
# 对其余模型同样运行，再：
python -m colorfp_ablation.run evaluate --run-dir colorfp_ablation/runs/k8_h1to7_seed2026
python -m colorfp_ablation.plot --run-dir colorfp_ablation/runs/k8_h1to7_seed2026 --publish-paper-assets
```

后台 orchestrate workers 分两卡依次加载模型；等待此前 comparison 队列释放对应 GPU。
每个批次原子落盘，重复命令恢复，代码／配置／数据身份变化会拒绝混用旧缓存。
`manifest.json` 包含码本、数据哈希、模型身份和完整参数；groups/ 保存提示词选择；
partitions/、generations/、scores/、results/ 保存分区身份、生成、所有候选分数、预测和验证曲线。
`summary.json`／`results.csv`／`RESULTS.md` 为数值结果，figures/ 输出合并和单独的 PDF／SVG／PNG。
正式实验完成后自动复制新图至 paper/figures/colorfp_ablation/，
并生成 tables/colorfp_effective_bits_fig4ab.tex；不覆盖论文原始图。

`smoke_protocol.json` 仅用2个模型、每来源1组val/test、h=1/4/7、生成48 token检查管线。
其图像只在 smoke run 内，不得当作正式五模型结果。完整实验的曲线完成前不填造数值。

六项测试覆盖：前缀生成和检测一致、不同指纹共享分区、前缀改变分区、实际 gamma、
空文本、恒重及互补码本、工厂入口、半数编码时与原 fixed 逐值相同，以及PPL排除提示词／padding。

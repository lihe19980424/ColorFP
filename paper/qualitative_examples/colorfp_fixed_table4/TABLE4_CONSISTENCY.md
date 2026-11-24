# 原 Table 4 与 ColorFP 设计的一致性核对

结论：**编码及激活颜色的对应关系基本一致，但现有着色段落不能严格当作 ColorFP(fixed) 的真实 token 分区展示。**
论文原文未修改；新表另存 `../../tables/colorfp_qualitative_examples.tex`。

## 1. 一致的部分

| 来源模型 | 原表／当前代码 UMF | 应加偏置的颜色 |
|---|---|---|
| GPT2-XL | 11100 | G、B、O |
| GPT-J-6B | 11010 | G、B、Y |
| LLaMA2-13B-Chat | 11001 | G、B、P |
| Vicuna-13B-v1.5 | 01101 | B、O、P |
| Alpaca-7B | 10101 | G、O、P |

以上5位指纹均有3个1，符合用户确认的 h=ceil(k/2)。
但 k=编码位数，M=来源模型数；此表恰好 k=M=5，不代表两者必须相等。
更一般地，应满足码本容量 C(k,h)≥M，而不是强制 k=M。

## 2. 明确的固定分区反例

原文 GPT2 行将 `in the park,` 画为蓝色，将 `in the wind.` 画为绿色。
用现有 GPT2-XL tokenizer 编码探针 `in the park, in the wind.`，两处带前导空格的 `the` 都是同一个 token：

- token ID：262；tokenizer piece：`Ġthe`；
- 原表标注：第一处 B、第二处 G；
- 本次固定分区实际颜色：两处均为 R。

**矛盾的关键是“同一个 token 被画成两个颜色”，不是原论文必须使用本次的 R。**
即使论文的固定种子与本次不同，同一固定映射中的 ID=262 也不能一处 B、一处 G。
完整可检查记录见 `ORIGINAL_TABLE4_AUDIT.json`。

如果原表只是排版示意，应在 caption 中明确“颜色为示意，并非真实 token-ID 映射”。
如果原表要展示真实 fixed 样例，应按实际分区重新着色，建议使用本次新表。
如果想展示 prefix 方法，则必须明确标成 ColorFP(prefix)：动态前缀分区中，同一个 token 在不同上下文中变色是允许的。

## 3. Color 列应是“加偏置颜色”，不是“输出允许出现的颜色”

固定分区决定每个 token 属于哪个颜色；指纹决定哪些颜色集合的 logits 加 delta。
bit=0 不会删除该颜色，未激活颜色也会被采样。
例如 GPT2 的 UMF=11100 时，Y、P 颜色的 token 仍可出现，只是不加偏置。
本次真实样例确实出现了这些未激活颜色。

因此建议列名改为 **Biased colors** 或 **Active colors**。
R 只表示背景集合，不能把所有“没有加偏置”的 Y/P 等 token 都画成 R。

## 4. 颜色属于 token，不必属于完整单词或短语

一个词可能分成多个 BPE/SentencePiece token，每个子词可能有不同颜色。
只有当一段中的全部 token 确实同色时，才能将这一整段合并成一个色块。
不能因为语义上是一个短语就统一着色。
不同 tokenizer 下，同一表面词也未必拥有相同 token ID／颜色；应区分 tokenizer 分组。

新表逐 token 标注：下标 G/B/O/Y/P/R 表示真实颜色，附加 + 表示该颜色在此模型的指纹中启用偏置。
`\sqcup` 是 token 内空格，`\hookleftarrow` 是换行；必要的字节型 token 显示 `[id:...]`，其原始 ID／piece 均保存在 JSON。
未按语言直觉手工给词组挑选颜色。

## 5. 原表的完整性与归因表述

- 原表 Alpaca 行被 `%` 注释，实际显示四个模型，但邻近正文说五个；新表包含五行。
- 共同开头 `Matt sat on the` 是生成条件，不是本次被加水印的正文；新表单独列在 caption，不给提示词加上正文指纹标记。
- 指纹恢复依赖完整文本的颜色计数和 Z 分数。36-token 摘录只用于解释机制，不能凭几个色块证明模型归因。
- + 仅说明对应颜色集合的 logit 在生成时提高，不说明此 token 必须被选中，也不说明单个 token 可唯一证明来源。
- 本次固定为每模型一次、max_new_tokens=128 的真实采样，不因质量或检测结果重抽。原生检测诊断采用默认阈值4，五条均未精确恢复目标指纹；这不改变“生成时确实施加了偏置”的事实，也不能把这些短样例作为归因成功案例。诊断值完整保留，不隐藏失败。
- 新表只是定性实例，不能单独证明论文邻近段落的 PPL 增幅、攻击 F1 或安全性结论；这些应由独立定量实验支持。

## 6. 推荐图例／caption 含义

> Reproduced qualitative examples with ColorFP(fixed), k=5 and h=3. All models share the prompt “Matt sat on the”. Token subscripts indicate actual fixed-partition membership; + marks bias-enabled colors. Inactive colors remain possible outputs. Excerpts illustrate token coloring, not successful full-text attribution.

本次没有重写 `samplepaper.tex`，可由作者审查后选择替换原表或将原表明确标注为示意图。

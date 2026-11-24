# ColorFP(fixed) Table 4：真实生成例子

共同输入：`Matt sat on the`。k=5，h=ceil(5/2)=3，delta=2，固定种子分区。
这些是新生成的实例，不能声称复现了论文中未经发布的原始句子。正文没有人为编辑，生成失败或归因失败也不替换样例。

## GPT2-XL
编码：`11100`；激活颜色：green, blue, orange。

Matt sat on the **[生成正文开始]**  patio at his Wanhui estate on Saturday sporting dark sunglasses and gardening gloves and thermal clothing so he looked "like an accountant off shore when he's not on vacation." He spoke in English in between inhaling deep stinks through an oxygen mask and holding up large clumps of white Nashville grass which had graced his lawn when Newton was a local favourite.

The famous "DFT bird footprints that Newton considers inlaid in the rocks in place of jellystone" in an area that was once rural has recently been planted in an effort to cater to public interests that include bird conservation and reversing Northumberland Estuary peat

完整生成 token 的原生检测状态（默认阈值4，仅诊断，未针对这个叙事提示词校准，不等于跨 tokenizer 的盲归因）：`unattributed`。

## GPT-J-6B
编码：`11010`；激活颜色：green, blue, yellow。

Matt sat on the **[生成正文开始]**  easy chair in front of a threatening black television and the cook was alerted.

“You forgot my Biskrist,” he said.

“I thought I had!” Matt said. Watch.” Toby gnashed his teeth awaiting Biskrist.











































































































































完整生成 token 的原生检测状态（默认阈值4，仅诊断，未针对这个叙事提示词校准，不等于跨 tokenizer 的盲归因）：`unattributed`。

## LLaMA2-13B-Chat
编码：`11001`；激活颜色：green, blue, purple。

Matt sat on the **[生成正文开始]** couch, staring at the phone in his hand. He had just sent a text to Emily, and he was waiting for her response. He had been trying to get in touch with her for hours, but she had yet to respond.

"What's going on?" Sarah asked, sitting down next to him.

"Emily's not responding," Matt said, sighing. "I've been trying to reach her for hours."

"Oh," Sarah said, frowning. "That's strange. She usually responds right away."

"I know

完整生成 token 的原生检测状态（默认阈值4，仅诊断，未针对这个叙事提示词校准，不等于跨 tokenizer 的盲归因）：`unattributed`。

## Vicuna-13B-v1.5
编码：`01101`；激活颜色：blue, orange, purple。

Matt sat on the **[生成正文开始]** edge of his bed, eyeing his reflection in the mirror across from him with a mixture of exasperation and detachment.

"Alright," he muttered, tugging at his rumpled hair, "I know what you're going to say, don't say it. Yes, I'm 33 years old, and I'm single. Yes, I'm unemployed. No, mom, dad, sister, brother, and cousin Betsy, I'm not a virgin. All right? Now let's move on."



完整生成 token 的原生检测状态（默认阈值4，仅诊断，未针对这个叙事提示词校准，不等于跨 tokenizer 的盲归因）：`unattributed`。

## Alpaca-7B
编码：`10101`；激活颜色：green, orange, purple。

Matt sat on the **[生成正文开始]** other side. He'd done this so often lately, it was almost like a routine. He could smell the pine of Kate's shirt, mixed with the sweetness of her neck. He could feel her little body snuggled against him, her head resting against his shoulder, almost like she was willing him to take her somewhere she'd never been before. He looked out at the starry night sky, and wondered if she was wishing the same thing he was.

完整生成 token 的原生检测状态（默认阈值4，仅诊断，未针对这个叙事提示词校准，不等于跨 tokenizer 的盲归因）：`unattributed`。

## 与原表表达的一致性

编码与激活颜色对应关系一致；表格中每行3个1符合奇数向上取整的半数编码。
原表的 token 着色没有遵守固定分区的一致性，具体反例及建议见 TABLE4_CONSISTENCY.md。

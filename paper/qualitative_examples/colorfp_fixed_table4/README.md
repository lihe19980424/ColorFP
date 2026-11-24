# ColorFP Table 4 复现产物

五个模型均在本地 A800 1号卡真实生成；没有付费 API 调用。
采用原 Table 4 的共同开头 `Matt sat on the`、五位编码、三位激活、固定分区种子15485863、delta2。
生成参数：temperature1、top_k0、top_p1、最多128个新 token，每模型固定一次采样；种子见 raw/*.json。
模型是此前实验中固定身份的五个本地 checkpoint；不套用聊天模板以保持共同续写输入，不能声称复现了作者未发布的原始随机样本或提示模板。

- `../../tables/colorfp_qualitative_examples.tex`：论文可引用的五行表，真实子词颜色及 LaTeX 下标。
- `EXAMPLES.md`：可直接阅读的共同输入、完整生成正文、编码和诊断。
- `examples.json`：表中展示的逐 token 信息及其在原始生成中的位置。
- `raw/*.json`：全部生成 token IDs、原始 tokenizer piece、颜色、是否加偏置、分区身份和完整原生检测结果。
- `manifest.json`：固定的生成参数、核心／生成器源码身份、原论文版本、模型身份。
- `source_snapshots/generation_table4_v1.py`：与生成 manifest 中 code_sha256 对应的原始生成源码快照，用于审查；不是以该移动后路径直接运行的脚本。
- `render_manifest.json`：后续排版导出器与输出 TeX 的身份；排版修正没有重新采样或修改原始数据。
- `TABLE4_CONSISTENCY.md` / `ORIGINAL_TABLE4_AUDIT.json`：原表与设计的一致性核对及重复 token 反例。
- `preview.tex`：独立预览入口。从本目录运行 `pdflatex preview.tex`；本服务器尚无 LaTeX 编译器，未编译 PDF。

在 `samplepaper.tex` 中可使用：

```latex
\input{tables/colorfp_qualitative_examples.tex}
```

需要 amsmath、amssymb、booktabs、xcolor、array；当前原论文已包含这些宏包。
保留 original samplepaper.tex 不变。

从 MarkLLM 根目录重新导出排版：

```bash
/home/lihe/anaconda3/envs/markllm/bin/python -m qualitative_experiments.table4 --render-only
```

生成资料已固定：当前脚本重新采样若身份变化会拒绝覆写；渲染可单独更新且保留原始生成身份。
表格只显示固定的前36个非特殊 token，避免人为挑选漂亮／成功的片段。
G/B/O/Y/P/R 是真实 token 颜色；+ 表示该颜色被加偏置。空格和子词边界保留为符号显示。
完整正文见 EXAMPLES.md。短片段及默认阈值下未成功恢复的完整样例，不作为模型归因准确率证据。

Source model 列是生成器的真实身份，不是检测器预测。另存 BLIND_DETECTION_DIAGNOSTIC.json，使用先前五分类验证集锁定的阈值0、遍历全部候选 tokenizer：本次5条中3条归因正确，LLaMA2拒判，Vicuna歧义；不据此汇报正式准确率，也不按结果重抽样。
显示的 sqcup 对 GPT2 是空格标记，对 SentencePiece 是其词边界标记；不将单词内部多个子词误当成一个颜色。

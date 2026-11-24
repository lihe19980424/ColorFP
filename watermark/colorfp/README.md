# ColorFP(fixed)

独立实现固定随机词表分区和 half-bit 模型指纹。遵循 KGW 的
`Config / Utils / LogitsProcessor / Watermark` 结构，保留旧 ColorMark。
现有代码仅在 AutoWatermark 和 AutoConfig 的注册表中新增 ColorFP。

## 使用

在 MarkLLM 根目录运行，复用已有的模型、tokenizer 和 TransformersConfig：

```python
from watermark.auto_watermark import AutoWatermark

watermark = AutoWatermark.load(
    "ColorFP",
    algorithm_config="config/ColorFP.json",
    transformers_config=transformers_config,
)
# 直接检测时使用续写正文；默认 return_full_text=True 与 KGW 流水线约定一致。
text = watermark.generate_watermarked_text(prompt, return_full_text=False)
result = watermark.detect_watermark(text)
print(result["z_scores"], result["recovered_fingerprint"])
print(result["attributed_model"], result["status"])
plain = watermark.generate_unwatermarked_text(prompt, return_full_text=False)
```

若使用现有 TruncatePromptTextEditor 流水线，保留生成默认值
`return_full_text=True`，由流水线移除 prompt，不要截断两次。
Encoder-decoder 的输出本来就不含 encoder prompt，不执行该切片。
检测 token 序列可使用 `detect_watermark_tokens(continuation_ids)`，
避免 decode/re-encode 改变 token 边界；序列必须只包含待检测正文。

生成的 sampling 参数优先级为调用参数 > TransformersConfig.gen_kwargs >
ColorFP 默认值；水印与无水印路径采用相同默认温度（1.0）、采样参数和
无效输出行屏蔽，只在水印路径增加指纹偏置。必须开启 do_sample。
模型输出 logits 宽度必须与 TransformersConfig.vocab_size 相同；
这个大小可以大于 tokenizer 的实际词表，以兼容填充输出层。

只检测时可将 TransformersConfig 的 model 设置为 None，
仍需正确的 tokenizer、vocab_size 和水印配置，无需加载模型权重。
配置对象在构造后视为不可变；更换指纹、种子或偏置时新建实例。

## 配置与编码

- num_bits = k；有效位数固定为 (k+1)//2。
- fingerprint 是长度为 k、恰有 ceil(k/2) 个 1 的二进制字符串。
- fingerprint_registry 为本 tokenizer/分区组的 model_id → fingerprint 映射。
- num_models 是本组已注册模型数量，必须与注册表长度一致；
  容量不超过 C(k, ceil(k/2))，不要求 num_models 等于 k。
- delta 可为一个正数，或长度为 k 的正数列表，分别指定各颜色偏置。
- hash_key 是固定种子。颜色分区与 fingerprint、注册表、delta 均无关。
- z_threshold 默认 4.0，min_tokens 默认 20：都是待校准的初始参数，
  不是论文指标或误报率保证。
- gamma 不作为手工配置项；使用每个颜色集合的实际大小计算。
- prefix_length、f_scheme、window_scheme、ID_Card、ID_Number 等旧配置会报错。

五位指纹示例（此处只是同一 tokenizer/分区组的示例模型名）：

```python
from watermark.auto_config import AutoConfig
from watermark.colorfp import ColorFP

config = AutoConfig.load(
    "ColorFP", transformers_config,
    num_bits=5, num_models=5, fingerprint="11100",
    fingerprint_registry={
        "model_a": "11100", "model_b": "11010", "model_c": "11001",
        "model_d": "01101", "model_e": "10101",
    },
)
watermark = ColorFP(config)
```

现有 AutoWatermark.load 不转发额外 kwargs；覆盖参数应通过 AutoConfig、
ColorFPConfig 或直接构造 ColorFP，不能把覆盖值传给旧工厂后假定已经生效。

## 固定分区和统计

1. 对 tokenizer 中有效 token ID 排序；默认移除 all_special_ids。
2. 使用独立 CPU torch.Generator 和 hash_key 对这些 ID 随机排列，
   不改变全局随机状态，也不依赖生成设备或上下文。
3. 划分为 2k 个片段，依次为颜色 1、背景、颜色 2、背景……。
   除不尽的余数依次分给前面的片段；背景片段合并。
4. token_to_color 中 -1 表示不参与统计，0 表示背景，1..k 表示颜色。
5. gamma_c = |C_c| / |V_eligible|。T 是全部参与统计的 token 数，
   包含所有颜色及背景，不因前缀哈希跳过任何位置：
   Z_c = (n_c - T*gamma_c) / sqrt(T*gamma_c*(1-gamma_c))。
6. 每位使用严格 Z_c > z_threshold 恢复，然后精确匹配注册表。

默认特殊 token 不加偏置、不进入 T；模型输出层中没有对应 tokenizer ID
的填充行在水印和无水印生成中都被屏蔽，也不进入统计。
若 exclude_special_tokens=False，特殊 token 纳入分区和统计；
注意 skip_special_tokens 解码仍会删除它们，精确实验建议使用 token 接口。

实例提供 utils.manifest（包括 tokenizer_id、partition_id、PyTorch 版本、
词表大小、颜色大小及 gamma）。实验应保存配置、tokenizer 版本和该 manifest，
生成与检测核对 partition_id；CPU 分区解决设备差异，但不保证不同版本
随机数实现完全相同。内部映射 tensor 不应直接修改。

## 检测输出

detect_watermark(text) 返回稳定字段：

| 字段 | 含义 |
| --- | --- |
| num_tokens / num_ignored_tokens | 实际计入 / 忽略的 token 数 |
| color_counts / background_count | 全部 k 个颜色计数 / 背景计数 |
| gamma / z_scores | 每颜色基线比例 / Z 分数 |
| recovered_fingerprint | 阈值恢复后的完整指纹 |
| attributed_model | 注册表精确匹配的模型，否则 None |
| target_match / is_watermarked | 是否匹配本实例的目标 fingerprint |
| registry_match | 是否匹配本组任一注册模型 |
| status | matched、unattributed 或 insufficient_evidence |
| partition_id / tokenizer_id | 本次检测使用的分区和 tokenizer 标识 |
| score / score_type / score_threshold | 目标指纹匹配余量 / 类型 / 参考边界 0 |
| sufficient_evidence | 是否达到最小有效长度 |

score 是所有位匹配余量的最小值：目标位为 1 时用 Z_c - tau，
目标位为 0 时用 tau - Z_c。它不是 Z 分数或概率。
正值表示全部位严格位于目标侧，负值表示至少一位不匹配；
等于 0 时由 target_match 处理严格大于和小于等于的边界语义。
不能继续使用旧的 z_threshold=4 对这个标量作二次阈值判断。

证据不足时，z_scores 为 k 个 None，score、恢复指纹和匹配状态为 None；
is_watermarked 为 False 仅用于兼容旧接口，不代表确定无水印。
旧标量评估器必须先按 sufficient_evidence 筛选并单独报告拒判数量，
不要把 None 填成 0。return_dict=False 返回 (is_watermarked, score)。

目标指纹可以未注册；即使 target_match=True，未匹配到模型名时仍返回
status=unattributed。无匹配不等于人类文本，归因命中也不代表对其他
未注册模型的排除。阈值需在独立验证集校准，重复 token 和非均匀语言分布
会影响理论基线的统计解释。

get_data_for_visualization 保留旧可视化的 0/1/-1 高亮，同时在返回对象的
color_ids 属性中提供完整颜色编号。也提供基类的 get_data_for_visualize 别名。

## 不同 tokenizer 的模型归因

各 tokenizer/分区组建立一个 detector，注册表只包含该组的模型。
同一个模型 ID 不能重复注册到多个组；不同组允许同样的二进制指纹。

```python
from watermark.colorfp import ColorFPAttributor
attributor = ColorFPAttributor({"gpt_group": detector_gpt, "llama_group": detector_llama})
result = attributor.detect_watermark(text)
```

每组分别 tokenize 和评分。唯一匹配且所有组都有足够证据才返回 matched；
多个匹配返回 ambiguous；任何未决组证据不足时，不强制唯一归因。
结果包含每组完整检测输出。多候选归因的总体误报率须联合校准。
默认 JSON 的 model_a/b/c 仅是同分区示例，不是已经验证过的真实模型标签。

## 验证

不下载模型，采用合成 token、真实 PyTorch 及随机初始化的微型 GPT2/T5：

```bash
/home/lihe/anaconda3/envs/markllm/bin/python -B -m unittest discover -s test_code -p test_colorfp.py -v
```

覆盖完整 Z 公式、独立计数、任意位数、固定映射、余数、短文本、阈值边界、
兼容接口、多组歧义及实际 Transformers 生成。CUDA 可用时执行设备一致性检查。
这些是实现正确性检查，不代替真实模型数据集上的 FPR、Macro-F1、
混淆矩阵、拒判率和生成质量评估。

本机验证记录：2026-11-16，markllm 环境使用 PyTorch 2.5.1+cu124 / Transformers 4.51.3。
当前 sm_120 显卡超出该 PyTorch 构建支持范围，CUDA 内核测试按环境不兼容跳过；
不自动升级环境，以免影响现有 baseline。CPU 与微型模型测试可独立运行。

# ColorFP(prefix) — POGER experiment

Protocol: human-prefix-continuation. Exact paper reproduction: false.

Validation selects the threshold; the test split is evaluated once with that threshold.
Abstentions/ambiguities count as false negatives; no true-label tokenizer routing.

| Setting | GPT2-XL | GPT-J | LLaMA2 | Vicuna | Alpaca | Macro-F1 | Test N | tau |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 3-class | 96.50 | — | 97.67 | 90.46 | — | 94.88 | 396 | 2.25 |
| 5-class | 96.50 | 97.67 | 87.29 | 77.78 | 88.24 | 89.49 | 660 | 3.0 |

## Differences and scope

- Original ColorFP generation seeds, bias settings and raw outputs were not released.
- POGER does not specify the exact Alpaca checkpoint; a documented public candidate is used.
- The Llama-2 mirror's orphan added <pad> token is excluded by loading its original SentencePiece vocabulary.
- Refusal detection is an explicit heuristic, not the unpublished original filter.
- Prompt/group IDs are inferred from validated contiguous blocks of eight rows.
- Original questions are absent; the first 50 words of the human answer are used as continuation prompts.

Training groups are reserved: the fixed watermark detector requires no training.
Only this explicitly configured prefix variant is evaluated; no baseline result is fabricated.

Variant: prefix_onebit; active bits: {"3": 1, "5": 1}.

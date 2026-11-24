# Additional classification settings and attack pilot

All numbers are local runs. No averaging of eight-class class columns to represent retraining.

| Method | Classes | ID Macro-F1 (%) | ID accuracy (%) | QA→Writing F1 (%) | Writing→QA F1 (%) | Status |
|---|---:|---:|---:|---:|---:|---|
| Sniffer | 3 | 65.42 | 65.91 | 64.06 | 61.43 | complete |
| Sniffer | 5 | 58.95 | 59.24 | 62.83 | 55.17 | complete |
| Sniffer | 8 | 53.88 | 54.26 | 54.69 | 46.93 | complete |
| T5-Sentinel | 3 | 72.61 | 72.73 | 62.82 | 61.88 | complete |
| T5-Sentinel | 5 | 66.06 | 66.06 | 43.84 | 41.35 | complete |
| T5-Sentinel | 8 | 64.91 | 64.68 | 28.30 | 37.03 | complete |
| SeqXGPT | 3 | 67.34 | 67.68 | 62.60 | 65.42 | complete |
| SeqXGPT | 5 | 61.26 | 61.21 | 62.79 | 53.89 | complete |
| SeqXGPT | 8 | 61.02 | 61.46 | 58.69 | 55.59 | complete |
| DNA-GPT White | 3 | 66.47 | 67.93 | -- | -- | complete |
| DNA-GPT White | 5 | 57.32 | 58.18 | -- | -- | complete |
| DNA-GPT White | 8 | -- | -- | -- | -- | unsupported_original_setting |
| DNA-GPT Black | 3 | 56.30 | 57.32 | -- | -- | complete |
| DNA-GPT Black | 5 | 35.75 | 38.64 | -- | -- | complete |
| DNA-GPT Black | 8 | -- | -- | -- | -- | unsupported_original_setting |
| POGER | 3 | 95.48 | 95.45 | 93.46 | 92.16 | complete |
| POGER | 5 | 93.46 | 93.48 | 89.97 | 93.09 | complete |
| POGER | 8 | 90.73 | 90.72 | 82.44 | 81.35 | complete |
| ColorFP(fixed) | 3 | 88.67 | 79.80 | 85.57 | 89.52 | complete |
| ColorFP(fixed) | 5 | 81.14 | 71.67 | 74.84 | 83.26 | complete |
| ColorFP(fixed) | 8 | -- | -- | -- | -- | unsupported_original_setting |
| ColorFP(prefix, 1-bit) | 3 | 94.88 | 90.66 | 91.97 | 96.32 | complete |
| ColorFP(prefix, 1-bit) | 5 | 89.49 | 82.12 | 82.98 | 92.98 | complete |
| ColorFP(prefix, matched) | 3 | 95.06 | 91.16 | 93.67 | 96.55 | complete |
| ColorFP(prefix, matched) | 5 | 89.87 | 82.73 | 85.10 | 92.49 | complete |

## Paired attack pilot

Two predeclared test groups, one QA and one Writing. Accuracy and macro F1 in %. Results are not full test-set estimates.

| Method | Classes | N per condition | Clean Acc / F1 | Substitution Acc / F1 | Paraphrase Acc / F1 |
|---|---:|---:|---|---|---|
| Sniffer | 3 | 6 | 83.33 / 82.22 | 66.67 / 55.56 | 66.67 / 53.33 |
| Sniffer | 5 | 10 | 80.00 / 79.33 | 40.00 / 32.38 | 50.00 / 36.67 |
| Sniffer | 8 | 16 | 68.75 / 69.58 | 12.50 / 2.94 | 25.00 / 22.50 |
| T5-Sentinel | 3 | 6 | 66.67 / 55.56 | 33.33 / 33.33 | 66.67 / 66.67 |
| T5-Sentinel | 5 | 10 | 40.00 / 35.05 | 30.00 / 25.71 | 30.00 / 25.00 |
| T5-Sentinel | 8 | 16 | 62.50 / 63.75 | 62.50 / 63.99 | 43.75 / 40.48 |
| SeqXGPT | 3 | 6 | 66.67 / 66.67 | 33.33 / 19.05 | 50.00 / 38.89 |
| SeqXGPT | 5 | 10 | 70.00 / 63.33 | 20.00 / 6.67 | 40.00 / 30.00 |
| SeqXGPT | 8 | 16 | 62.50 / 61.67 | 12.50 / 2.78 | 18.75 / 11.90 |
| DNA-GPT White | 3 | 6 | 66.67 / 66.67 | 33.33 / 26.67 | 50.00 / 38.89 |
| DNA-GPT White | 5 | 10 | 50.00 / 46.10 | 30.00 / 22.67 | 10.00 / 10.00 |
| DNA-GPT Black | 3 | 6 | 33.33 / 27.78 | 50.00 / 46.67 | 50.00 / 41.27 |
| DNA-GPT Black | 5 | 10 | 30.00 / 25.00 | 30.00 / 19.43 | 40.00 / 33.33 |
| ColorFP(fixed) | 3 | 6 | 83.33 / 88.89 | 66.67 / 77.78 | 50.00 / 66.67 |
| ColorFP(fixed) | 5 | 10 | 70.00 / 69.33 | 40.00 / 43.33 | 10.00 / 13.33 |

POGER attacked-text features are unavailable: clean probabilities must not be reused after editing. No paid API calls.
ColorFP uses separate watermarked continuations; the baseline corpus is original unwatermarked text.
Substitution modifies floor(0.30*T) original RoBERTa BPE positions with nonidentity MLM predictions; DIPPER rewrites full text.

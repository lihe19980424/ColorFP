# ColorFP effective-bit ablation (k=8)

Measured curves only; no monotonicity or optimum is imposed.

| Method | Active bits | PPL | PPL / unwatermarked | Macro-F1 (%) | Accuracy (%) | tau |
|---|---:|---:|---:|---:|---:|---:|
| fixed | 1 | 8.359 | 1.069 | 65.03 | 54.50 | 3.75 |
| prefix | 1 | 8.704 | 1.113 | 87.72 | 80.00 | 2.75 |
| fixed | 2 | 9.806 | 1.254 | 67.04 | 58.50 | 2.50 |
| prefix | 2 | 9.889 | 1.265 | 83.70 | 75.00 | 2.25 |
| fixed | 3 | 9.023 | 1.154 | 71.80 | 65.50 | 2.00 |
| prefix | 3 | 9.940 | 1.271 | 84.95 | 75.00 | 1.50 |
| fixed | 4 | 10.603 | 1.356 | 67.40 | 55.00 | 0.00 |
| prefix | 4 | 10.388 | 1.329 | 82.63 | 73.00 | 0.75 |
| fixed | 5 | 10.180 | 1.302 | 51.05 | 42.50 | 0.00 |
| prefix | 5 | 11.074 | 1.416 | 79.43 | 69.00 | 0.25 |
| fixed | 6 | 10.521 | 1.346 | 48.07 | 36.00 | 0.25 |
| prefix | 6 | 10.470 | 1.339 | 75.30 | 64.50 | 0.25 |
| fixed | 7 | 10.437 | 1.335 | 30.85 | 21.00 | 0.00 |
| prefix | 7 | 10.646 | 1.362 | 73.02 | 62.50 | 0.00 |

Unwatermarked source-model geometric PPL: 7.818.
Shading: 95% prompt-group bootstrap intervals; single generation seed, not seed-to-seed uncertainty.
All candidate tokenizers are evaluated; no true-label tokenizer routing. Thresholds selected on val only.
PPL is a model-based quality proxy, not a guarantee of human-rated fluency. Models/tokenizers differ, so per-model PPL is also preserved in summary.json.
Continuation protocol, model identities, codebook selection, prefix boundary handling and differences are documented in README.md.

# Third-party sources

The extracted ColorFP interface reuses MarkLLM infrastructure. The retained base classes, TransformersConfig, visualization data container, configuration loader and exceptions originate from THU-BPM/MarkLLM. Their Apache-2.0 notices are retained, together with the Apache-2.0 license in LICENSE.

Each baseline preserves its upstream source manifest, pinned commit, file hashes and original license in `baseline_experiments/<method>/upstream/`.

| Method | Upstream repository |
|---|---|
| Sniffer | https://github.com/OpenLMLab/Sniffer |
| T5-Sentinel | See `baseline_experiments/t5_sentinel/upstream/SOURCE_MANIFEST.json` |
| SeqXGPT | See `baseline_experiments/seqxgpt/upstream/SOURCE_MANIFEST.json` |
| DNA-GPT | See `baseline_experiments/dna_gpt/upstream/SOURCE_MANIFEST.json` |
| POGER | https://github.com/ICTMCG/POGER |

Datasets and pretrained models retain their respective upstream terms. Their download locations and experiment identities are recorded in configurations and source manifests. The GitHub file selection excludes external datasets, model weights and the third-party POGER reference PDF. The local `paper/` directory contains the moved manuscript, figures and result tables.

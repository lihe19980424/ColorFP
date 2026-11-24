"""Sniffer contrastive features reconstructed from paper and upstream schema.

The official classifier consumes losses + pct + std + Pearson + Spearman.
The released repository omits the backend that creates that feature dictionary;
the precise reconstruction choices are documented in README.md.
"""
from functools import lru_cache
import importlib.util
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.stats import rankdata


@lru_cache(maxsize=1)
def upstream_alignment():
    path = Path(__file__).parent / "upstream/sniffer_ppl_calculation.py"
    spec = importlib.util.spec_from_file_location("sniffer_official_alignment", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def align(text, ids, nll, tokenizer, kind):
    """Reuse official byte/SentencePiece-to-word alignment verbatim."""
    import torch
    module = upstream_alignment()
    ids = torch.tensor(ids, dtype=torch.long)
    if kind == "llama":
        calc = module.SPLlamaTokenizerPPLCalc(None, tokenizer, "cpu")
        words = module.split_sentence(text, use_sp=True)
        _, mapping = calc.get_sp_bytes(words)
        byte_nll = calc.get_bbs_ll(ids, nll)
        start = 0
    else:
        from transformers.models.gpt2.tokenization_gpt2 import bytes_to_unicode
        calc = module.BBPETokenizerPPLCalc(bytes_to_unicode(), None, tokenizer, "cpu")
        words = module.split_sentence(text)
        _, mapping = calc.get_bbpe_bytes(words)
        byte_nll = calc.get_bbs_ll(ids, nll)
        start = calc.get_begin_word_idx(ids, mapping)
    values = calc.calc_token_ppl(mapping, byte_nll)
    if not values or not np.isfinite(values).all():
        raise ValueError("Word alignment produced empty/nonfinite values")
    return {"mean_nll": float(np.mean(nll)), "begin_word": int(start),
            "word_nll": [float(v) for v in values], "num_tokens": len(ids)}


def aligned_arrays(raw):
    begin = max(r["begin_word"] for r in raw)
    end = min(len(r["word_nll"]) for r in raw)
    if end - begin < 2:
        raise ValueError("At least two common word/whitespace positions required")
    arrays = np.asarray([r["word_nll"][begin:end] for r in raw], dtype=np.float64)
    if not np.isfinite(arrays).all() or np.any(arrays < 0):
        raise ValueError("Invalid negative log probabilities")
    return arrays


def fit_normalizer(training_raw):
    """Fit exclusively on the scenario's training examples."""
    means = np.mean([[r["mean_nll"] for r in row] for row in training_raw], axis=0)
    if not np.isfinite(means).all() or np.any(means <= 0):
        raise ValueError("Invalid training normalization statistics")
    return means.tolist()


def correlation(a, b):
    a, b = a - a.mean(), b - b.mean()
    denominator = np.linalg.norm(a) * np.linalg.norm(b)
    return float(np.dot(a, b) / denominator) if denominator > 1e-15 else 0.0


def feature_names(models):
    pairs = list(combinations(models, 2))
    return ([f"mean_nll:{m}" for m in models]
            + [f"{name}:{a}:{b}" for name in ("pct_lower", "std_diff", "pearson", "spearman")
               for a, b in pairs])


def extract_features(raw, training_means):
    arrays = aligned_arrays(raw) / np.asarray(training_means)[:, None]
    norms = np.abs(arrays).sum(axis=1, keepdims=True)
    arrays = np.divide(arrays, norms, out=np.zeros_like(arrays), where=norms > 0)
    pct, std, pearson, spearman = [], [], [], []
    for i, j in combinations(range(len(raw)), 2):
        a, b = arrays[i], arrays[j]
        pct.append(float(np.mean(a < b)))
        std.append(float(np.std(a - b, ddof=0)))
        pearson.append(correlation(a, b))
        spearman.append(correlation(rankdata(a), rankdata(b)))
    values = np.array([r["mean_nll"] for r in raw] + pct + std + pearson + spearman,
                      dtype=np.float32)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite Sniffer features")
    return values

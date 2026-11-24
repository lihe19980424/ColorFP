"""DNA-GPT scores. No gold source labels enter score computation."""
import math
import re
from collections import Counter
from nltk.stem import PorterStemmer

_STEMMER = PorterStemmer()


def words(text):
    # Official DNA-GPT ROUGE-style tokenizer, without stopword removal.
    tokens = re.sub(r"[^a-z0-9]+", " ", text.lower()).split()
    return [_STEMMER.stem(t) if len(t) > 3 else t for t in tokens]


def ngrams(tokens, n):
    return Counter(tuple(tokens[i:i+n]) for i in range(len(tokens)-n+1))


def black_scores(original, regenerated):
    """Paper Eq. 3.1 (sets, 4..25); multiset variant as a sensitivity check.

    Empty generations contribute zero and stay in the K denominator.
    The multiset variant is NOT claimed to reproduce the buggy UI script.
    """
    target = words(original)
    targets = {n: ngrams(target, n) for n in range(4, 26)}
    paper = multiset = 0.0
    for text in regenerated:
        tokens = words(text)
        if not tokens:
            continue
        for n, a in targets.items():
            if not a:
                continue
            b = ngrams(tokens, n)
            weight = n * math.log(n) / len(tokens)
            paper += weight * len(a.keys() & b.keys()) / len(a)
            multiset += weight * sum((a & b).values()) / sum(a.values())
    k = len(regenerated)
    return {"bscore": paper / k if k else None,
            "bscore_multiset": multiset / k if k else None}


def white_scores(original_mean, regenerated_means, original_sum, regenerated_sums):
    if not regenerated_means or any(x is None for x in [original_mean, *regenerated_means]):
        return {"wscore": None, "wscore_sum": None}
    k = len(regenerated_means)
    return {"wscore": original_mean - sum(regenerated_means) / k,
            "wscore_sum": original_sum - sum(regenerated_sums) / k}


def choose(scores, labels):
    """Return missing evidence rather than silently dropping failed candidates."""
    if len(scores) != len(labels) or any(x is None or not math.isfinite(x) for x in scores):
        return "insufficient_evidence"
    # Predeclared class order resolves ties; report tie counts separately.
    return labels[max(range(len(scores)), key=lambda i: scores[i])]

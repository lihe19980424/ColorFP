"""POGER groups, explicit prompt protocols and group-level output filtering."""
from __future__ import annotations
from provenance.paths import resource_path

from collections import Counter
import hashlib
import json
from pathlib import Path
import re

LABELS = ["human", "gpt2-xl", "gpt-j-6b", "Llama-2-13b-chat-hf",
          "vicuna-13b-v1.5", "alpaca-7b", "gpt-3.5-turbo", "gpt-4-1106-preview"]
SPLITS = ("train", "val", "test")


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    separators=(",", ":")).encode()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def atomic_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def load_jsonl(path):
    with Path(resource_path(path)).open() as f:
        return [json.loads(line) for line in f if line.strip()]


def load_groups(dataset_dir):
    result = {}
    for split in SPLITS:
        rows = load_jsonl(Path(dataset_dir) / f"{split}.jsonl")
        if len(rows) % len(LABELS):
            raise ValueError(f"Incomplete POGER group in {split}")
        groups = []
        for index, start in enumerate(range(0, len(rows), len(LABELS))):
            block = rows[start:start + len(LABELS)]
            if [r["label"] for r in block] != LABELS or len({r["source"] for r in block}) != 1:
                raise ValueError(f"Cannot infer contiguous POGER group: {split}:{index}")
            human = block[0]
            groups.append({
                "group_id": f"{split}:{index:04d}", "split": split, "group_index": index,
                "source": human["source"], "human_text": human["text"],
                "human_text_sha256": hashlib.sha256(human["text"].encode()).hexdigest(),
                "source_rows_sha256": fingerprint(block),
            })
        result[split] = groups
    return result


def assign_prompts(groups, mode, prefix_words=50, original_path=None):
    if mode not in ("prefix", "original"):
        raise ValueError("Prompt protocol unresolved: choose prefix or supply original prompts")
    originals = {}
    if mode == "original":
        if not original_path:
            raise ValueError("--original-prompts is required")
        for row in load_jsonl(original_path):
            key = row.get("group_id", f"{row.get('split')}:{row.get('group_index', -1):04d}")
            if key in originals or not isinstance(row.get("prompt"), str) or not row["prompt"].strip():
                raise ValueError(f"Invalid/duplicate original prompt: {key}")
            originals[key] = row["prompt"]
    for split_groups in groups.values():
        for group in split_groups:
            if mode == "prefix":
                # Preserve original whitespace/punctuation through the selected word boundary.
                words = list(re.finditer(r"\S+", group["human_text"]))
                if not words:
                    raise ValueError(f"Empty human text: {group['group_id']}")
                prompt = group["human_text"][:words[min(prefix_words, len(words)) - 1].end()]
            else:
                if group["group_id"] not in originals:
                    raise ValueError(f"Original prompt missing for {group['group_id']}")
                prompt = originals[group["group_id"]]
            group["prompt"] = prompt
            group["prompt_mode"] = mode
            group["prompt_sha256"] = hashlib.sha256(prompt.encode()).hexdigest()
    return groups


# Fixed before seeing any detector predictions; applied identically to all models.
# This is a documented operational approximation, not POGER's unpublished filter.
REFUSALS = [
    re.compile(r"^\s*(?:sorry[,!]?\s*|i(?:'m| am) sorry[,!.]?\s*)?(?:but\s+)?i (?:cannot|can't|am unable to) (?:help|assist|provide|fulfill|comply)", re.I),
    re.compile(r"^\s*as an? (?:ai|artificial intelligence|language model)\b.{0,150}\b(?:cannot|can't|unable|not able)\b", re.I | re.S),
]


def filter_reason(text, max_words=350):
    if len(text.split()) > max_words:
        return "over_word_limit"
    if any(pattern.search(text) for pattern in REFUSALS):
        return "refusal"
    # Empty/short outputs remain in the denominator as insufficient evidence.
    return None


def source_counts(groups):
    return dict(Counter(g["source"] for g in groups))

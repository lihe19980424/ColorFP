# ============================================
# ColorFP: fixed partitioning and half-bit fingerprints
# ============================================
from __future__ import annotations

import hashlib
import json
from math import comb, isfinite, sqrt
from numbers import Real
from pathlib import Path

import torch
from transformers import LogitsProcessor, LogitsProcessorList

from ..base import BaseConfig, BaseWatermark
from utils.transformers_config import TransformersConfig
from visualize.data_for_visualization import DataForVisualization


def _positive_int(value, name):
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _finite_number(value, name, minimum=0.0, strict=False):
    if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    if value < minimum or (strict and value == minimum):
        relation = "greater than" if strict else "at least"
        raise ValueError(f"{name} must be {relation} {minimum}")
    return float(value)


def _digest(value):
    serialized = json.dumps(value, sort_keys=True, ensure_ascii=True,
                            separators=(",", ":"), default=str)
    return hashlib.sha256(serialized.encode()).hexdigest()


class ColorFPConfig(BaseConfig):
    """Configuration for one tokenizer/partition group, following KGW's API."""

    def __init__(self, algorithm_config_path=None, transformers_config=None, **kwargs):
        if transformers_config is None:
            raise ValueError("transformers_config is required; model may be None for detection")
        # Explicit path avoids BaseConfig's property-as-function default fallback.
        path = algorithm_config_path or (
            Path(__file__).resolve().parents[2] / "config/ColorFP.json")
        super().__init__(str(path), transformers_config, **kwargs)

    @property
    def algorithm_name(self):
        return "ColorFP"

    def initialize_parameters(self):
        data = self.config_dict
        if not isinstance(data, dict):
            raise ValueError("ColorFP configuration must be a JSON object")
        if data.get("algorithm_name", "ColorFP") != self.algorithm_name:
            raise ValueError("algorithm_name must be ColorFP")
        obsolete = {"gamma", "prefix_length", "f_scheme", "window_scheme",
                    "ID_Card", "ID_Number"}
        if obsolete.intersection(data):
            raise ValueError(
                f"Unsupported legacy ColorMark settings: {sorted(obsolete.intersection(data))}")
        self.num_bits = _positive_int(data["num_bits"], "num_bits")
        self.effective_bits = (self.num_bits + 1) // 2
        self.fingerprint = self.validate_fingerprint(data["fingerprint"])
        registry = data.get("fingerprint_registry", {})
        if not isinstance(registry, dict):
            raise ValueError("fingerprint_registry must map model IDs to binary strings")
        self.fingerprint_registry = {}
        for model_id, fingerprint in registry.items():
            if not isinstance(model_id, str) or not model_id:
                raise ValueError("Model IDs must be nonempty strings")
            self.fingerprint_registry[model_id] = self.validate_fingerprint(fingerprint)
        fingerprints = list(self.fingerprint_registry.values())
        if len(set(fingerprints)) != len(fingerprints):
            raise ValueError("Registered fingerprints must be unique within a partition group")
        self.num_models = data.get("num_models", len(registry))
        if type(self.num_models) is not int or self.num_models != len(registry):
            raise ValueError("num_models must equal the number of registered models")
        if self.num_models > comb(self.num_bits, self.effective_bits):
            raise ValueError("Too many models for the half-bit codebook")
        delta = data.get("delta", 2.0)
        values = delta if isinstance(delta, list) else [delta] * self.num_bits
        if len(values) != self.num_bits:
            raise ValueError("delta must be a scalar or a list of num_bits values")
        self.delta = [_finite_number(v, "delta", strict=True) for v in values]
        self.hash_key = data.get("hash_key", 15485863)
        if type(self.hash_key) is not int or not 0 <= self.hash_key < 2**63:
            raise ValueError("hash_key must be an integer in [0, 2**63)")
        self.z_threshold = _finite_number(data.get("z_threshold", 4.0), "z_threshold")
        self.min_tokens = _positive_int(data.get("min_tokens", 20), "min_tokens")
        self.temperature_inner = _finite_number(
            data.get("temperature_inner", 1.0), "temperature_inner", strict=True)
        self.exclude_special_tokens = data.get("exclude_special_tokens", True)
        if type(self.exclude_special_tokens) is not bool:
            raise ValueError("exclude_special_tokens must be boolean")
        _positive_int(self.vocab_size, "vocab_size")

    def validate_fingerprint(self, fingerprint):
        if (not isinstance(fingerprint, str) or len(fingerprint) != self.num_bits
                or set(fingerprint) - {"0", "1"}):
            raise ValueError("fingerprint must be a binary string of length num_bits")
        if fingerprint.count("1") != self.effective_bits:
            raise ValueError("fingerprint must contain ceil(num_bits / 2) active bits")
        return fingerprint


class ColorFPUtils:
    """CPU partition shared by embedding and detection; independent of the UMF.

    Color IDs: -1 = excluded, 0 = background, 1..k = fingerprint colors.
    Shuffle eligible IDs once with a local CPU generator, then split into 2k
    alternating color/background segments. First remainder segments get +1 ID.
    """

    def __init__(self, config: ColorFPConfig):
        self.config = config
        tokenizer = config.generation_tokenizer
        vocab = tokenizer.get_vocab()
        vocab_ids = sorted(set(vocab.values()))
        if not vocab_ids or any(type(i) is not int or i < 0 or i >= config.vocab_size
                                for i in vocab_ids):
            raise ValueError("Tokenizer IDs must fit within configured model vocab_size")
        special_ids = set(getattr(tokenizer, "all_special_ids", []))
        excluded = special_ids if config.exclude_special_tokens else set()
        eligible = torch.tensor([i for i in vocab_ids if i not in excluded],
                                dtype=torch.long, device="cpu")
        if eligible.numel() < 2 * config.num_bits:
            raise ValueError("Eligible vocabulary must have at least 2 * num_bits tokens")
        self.vocab_size = config.vocab_size
        self.eligible_vocab_size = eligible.numel()
        rng = torch.Generator(device="cpu").manual_seed(config.hash_key)
        shuffled = eligible[torch.randperm(self.eligible_vocab_size,
                                          generator=rng, device="cpu")]
        self.token_to_color = torch.full((self.vocab_size,), -1,
                                         dtype=torch.long, device="cpu")
        parts = 2 * config.num_bits
        sizes = [self.eligible_vocab_size // parts
                 + int(i < self.eligible_vocab_size % parts) for i in range(parts)]
        offset = 0
        for index, size in enumerate(sizes):
            color = index // 2 + 1 if index % 2 == 0 else 0
            self.token_to_color[shuffled[offset:offset + size]] = color
            offset += size
        self.color_sizes = torch.bincount(
            self.token_to_color[eligible], minlength=config.num_bits + 1).tolist()
        self.gamma = [size / self.eligible_vocab_size for size in self.color_sizes[1:]]
        backend = getattr(tokenizer, "backend_tokenizer", None)
        backend_data = json.loads(backend.to_str()) if backend is not None else None
        if backend_data is not None:
            # These per-call options do not identify the tokenizer's vocabulary.
            backend_data.pop("padding", None)
            backend_data.pop("truncation", None)
        self.tokenizer_id = _digest({
            "class": type(tokenizer).__name__, "vocab": vocab,
            "special_ids": sorted(special_ids), "backend": backend_data,
            "init_kwargs": getattr(tokenizer, "init_kwargs", {}),
        })
        self.partition_id = _digest({
            "version": "colorfp-fixed-v1", "tokenizer_id": self.tokenizer_id,
            "token_to_color": self.token_to_color.tolist(),
        })
        self.manifest = {
            "version": "colorfp-fixed-v1", "partition_id": self.partition_id,
            "tokenizer_id": self.tokenizer_id, "torch_version": str(torch.__version__),
            "num_bits": config.num_bits, "vocab_size": self.vocab_size,
            "eligible_vocab_size": self.eligible_vocab_size,
            "color_sizes": list(self.color_sizes), "gamma": list(self.gamma),
        }
        self.invalid_output_ids = torch.tensor(
            sorted(set(range(self.vocab_size)) - set(vocab_ids)),
            dtype=torch.long, device="cpu")
        color_bias = torch.tensor([0.0] + [
            config.delta[c] * int(config.fingerprint[c]) for c in range(config.num_bits)],
            dtype=torch.float64, device="cpu")
        self.bias = color_bias[self.token_to_color.clamp_min(0)]

    def score_sequence(self, input_ids: torch.Tensor):
        """Return all color statistics and aligned flags, without a prefix skip."""
        ids = torch.as_tensor(input_ids, device="cpu")
        if ids.ndim != 1 or (ids.numel() and ids.dtype not in (
                torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8)):
            raise ValueError("score_sequence expects a one-dimensional integer token sequence")
        ids = ids.to(dtype=torch.long)
        if ids.numel() and (ids.min() < 0 or ids.max() >= self.vocab_size):
            raise ValueError("Token ID outside configured vocabulary")
        flags = self.token_to_color[ids]
        counts = torch.bincount(
            flags[flags >= 0], minlength=self.config.num_bits + 1).tolist()
        total = sum(counts)
        enough = total >= self.config.min_tokens
        z_scores = (
            [(count - total * gamma) / sqrt(total * gamma * (1 - gamma))
             for count, gamma in zip(counts[1:], self.gamma)]
            if enough else [None] * self.config.num_bits)
        return {
            "num_tokens": total, "num_ignored_tokens": len(ids) - total,
            "color_counts": counts[1:], "background_count": counts[0],
            "gamma": list(self.gamma), "z_scores": z_scores,
            "sufficient_evidence": enough,
        }, flags.tolist()


class ColorFPLogitsProcessor(LogitsProcessor):
    """Broadcast a precomputed fingerprint bias across batches and beam rows."""

    def __init__(self, config: ColorFPConfig, utils: ColorFPUtils):
        self.config = config
        self.utils = utils
        self._cache = {}

    def __call__(self, input_ids, scores):
        if scores.ndim != 2 or scores.shape[-1] != self.utils.vocab_size:
            raise ValueError("Logits width must equal configured model vocab_size")
        key = (scores.device, scores.dtype)
        if key not in self._cache:
            self._cache[key] = self.utils.bias.to(device=scores.device, dtype=scores.dtype)
        return scores + self._cache[key]


class _ValidVocabularyProcessor(LogitsProcessor):
    """Suppress undecodable output rows equally in both generation paths."""

    def __init__(self, utils):
        self.utils = utils
        self._cache = {}

    def __call__(self, input_ids, scores):
        if scores.shape[-1] != self.utils.vocab_size:
            raise ValueError("Logits width must equal configured model vocab_size")
        if scores.device not in self._cache:
            self._cache[scores.device] = self.utils.invalid_output_ids.to(scores.device)
        if self.utils.invalid_output_ids.numel():
            scores = scores.clone()
            scores[:, self._cache[scores.device]] = -float("inf")
        return scores


class ColorFP(BaseWatermark):
    """ColorFP(fixed), exposing the same generation/detection methods as KGW."""

    def __init__(self, algorithm_config=None,
                 transformers_config: TransformersConfig | None = None, *args, **kwargs):
        if isinstance(algorithm_config, ColorFPConfig):
            if kwargs:
                raise ValueError("Apply overrides when constructing ColorFPConfig")
            self.config = algorithm_config
        elif algorithm_config is None or isinstance(algorithm_config, (str, Path)):
            self.config = ColorFPConfig(algorithm_config, transformers_config, **kwargs)
        else:
            raise TypeError("algorithm_config must be a path or ColorFPConfig")
        self.utils = ColorFPUtils(self.config)
        self.logits_processor = ColorFPLogitsProcessor(self.config, self.utils)
        self._valid_vocabulary_processor = _ValidVocabularyProcessor(self.utils)
        self._models_by_fingerprint = {
            fp: name for name, fp in self.config.fingerprint_registry.items()}

    def _generate(self, prompt, watermarked, return_full_text=True, **kwargs):
        model = self.config.generation_model
        tokenizer = self.config.generation_tokenizer
        if model is None:
            raise ValueError("A generation model is required for text generation")
        options = dict(self.config.gen_kwargs)
        options.update(kwargs)
        options.setdefault("do_sample", True)
        if not options["do_sample"]:
            raise ValueError("ColorFP generation requires do_sample=True")
        options.setdefault("temperature", self.config.temperature_inner)
        if options.get("num_return_sequences", 1) != 1:
            raise ValueError("The text generation interface returns exactly one sequence")
        pad_id = getattr(tokenizer, "pad_token_id", None)
        if pad_id is None:
            pad_id = getattr(tokenizer, "eos_token_id", None)
        if pad_id is not None:
            options.setdefault("pad_token_id", pad_id)
        processors = LogitsProcessorList(list(options.pop("logits_processor", None) or []))
        processors.append(self._valid_vocabulary_processor)
        if watermarked:
            processors.append(self.logits_processor)
        encoded = tokenizer(
            prompt, return_tensors="pt", add_special_tokens=True).to(self.config.device)
        with torch.no_grad():
            output = model.generate(**encoded, logits_processor=processors, **options)
        sequences = output.sequences if hasattr(output, "sequences") else output
        if not return_full_text and not getattr(model.config, "is_encoder_decoder", False):
            sequences = sequences[:, encoded["input_ids"].shape[-1]:]
        return tokenizer.batch_decode(sequences, skip_special_tokens=True)[0]

    def generate_watermarked_text(self, prompt: str, *args, return_full_text=True, **kwargs):
        return self._generate(prompt, True, return_full_text=return_full_text, **kwargs)

    def generate_unwatermarked_text(self, prompt: str, *args, return_full_text=True, **kwargs):
        return self._generate(prompt, False, return_full_text=return_full_text, **kwargs)

    def detect_watermark_tokens(self, input_ids, return_dict=True):
        """Detect directly from continuation IDs, avoiding decode/re-encode changes."""
        stats, _ = self.utils.score_sequence(input_ids)
        result = {
            **stats, "is_watermarked": False, "score": None,
            "score_type": "target_fingerprint_margin", "score_threshold": 0.0,
            "recovered_fingerprint": None, "attributed_model": None,
            "target_fingerprint": self.config.fingerprint, "target_match": None,
            "registry_match": None, "status": "insufficient_evidence",
            "partition_id": self.utils.partition_id, "tokenizer_id": self.utils.tokenizer_id,
            "z_threshold": self.config.z_threshold,
        }
        if stats["sufficient_evidence"]:
            threshold = self.config.z_threshold
            recovered = "".join("1" if z > threshold else "0" for z in stats["z_scores"])
            model_id = self._models_by_fingerprint.get(recovered)
            target_match = recovered == self.config.fingerprint
            # Compatibility scalar, NOT a z-score or p-value. At zero margin,
            # use target_match: bit 1 requires > threshold; bit 0 accepts equality.
            margin = min(z - threshold if bit == "1" else threshold - z
                         for bit, z in zip(self.config.fingerprint, stats["z_scores"]))
            result.update(
                recovered_fingerprint=recovered, attributed_model=model_id,
                target_match=target_match, registry_match=model_id is not None,
                is_watermarked=target_match, score=margin,
                status="matched" if model_id is not None else "unattributed")
        return result if return_dict else (result["is_watermarked"], result["score"])

    def detect_watermark(self, text: str, return_dict: bool = True, *args, **kwargs):
        """Analyze continuation text without its prompt; tuple mode matches KGW."""
        ids = self.config.generation_tokenizer(
            text, return_tensors="pt", add_special_tokens=False)["input_ids"][0]
        return self.detect_watermark_tokens(ids, return_dict=return_dict)

    def get_data_for_visualization(self, text: str, *args, **kwargs):
        ids = self.config.generation_tokenizer(
            text, return_tensors="pt", add_special_tokens=False)["input_ids"][0]
        _, flags = self.utils.score_sequence(ids)
        tokens = [self.config.generation_tokenizer.decode([int(i)]) for i in ids]
        # Existing visualizers expect binary highlights; expose color IDs separately.
        active = {i + 1 for i, bit in enumerate(self.config.fingerprint) if bit == "1"}
        highlights = [-1 if flag < 0 else int(flag in active) for flag in flags]
        data = DataForVisualization(tokens, highlights)
        data.color_ids = flags
        return data

    def get_data_for_visualize(self, text: str, *args, **kwargs):
        return self.get_data_for_visualization(text, *args, **kwargs)

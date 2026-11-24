"""Run only this suite: python -B -m unittest discover -s test_code -p test_colorfp.py -v."""
import itertools
import json
import math
import unittest
from types import SimpleNamespace

import torch
from transformers import BatchEncoding, LogitsProcessor

from utils.transformers_config import TransformersConfig
from watermark.auto_config import AutoConfig
from watermark.auto_watermark import AutoWatermark
from watermark.colorfp import ColorFP, ColorFPAttributor, ColorFPConfig


class ToyTokenizer:
    eos_token_id = None

    def __init__(self, size=60, special_ids=(), missing_ids=()):
        self.size = size
        self.all_special_ids = list(special_ids)
        self.missing_ids = set(missing_ids)

    def __len__(self):
        return self.size

    def get_vocab(self):
        return {str(i): i for i in range(self.size) if i not in self.missing_ids}

    def __call__(self, text, return_tensors="pt", add_special_tokens=False):
        ids = [int(word) for word in text.split()]
        return BatchEncoding({
            "input_ids": torch.tensor([ids], dtype=torch.long),
            "attention_mask": torch.ones((1, len(ids)), dtype=torch.long),
        })

    def decode(self, ids, **kwargs):
        return " ".join(str(int(i)) for i in ids)

    def batch_decode(self, rows, **kwargs):
        return [self.decode(row) for row in rows]


class ToyModel:
    config = SimpleNamespace(is_encoder_decoder=False)

    def __init__(self, size):
        self.size = size
        self.calls = []

    def generate(self, input_ids, attention_mask, logits_processor, **kwargs):
        self.calls.append(kwargs.copy())
        scores = torch.zeros((1, self.size))
        for processor in logits_processor:
            scores = processor(input_ids, scores)
        self.last_scores = scores
        new_id = scores.argmax(-1).reshape(1, 1)
        return torch.cat([input_ids, new_id], dim=-1)


def make_watermark(tokenizer=None, model=None, **overrides):
    tokenizer = tokenizer or ToyTokenizer()
    tc = TransformersConfig(model, tokenizer, device="cpu", vocab_size=tokenizer.size)
    return ColorFP(ColorFPConfig(None, tc, **overrides))


def text_for_counts(wm, counts):
    ids = []
    for color, count in enumerate(counts):
        representative = int((wm.utils.token_to_color == color).nonzero()[0, 0])
        ids.extend([representative] * count)
    return " ".join(map(str, ids))


class ColorFPTests(unittest.TestCase):
    def test_factory_and_default_config(self):
        tc = TransformersConfig(None, ToyTokenizer(), device="cpu")
        config = AutoConfig.load("ColorFP", tc)
        self.assertIsInstance(config, ColorFPConfig)
        self.assertIsInstance(AutoWatermark.load("ColorFP", transformers_config=tc), ColorFP)
        self.assertIsInstance(AutoWatermark.load("ColorFP", algorithm_config=config), ColorFP)
        override = AutoConfig.load("ColorFP", tc, fingerprint="011", min_tokens=1)
        self.assertEqual(override.fingerprint, "011")
        self.assertEqual(override.min_tokens, 1)

    def test_partition_reproducible_seeded_and_independent_of_fingerprint(self):
        torch.manual_seed(123)
        state = torch.random.get_rng_state().clone()
        first = make_watermark()
        second = make_watermark(fingerprint="011")
        changed = make_watermark(hash_key=99)
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
        self.assertTrue(torch.equal(first.utils.token_to_color, second.utils.token_to_color))
        self.assertEqual(first.utils.partition_id, second.utils.partition_id)
        self.assertFalse(torch.equal(first.utils.token_to_color, changed.utils.token_to_color))
        self.assertEqual(first.utils.color_sizes, [30, 10, 10, 10])
        self.assertFalse(torch.equal(first.utils.bias, second.utils.bias))

    def test_full_length_z_scores_and_no_target_mask(self):
        wm = make_watermark()
        text = text_for_counts(wm, [8, 20, 20, 12])
        result = wm.detect_watermark(text)
        self.assertEqual(result["num_tokens"], 60)
        self.assertEqual(result["color_counts"], [20, 20, 12])
        for actual, count in zip(result["z_scores"], [20, 20, 12]):
            self.assertAlmostEqual(actual, (count - 10) / math.sqrt(60 * (1/6) * (5/6)))
        self.assertEqual(result["recovered_fingerprint"], "000")
        other_target = make_watermark(fingerprint="011")
        self.assertEqual(other_target.detect_watermark(text)["z_scores"], result["z_scores"])

    def test_three_model_signatures_and_target_semantics(self):
        wm = make_watermark()
        for name, fingerprint in wm.config.fingerprint_registry.items():
            text = text_for_counts(wm, [20] + [40 if bit == "1" else 0 for bit in fingerprint])
            result = wm.detect_watermark(text)
            self.assertEqual(result["attributed_model"], name)
            self.assertEqual(result["recovered_fingerprint"], fingerprint)
            self.assertEqual(result["is_watermarked"], fingerprint == wm.config.fingerprint)
            self.assertEqual(result["score"] > 0, result["is_watermarked"])
            self.assertEqual(wm.detect_watermark(text, return_dict=False),
                             (result["is_watermarked"], result["score"]))

    def test_arbitrary_lengths_and_all_codewords(self):
        for k in (1, 2, 4, 5, 6):
            h = (k + 1) // 2
            words = ["".join("1" if i in active else "0" for i in range(k))
                     for active in itertools.combinations(range(k), h)]
            registry = {f"model_{i}": word for i, word in enumerate(words)}
            wm = make_watermark(ToyTokenizer(120), num_bits=k, num_models=len(registry),
                                fingerprint=words[0], fingerprint_registry=registry)
            for word in words:
                text = text_for_counts(wm, [20] + [200 if b == "1" else 0 for b in word])
                result = wm.detect_watermark(text)
                self.assertEqual(result["recovered_fingerprint"], word)
                self.assertTrue(result["registry_match"])

    def test_invalid_configuration(self):
        bad = [
            {"fingerprint": "100"}, {"fingerprint": "111"}, {"fingerprint": "11x"},
            {"fingerprint": "11100"}, {"num_bits": 0}, {"min_tokens": 0},
            {"min_tokens": True}, {"z_threshold": float("nan")},
            {"temperature_inner": 0}, {"delta": [2, 2]}, {"delta": -1},
            {"delta": float("inf")}, {"hash_key": -1}, {"num_models": 2},
            {"gamma": 0.5}, {"algorithm_name": "KGW"},
            {"fingerprint_registry": {"a": "110", "b": "110"}, "num_models": 2},
        ]
        for overrides in bad:
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                make_watermark(**overrides)
        with self.assertRaises(ValueError):
            make_watermark(ToyTokenizer(5))
        tc = TransformersConfig(None, ToyTokenizer(61), device="cpu", vocab_size=60)
        with self.assertRaises(ValueError):
            ColorFP(None, tc)

    def test_remainders_special_tokens_and_padding(self):
        wm = make_watermark(ToyTokenizer(65, special_ids=[64], missing_ids=[63]))
        self.assertEqual(wm.utils.eligible_vocab_size, 63)
        self.assertEqual(wm.utils.color_sizes, [31, 11, 11, 10])
        self.assertEqual(wm.utils.token_to_color[63:].tolist(), [-1, -1])
        self.assertEqual(wm.utils.gamma, [11/63, 11/63, 10/63])
        text = text_for_counts(wm, [20, 40, 40, 0]) + " 63 64"
        result = wm.detect_watermark(text)
        self.assertEqual(result["num_tokens"], 100)
        self.assertEqual(result["num_ignored_tokens"], 2)
        self.assertAlmostEqual(
            result["z_scores"][0], (40 - 100*11/63)/math.sqrt(100*11/63*(1-11/63)))
        include = make_watermark(ToyTokenizer(61, special_ids=[60]),
                                 exclude_special_tokens=False)
        self.assertEqual(include.utils.eligible_vocab_size, 61)
        self.assertGreaterEqual(int(include.utils.token_to_color[60]), 0)

    def test_empty_short_full_length_and_unattributed(self):
        wm = make_watermark()
        empty = wm.detect_watermark("")
        for text in ("", "1", " ".join(["1"] * 19)):
            result = wm.detect_watermark(text)
            self.assertEqual(set(result), set(empty))
            self.assertEqual(result["status"], "insufficient_evidence")
            self.assertEqual(result["z_scores"], [None] * 3)
            self.assertIsNone(result["target_match"])
            self.assertIsNone(result["score"])
            json.dumps(result, allow_nan=False)
        self.assertEqual(wm.detect_watermark("", False), (False, None))
        self.assertTrue(wm.detect_watermark(" ".join(["1"] * 20))["sufficient_evidence"])
        self.assertEqual(wm.detect_watermark(text_for_counts(wm, [60, 0, 0, 0]))["status"],
                         "unattributed")
        unexpected = wm.detect_watermark(text_for_counts(wm, [0, 40, 40, 40]))
        self.assertEqual(unexpected["recovered_fingerprint"], "111")
        self.assertFalse(unexpected["target_match"])
        self.assertFalse(unexpected["registry_match"])
        single = make_watermark(min_tokens=1)
        self.assertEqual(single.detect_watermark("1")["num_tokens"], 1)
        for ids in ([60], [-1], [0.5], [[1, 2]]):
            with self.assertRaises(ValueError):
                single.utils.score_sequence(ids)

    def test_threshold_equality_and_unregistered_target(self):
        wm = make_watermark(z_threshold=0.0)
        result = wm.detect_watermark(text_for_counts(wm, [10, 20, 20, 10]))
        self.assertEqual(result["z_scores"][2], 0)
        self.assertEqual(result["score"], 0)
        self.assertTrue(result["target_match"])  # Inactive bit accepts equality.
        balanced = wm.detect_watermark(text_for_counts(wm, [30, 10, 10, 10]))
        self.assertEqual(balanced["recovered_fingerprint"], "000")
        self.assertFalse(balanced["target_match"])  # Active bit requires strict >.
        unregistered = make_watermark(fingerprint_registry={}, num_models=0)
        result = unregistered.detect_watermark(text_for_counts(unregistered, [20, 40, 40, 0]))
        self.assertTrue(result["target_match"])
        self.assertFalse(result["registry_match"])
        self.assertEqual(result["status"], "unattributed")

    def test_bias_batch_dtype_and_prefix_independence(self):
        wm = make_watermark(delta=[1.0, 3.0, 2.0])
        for dtype in (torch.float64, torch.float32, torch.float16):
            scores = torch.randn(2, 60, dtype=dtype)
            original = scores.clone()
            result = wm.logits_processor(torch.empty((2, 0), dtype=torch.long), scores)
            other = wm.logits_processor(torch.ones((2, 8), dtype=torch.long), scores)
            expected = torch.zeros(60, dtype=dtype)
            expected[wm.utils.token_to_color == 1] = 1
            expected[wm.utils.token_to_color == 2] = 3
            self.assertTrue(torch.equal(result, scores + expected))
            self.assertTrue(torch.equal(result, other))
            self.assertTrue(torch.equal(scores, original))
        with self.assertRaises(ValueError):
            wm.logits_processor(None, torch.zeros(1, 61))

    def test_sampling_embedding_to_detection(self):
        wm = make_watermark()
        biased = wm.logits_processor(torch.empty((1, 0), dtype=torch.long),
                                     torch.zeros(1, 60))
        rng = torch.Generator(device="cpu").manual_seed(2026)
        ids = torch.multinomial(biased.softmax(-1)[0], 2000, replacement=True, generator=rng)
        result = wm.detect_watermark_tokens(ids)
        self.assertEqual(result["recovered_fingerprint"], "110")
        self.assertEqual(result["attributed_model"], "model_a")
        # A balanced unwatermarked sequence has exactly zero color deviations.
        plain = wm.detect_watermark_tokens(torch.arange(60).repeat(40))
        self.assertEqual(plain["z_scores"], [0.0, 0.0, 0.0])
        self.assertFalse(plain["is_watermarked"])

    def test_visualization_and_excluded_alignment(self):
        wm = make_watermark(ToyTokenizer(61, special_ids=[60]))
        data = wm.get_data_for_visualization("1 2 60")
        self.assertEqual(len(data.decoded_tokens), 3)
        self.assertEqual(len(data.color_ids), 3)
        self.assertEqual(data.highlight_values[-1], -1)
        self.assertTrue(set(data.highlight_values) <= {-1, 0, 1})
        self.assertEqual(wm.get_data_for_visualize("").color_ids, [])

    def test_generation_options_prompt_and_padding_are_symmetric(self):
        tokenizer = ToyTokenizer(61, missing_ids=[60])
        model = ToyModel(61)
        wm = make_watermark(tokenizer, model)

        class PreferPadding(LogitsProcessor):
            def __call__(self, input_ids, scores):
                scores[:, 60] = 100
                return scores

        extra = [PreferPadding()]
        full = wm.generate_watermarked_text("1 2", logits_processor=extra)
        continuation = wm.generate_watermarked_text(
            "1 2", return_full_text=False, logits_processor=extra)
        self.assertEqual(full, "1 2 " + continuation)
        self.assertEqual(len(extra), 1)
        self.assertTrue(torch.isneginf(model.last_scores[0, 60]))
        wm.generate_unwatermarked_text("1 2", logits_processor=extra)
        self.assertTrue(torch.isneginf(model.last_scores[0, 60]))
        self.assertEqual(model.calls[0], model.calls[-1])
        self.assertEqual(model.calls[0]["temperature"], 1.0)
        wm.generate_watermarked_text("1", temperature=0.8)
        self.assertEqual(model.calls[-1]["temperature"], 0.8)
        with self.assertRaises(ValueError):
            wm.generate_watermarked_text("1", do_sample=False)
        with self.assertRaises(ValueError):
            wm.generate_watermarked_text("1", num_return_sequences=2)
        with self.assertRaises(ValueError):
            make_watermark().generate_watermarked_text("1")

    def test_multiple_groups_match_ambiguity_and_partial_evidence(self):
        first = make_watermark(fingerprint_registry={"a": "110"}, num_models=1)
        second = make_watermark(fingerprint_registry={"b": "110"}, num_models=1)
        text = text_for_counts(first, [20, 40, 40, 0])
        result = ColorFPAttributor({"one": first, "two": second}).detect_watermark(text)
        self.assertEqual(result["status"], "ambiguous")
        self.assertIsNone(result["attributed_model"])
        unique = ColorFPAttributor({"one": first}).detect_watermark(text)
        self.assertEqual(unique["attributed_model"], "a")
        self.assertEqual(ColorFPAttributor({"one": first}).detect_watermark("")["status"],
                         "insufficient_evidence")
        partial = make_watermark(fingerprint_registry={"c": "101"}, num_models=1,
                                 min_tokens=200)
        result = ColorFPAttributor({"one": first, "partial": partial}).detect_watermark(text)
        self.assertEqual(result["status"], "insufficient_evidence")
        self.assertEqual(len(result["matches"]), 1)
        with self.assertRaises(ValueError):
            ColorFPAttributor({"one": first, "duplicate": first})
        other_tokenizer = make_watermark(
            ToyTokenizer(70), fingerprint_registry={"d": "110"}, num_models=1)
        combined = ColorFPAttributor({"one": first, "other": other_tokenizer})
        group_results = combined.detect_watermark(text)["group_results"]
        self.assertNotEqual(group_results["one"]["tokenizer_id"],
                            group_results["other"]["tokenizer_id"])

    def test_real_transformers_generation_without_download(self):
        from transformers import GPT2Config, GPT2LMHeadModel
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(2026)
            model = GPT2LMHeadModel(GPT2Config(
                vocab_size=60, n_positions=32, n_embd=16, n_layer=1, n_head=2,
                bos_token_id=None, eos_token_id=None, pad_token_id=None)).eval()
        wm = make_watermark(model=model)
        text = wm.generate_watermarked_text(
            "1 2", return_full_text=False, max_new_tokens=4, top_k=0,
            return_dict_in_generate=True)
        self.assertEqual(len(text.split()), 4)
        plain = wm.generate_unwatermarked_text(
            "1 2", return_full_text=False, max_new_tokens=4, top_k=0)
        self.assertEqual(len(plain.split()), 4)

    def test_real_encoder_decoder_generation(self):
        from transformers import T5Config, T5ForConditionalGeneration
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(2026)
            model = T5ForConditionalGeneration(T5Config(
                vocab_size=60, d_model=16, d_ff=32, num_layers=1,
                num_decoder_layers=1, num_heads=2, d_kv=8,
                decoder_start_token_id=0, pad_token_id=0, eos_token_id=None)).eval()
        wm = make_watermark(model=model)
        # Encoder prompt length must not be sliced from a decoder's output.
        text = wm.generate_watermarked_text(
            "1 2", return_full_text=False, max_new_tokens=4, top_k=0)
        self.assertEqual(len(text.split()), 5)  # Toy tokenizer retains decoder start.

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is unavailable")
    def test_cpu_cuda_share_partition_and_scores(self):
        # is_available() only checks driver access, not kernel architecture support.
        try:
            torch.ones(1, device="cuda").sum().item()
            torch.cuda.synchronize()
        except RuntimeError as exc:
            if ("no kernel image is available" in str(exc)
                    or "invalid device function" in str(exc)):
                self.skipTest("Installed PyTorch has no kernels for this GPU architecture")
            raise
        wm = make_watermark()
        ids = torch.tensor([0, 1, 2] * 30)
        self.assertEqual(wm.detect_watermark_tokens(ids),
                         wm.detect_watermark_tokens(ids.cuda()))
        scores = torch.zeros(2, 60, device="cuda")
        result = wm.logits_processor(ids.cuda().repeat(2, 1), scores)
        self.assertTrue(torch.equal(result.cpu(), wm.utils.bias.float().expand(2, -1)))


if __name__ == "__main__":
    unittest.main()

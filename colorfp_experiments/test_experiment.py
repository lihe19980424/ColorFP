import json
from pathlib import Path
import tempfile
import unittest

from .data import LABELS, assign_prompts, filter_reason, load_groups
from .metrics import calibrate, classification_metrics, predict


class ExperimentTests(unittest.TestCase):
    def test_group_integrity_and_shared_prefix(self):
        with tempfile.TemporaryDirectory() as directory:
            for split in ("train", "val", "test"):
                rows = [{"label": label, "source": "ELI5", "text": "one  two\nthree four"}
                        for label in LABELS]
                Path(directory, split + ".jsonl").write_text(
                    "\n".join(json.dumps(row) for row in rows) + "\n")
            groups = assign_prompts(load_groups(directory), "prefix", prefix_words=3)
            self.assertEqual(groups["test"][0]["prompt"], "one  two\nthree")
            self.assertEqual(groups["test"][0]["group_id"], "test:0000")
            self.assertEqual(len(groups["test"]), 1)
            rows[1]["source"] = "BBC-News"
            Path(directory, "test.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
            with self.assertRaises(ValueError):
                load_groups(directory)

    def test_original_prompts_required_and_unresolved_rejected(self):
        with self.assertRaises(ValueError):
            assign_prompts({}, "unresolved")
        with self.assertRaises(ValueError):
            assign_prompts({}, "original")
        groups = {"test": [{"group_id": "test:0000", "human_text": "Original answer"}]}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory, "prompts.jsonl")
            path.write_text(json.dumps({"group_id": "test:0000", "prompt": "Original question?"}))
            actual = assign_prompts(groups, "original", original_path=path)
            self.assertEqual(actual["test"][0]["prompt"], "Original question?")

    def test_filters_do_not_drop_short_or_low_signal_text(self):
        self.assertIsNone(filter_reason(""))
        self.assertIsNone(filter_reason("Short answer."))
        self.assertIsNone(filter_reason("He said I cannot help, then walked away."))
        self.assertEqual(filter_reason("I cannot help with that request."), "refusal")
        self.assertIsNone(filter_reason("word " * 350))
        self.assertEqual(filter_reason("word " * 351), "over_word_limit")

    def test_abstention_counts_as_false_negative(self):
        metrics = classification_metrics(["A", "B"], ["A", "__ambiguous__"], ["A", "B"])
        self.assertEqual(metrics["macro_f1"], 0.5)
        self.assertEqual(metrics["classes"]["B"]["fn"], 1)
        self.assertEqual(metrics["coverage"], 0.5)

    def test_misclassification_counts_both_fp_and_fn(self):
        metrics = classification_metrics(["A", "A", "B"], ["A", "B", "B"], ["A", "B"])
        self.assertAlmostEqual(metrics["classes"]["A"]["f1"], 2/3)
        self.assertAlmostEqual(metrics["classes"]["B"]["f1"], 2/3)
        self.assertEqual(metrics["classes"]["A"]["fn"], 1)
        self.assertEqual(metrics["classes"]["B"]["fp"], 1)

    def test_multiple_candidates_and_threshold_boundary(self):
        targets = {"A": "110", "B": "101"}
        scores = {"A": {"sufficient_evidence": True, "z_scores": [5, 5, 4]},
                  "B": {"sufficient_evidence": True, "z_scores": [1, 1, 1]}}
        self.assertEqual(predict(scores, targets, 4), "A")
        scores["B"]["z_scores"] = [5, 1, 5]
        self.assertEqual(predict(scores, targets, 4), "__ambiguous__")
        scores["B"]["sufficient_evidence"] = False
        self.assertEqual(predict(scores, targets, 4), "__insufficient_evidence__")

    def test_threshold_calibration_uses_validation(self):
        targets = {"A": "110", "B": "101"}
        records = [
            {"model_id": "A", "scores": {
                "A": {"sufficient_evidence": True, "z_scores": [3, 3, 0]},
                "B": {"sufficient_evidence": True, "z_scores": [0, 0, 0]}}},
            {"model_id": "B", "scores": {
                "A": {"sufficient_evidence": True, "z_scores": [0, 0, 0]},
                "B": {"sufficient_evidence": True, "z_scores": [3, 0, 3]}}},
        ]
        threshold, curve = calibrate(records, targets, [1, 2, 4])
        self.assertEqual(threshold, 2)
        self.assertEqual(curve[-1]["macro_f1"], 0)


if __name__ == "__main__":
    unittest.main()

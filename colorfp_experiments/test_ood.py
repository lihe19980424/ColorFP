import copy
import unittest

from .ood import calibrate_direction, map_groups, relative_change, subset


class OODTests(unittest.TestCase):
    def test_mapping_requires_full_group_identity_and_domain(self):
        parent = [{"group_id": "val:0020", "source": "ELI5", "source_rows_sha256": "full-block"}]
        official = [{"group_id": "val:0000", "source": "ELI5", "source_rows_sha256": "full-block"}]
        self.assertEqual(map_groups(official, parent, ["ELI5"])[0]["parent_group_id"], "val:0020")
        with self.assertRaises(ValueError):
            map_groups(official, parent, ["IELTS"])
        official[0]["source_rows_sha256"] = "same-human-but-different-block"
        with self.assertRaises(ValueError):
            map_groups(official, parent, ["ELI5"])

    def test_duplicate_mapping_is_not_silently_collapsed(self):
        group = {"group_id": "val:0000", "source": "ELI5", "source_rows_sha256": "x"}
        with self.assertRaises(ValueError):
            map_groups([group, group], [group], ["ELI5"])
        with self.assertRaises(ValueError):
            map_groups([group], [group, group], ["ELI5"])

    def test_target_validation_cannot_change_source_threshold(self):
        labels = {"A": "110", "B": "101"}
        source = [
            {"group_id": "val:0000", "model_id": name, "source": "ELI5", "scores": {
                "A": {"sufficient_evidence": True, "z_scores": [3, 3, 0] if name == "A" else [0, 0, 0]},
                "B": {"sufficient_evidence": True, "z_scores": [3, 0, 3] if name == "B" else [0, 0, 0]}}}
            for name in labels]
        target = copy.deepcopy(source)
        for row in target:
            row.update(group_id="val:0001", source="IELTS")
            for score in row["scores"].values():
                score["z_scores"] = [8, 8, 8]
        mapping = [{"parent_group_id": "val:0000", "source": "ELI5"}]
        before = calibrate_direction(source, mapping, labels, [1, 2, 4])
        after = calibrate_direction(target + source, mapping, labels, [1, 2, 4])
        self.assertEqual(before, after)
        self.assertEqual(before["threshold"], 2)
        self.assertEqual(before["num_samples"], 2)

    def test_partial_groups_and_wrong_sources_are_rejected(self):
        mapping = [{"parent_group_id": "test:0000", "source": "ELI5"}]
        row = {"group_id": "test:0000", "model_id": "A", "source": "ELI5"}
        with self.assertRaises(ValueError):
            subset([row], mapping, ["A", "B"])
        with self.assertRaises(ValueError):
            subset([{**row, "source": "IELTS"}], mapping, ["A"])

    def test_relative_change_is_relative_not_percentage_points(self):
        self.assertAlmostEqual(relative_change(0.72, 0.8), -10)
        self.assertAlmostEqual(relative_change(0.88, 0.8), 10)
        self.assertEqual(relative_change(0.8, 0.8), 0)
        self.assertIsNone(relative_change(0.8, 0))


if __name__ == "__main__":
    unittest.main()

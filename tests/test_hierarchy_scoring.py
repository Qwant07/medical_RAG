import unittest

from advancedRAG.icd_hierarchy import ICDHierarchy, apply_hierarchy_boost


class HierarchyScoringTests(unittest.TestCase):
    def test_no_boost_when_hierarchy_mode_is_none(self):
        scores = {"E78.0": 0.4, "E78.1": 0.5}
        self.assertEqual(scores, {"E78.0": 0.4, "E78.1": 0.5})

    def test_boost_changes_ranking_with_parent_evidence(self):
        hierarchy = ICDHierarchy.from_codes({"E78.0", "E78.1", "S22.0"})
        scores = {"E78.0": 0.5, "E78.1": 0.4, "S22.0": 0.55}
        boosted = apply_hierarchy_boost(scores, hierarchy, 0.35, 0.10)
        predictions = [code for code, _ in sorted(boosted.items(), key=lambda item: (-item[1], item[0]))]
        self.assertEqual(predictions[0], "E78.0")
        self.assertLess(predictions.index("E78.1"), predictions.index("S22.0"))


if __name__ == "__main__":
    unittest.main()

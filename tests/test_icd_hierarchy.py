import unittest

from advancedRAG.icd_hierarchy import (
    ICDHierarchy,
    apply_hierarchy_boost,
    best_hierarchical_relevance,
    normalize_icd_code,
)


class ICDHierarchyTests(unittest.TestCase):
    def setUp(self):
        self.hierarchy = ICDHierarchy.from_codes({"E78", "E78.0", "E78.1", "S22.0", "J20.9"})

    def test_normalize_icd_code_adds_decimal_for_mimic_codes(self):
        self.assertEqual(normalize_icd_code("E780"), "E78.0")
        self.assertEqual(normalize_icd_code("s220"), "S22.0")
        self.assertEqual(normalize_icd_code("J20.9"), "J20.9")

    def test_relations_identify_exact_parent_chapter_and_unrelated(self):
        self.assertEqual(self.hierarchy.relation("E78.0", "E780"), "exact")
        self.assertEqual(self.hierarchy.relation("E78.0", "E78.1"), "parent")
        self.assertEqual(self.hierarchy.relation("E78.0", "E11.9"), "chapter")
        self.assertEqual(self.hierarchy.relation("E78.0", "S22.0"), "unrelated")

    def test_best_relevance_reports_near_miss_distance(self):
        score, relation, distance = best_hierarchical_relevance(
            prediction="E78.1",
            targets=["E78.0"],
            hierarchy=self.hierarchy,
            parent_weight=0.35,
            chapter_weight=0.10,
        )
        self.assertEqual(score, 0.35)
        self.assertEqual(relation, "parent")
        self.assertEqual(distance, 1)

    def test_hierarchy_boost_preserves_exact_lead_and_lifts_sibling(self):
        scores = {
            "E78.0": 1.0,
            "E78.1": 0.6,
            "S22.0": 0.65,
        }
        boosted = apply_hierarchy_boost(scores, self.hierarchy, parent_weight=0.35, chapter_weight=0.10)
        ranked = sorted(boosted.items(), key=lambda item: (-item[1], item[0]))
        self.assertEqual(ranked[0][0], "E78.0")
        self.assertGreater(boosted["E78.1"], boosted["S22.0"])


if __name__ == "__main__":
    unittest.main()

"""Tests of eval_join.py (the gold standard of the join) on a tiny made-up data set."""
import unittest

import eval_join as ej


def plant(name, match, title=""):
    return {"latin_name": name, "wiki_match": match, "wiki_title": title or name, "wiki_taxon": "", "wiki_lead": "x"}


PLANTS = ([plant(f"A{i}", "taxobox") for i in range(8)] + [plant(f"B{i}", "redirect") for i in range(2)] +
          [plant(f"C{i}", "") for i in range(4)])


class SampleTests(unittest.TestCase):
    def test_sample_is_stratified_and_repeatable(self):
        gold1, missing1 = ej.make_sample(PLANTS, per_type={"taxobox": 3, "redirect": 5}, missing_count=2)
        gold2, missing2 = ej.make_sample(PLANTS, per_type={"taxobox": 3, "redirect": 5}, missing_count=2)
        self.assertEqual(gold1, gold2)
        self.assertEqual(missing1, missing2)
        self.assertEqual(sum(1 for r in gold1 if r["wiki_match"] == "taxobox"), 3)
        self.assertEqual(sum(1 for r in gold1 if r["wiki_match"] == "redirect"), 2)   # the whole small stratum
        self.assertEqual(len(missing1), 2)

    def test_wilson_interval(self):
        low, high = ej.wilson(20, 20)
        self.assertGreater(low, 0.8)
        self.assertEqual(high, 1.0)
        self.assertEqual(ej.wilson(0, 0), (0.0, 0.0))
        low, high = ej.wilson(5, 10)
        self.assertLess(low, 0.5)
        self.assertGreater(high, 0.5)


class EstimateTests(unittest.TestCase):
    def test_weighting_and_unsure_counts_as_wrong(self):
        gold = ([{"wiki_match": "taxobox", "correct": "y"}] * 4 +
                [{"wiki_match": "redirect", "correct": "y"}, {"wiki_match": "redirect", "correct": "?"}])
        result = ej.estimate(PLANTS, gold, [])
        by_type = {t["match"]: t for t in result["types"]}
        self.assertAlmostEqual(by_type["taxobox"]["precision"], 1.0)
        self.assertAlmostEqual(by_type["redirect"]["precision"], 0.5)
        self.assertEqual(by_type["redirect"]["unsure"], 1)
        # 8 taxobox pairs at 100 % and 2 redirect pairs at 50 %: (8 + 1) / 10
        self.assertAlmostEqual(result["precision"], 0.9)
        self.assertEqual(result["joined"], 10)
        self.assertEqual(result["unjoined"], 4)

    def test_recall_estimate(self):
        gold = [{"wiki_match": "taxobox", "correct": "y"}, {"wiki_match": "redirect", "correct": "y"}]
        missing = [{"has_article": "y"}, {"has_article": "n"}]      # half of the 4 unjoined have an article
        result = ej.estimate(PLANTS, gold, missing)
        self.assertAlmostEqual(result["missing"]["share"], 0.5)
        self.assertAlmostEqual(result["recall"], 10 / (10 + 2))

    def test_unjudged_rows_are_ignored(self):
        result = ej.estimate(PLANTS, [{"wiki_match": "taxobox", "correct": ""}], [{"has_article": ""}])
        self.assertEqual(result["types"][0]["checked"], 0)
        self.assertEqual(result["missing"]["checked"], 0)
        self.assertIsNone(result["recall"])


if __name__ == "__main__":
    unittest.main()

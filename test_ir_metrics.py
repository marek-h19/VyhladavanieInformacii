"""Tests of ir_metrics.py: the worked examples of the lecture "Hodnotenie uspesnosti" are reproduced."""
import unittest

import ir_metrics as m


def flags(positions, length):
    return [rank in positions for rank in range(1, length + 1)]


# slide 14: 20 returned documents, 5 relevant at ranks 1, 3, 6, 10, 20
SYSTEM_1 = flags({1, 3, 6, 10, 20}, 20)
# slide 18: 15 returned documents, 3 relevant (r = 3) at ranks 1, 3, 15
SYSTEM_2 = flags({1, 3, 15}, 15)


class LectureExamples(unittest.TestCase):
    def test_travel_agency_example(self):          # slide 10: D = 100, R = 10, returned 15, 6 relevant
        precision, recall, score = m.set_measures([True] * 6 + [False] * 9, 10)
        self.assertAlmostEqual(precision, 0.4)
        self.assertAlmostEqual(recall, 0.6)
        self.assertAlmostEqual(score, 2 * 0.4 * 0.6 / 1.0)

    def test_precision_and_recall_at_k(self):      # slide 14
        self.assertAlmostEqual(m.precision_at(SYSTEM_1, 3), 2 / 3)
        self.assertAlmostEqual(m.recall_at(SYSTEM_1, 3, 5), 0.4)
        self.assertAlmostEqual(m.precision_at(SYSTEM_1, 20), 0.25)
        self.assertAlmostEqual(m.recall_at(SYSTEM_1, 20, 5), 1.0)

    def test_average_precision(self):              # slide 24: 0.564 and 0.623
        self.assertAlmostEqual(m.average_precision(SYSTEM_1, 5), (1 + 2 / 3 + 0.5 + 0.4 + 0.25) / 5)
        self.assertAlmostEqual(m.average_precision(SYSTEM_1, 5), 0.564, delta=0.002)   # the lecture rounds P to 2 places
        self.assertAlmostEqual(m.average_precision(SYSTEM_2, 3), 0.623, delta=0.002)

    def test_map(self):                            # slide 24: MAP = 0.594
        value = m.mean([m.average_precision(SYSTEM_1, 5), m.average_precision(SYSTEM_2, 3)])
        self.assertAlmostEqual(value, 0.594, delta=0.002)

    def test_interpolated_precision(self):         # slides 19 and 22
        expected_1 = [1, 1, 1, 2 / 3, 2 / 3, 0.5, 0.5, 0.4, 0.4, 0.25, 0.25]
        expected_2 = [1, 1, 1, 1, 2 / 3, 2 / 3, 2 / 3, 0.2, 0.2, 0.2, 0.2]
        for got, want in zip(m.interpolated_precision(SYSTEM_1, 5), expected_1):
            self.assertAlmostEqual(got, want)
        for got, want in zip(m.interpolated_precision(SYSTEM_2, 3), expected_2):
            self.assertAlmostEqual(got, want)

    def test_eleven_point_average(self):           # slide 24: P11 = 0.611
        value = m.mean([m.eleven_point_average(SYSTEM_1, 5), m.eleven_point_average(SYSTEM_2, 3)])
        self.assertAlmostEqual(value, 0.611, delta=0.002)


class EdgeCases(unittest.TestCase):
    def test_unreturned_relevant_documents_count_as_zero(self):
        self.assertAlmostEqual(m.average_precision([True, False], 4), 0.25)

    def test_level_not_reached_is_zero(self):
        values = m.interpolated_precision([True, False, False], 4)    # recall reaches 0.25 only
        self.assertEqual(values[3:], [0.0] * 8)
        self.assertEqual(values[:3], [1.0, 1.0, 1.0])

    def test_short_list_denominator(self):
        # 10 results, all relevant, but 259 relevant documents exist: AP@10 with min(r, 10) is 1
        self.assertAlmostEqual(m.average_precision([True] * 10, 259, cutoff=10, denominator=10), 1.0)
        self.assertAlmostEqual(m.average_precision([True] * 10, 259, cutoff=10), 10 / 259)

    def test_empty_and_zero(self):
        self.assertEqual(m.set_measures([], 5), (0.0, 0.0, 0.0))
        self.assertEqual(m.average_precision([], 0), 0.0)
        self.assertEqual(m.f1(0.0, 0.0), 0.0)


if __name__ == "__main__":
    unittest.main()

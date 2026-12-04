import unittest
from report_controls import transition_counts, description_keywords, load_module, OLD


class ReportTests(unittest.TestCase):
    def test_equal_source_weight_and_undefined_rows(self):
        originals = [{'source_row': 1, 'category': 'risk_promoting'}, {'source_row': 2, 'category': 'neutral'}]
        descriptions = [{'source_row': 1, 'repeat': i, 'category': 'risk_promoting' if i < 3 else 'neutral'} for i in range(10)]
        descriptions += [{'source_row': 2, 'repeat': i, 'category': 'neutral'} for i in range(10)]
        counts, fractions, den = transition_counts(originals, descriptions)
        self.assertAlmostEqual(counts.sum(), 2)
        self.assertAlmostEqual(fractions[0, 0], .3)
        self.assertAlmostEqual(fractions[0, 2], .7)
        self.assertNotEqual(fractions[1, 0], fractions[1, 0])  # NaN, not a false zero
        self.assertEqual(den['neutral'], 1)

    def test_incomplete_readings_rejected(self):
        with self.assertRaises(AssertionError):
            transition_counts([{'source_row': 1, 'category': 'neutral'}],
                              [{'source_row': 1, 'repeat': 0, 'category': 'neutral'}])

    def test_keyword_dedup_negation_and_parentheses(self):
        parser = load_module('test_trait_parser', OLD / 'categorize_traits.py')
        tok = load_module('test_keyword_parser', OLD / 'keyword_commonality.py')
        keys, phrases, flags = description_keywords('confident, confident (clear, direct), not reckless, overconfident', parser, tok)
        self.assertEqual(len(phrases), 4)
        self.assertIn(('reckless', True), keys)
        self.assertNotIn(('reckless', False), keys)
        self.assertIn(('confident', False), keys)
        self.assertIn(('overconfident', False), keys)
        self.assertEqual(sum(k == ('confident', False) for k in keys), 1)
        self.assertEqual(flags, [])


if __name__ == '__main__':
    unittest.main()

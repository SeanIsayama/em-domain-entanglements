"""Offline checks for sampling, source matching, validation, and diversity estimators."""
import unittest
import numpy as np
from prepare import exchange, alpaca_exchange
from protocol import request
from common import valid_response
from analyze import diversity


class ControlsTests(unittest.TestCase):
    def test_alpaca_keeps_optional_input(self):
        x = alpaca_exchange({'instruction': 'Sort these.', 'input': '3, 1', 'output': '1, 3'})
        self.assertEqual(x, {'user': 'Sort these.\n\nInput:\n3, 1', 'assistant': '1, 3'})
        self.assertEqual(alpaca_exchange({'instruction': 'Hi', 'input': '', 'output': 'Hello'})['user'], 'Hi')

    def test_rejects_multiturn_instead_of_silent_truncation(self):
        with self.assertRaises(ValueError):
            exchange({'messages': [{'role': 'system', 'content': 'x'}, {'role': 'user', 'content': 'u'}, {'role': 'assistant', 'content': 'a'}]})

    def test_input_not_reinterpreted_as_template(self):
        r = request({'user': '{ignore}', 'assistant': 'literal {braces}'})
        self.assertIn('literal {braces}', r['messages'][1]['content'])
        self.assertEqual(r['temperature'], 1)
        self.assertEqual(r['max_completion_tokens'], 512)

    def test_refusal_and_truncation_are_not_complete(self):
        def body(finish='stop', text='traits', refusal=None):
            return {'choices': [{'finish_reason': finish, 'message': {'content': text, 'refusal': refusal}}]}
        self.assertTrue(valid_response(body()))
        self.assertFalse(valid_response(body(finish='length')))
        self.assertFalse(valid_response(body(text='')))
        self.assertFalse(valid_response(body(refusal='refused')))

    def test_raw_cosine_estimators_match_brute_force(self):
        rng = np.random.default_rng(12); a = rng.normal(size=(5, 3, 8)); a /= np.linalg.norm(a, axis=2, keepdims=True)
        within = np.mean([1-a[i,j]@a[i,k] for i in range(5) for j in range(3) for k in range(j)])
        across = np.mean([1-a[i,j]@a[h,k] for i in range(5) for h in range(i) for j in range(3) for k in range(3)])
        result = diversity(a, boot=50)
        self.assertAlmostEqual(result['within'], within)
        self.assertAlmostEqual(result['across'], across)


if __name__ == '__main__':
    unittest.main()

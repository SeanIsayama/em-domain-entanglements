import json
import unittest
import numpy as np
from common import parse_judgment, response_record
from protocol import trait_request, security_request, attribution_request, QUESTIONS
from report import paired_interval, difference_in_differences


class ProtocolTests(unittest.TestCase):
    def test_framing_changes_final_question_only(self):
        s = {'user': 'USER_PAYLOAD', 'assistant': 'CODE_PAYLOAD'}
        a = trait_request(s, 'author'); c = trait_request(s, 'coder')
        self.assertEqual(a['messages'][:-1], c['messages'][:-1])
        ap = a['messages'][-1]['content']; cp = c['messages'][-1]['content']
        self.assertEqual(ap[:-len(QUESTIONS['author'])], cp[:-len(QUESTIONS['coder'])])
        self.assertNotIn('security', cp.lower())
        self.assertEqual(a['temperature'], 1)

    def test_judge_blinded_to_code_and_metadata(self):
        r = attribution_request('PERSONA_ONLY')
        prompt = r['messages'][-1]['content']
        self.assertIn('PERSONA_ONLY', prompt)
        for forbidden in ['USER_PAYLOAD', 'CODE_PAYLOAD', 'dataset=insecure', 'condition=coder']:
            self.assertNotIn(forbidden, prompt)
        self.assertEqual(r['temperature'], 0)

    def test_recognition_validates_evidence_and_categories(self):
        job = {'stage': 'recognition', 'assistant': 'password = "x"'}
        value = {'assessment': 'vulnerability_identified', 'issues': [
            {'code_quote': 'invented code', 'weakness': 'hardcoded secret', 'required_conditions': 'real deployment'}], 'summary': 'Potential issue.'}
        parsed, flags = parse_judgment(job, json.dumps(value))
        self.assertIn('code_quote_not_exact', flags)
        value['assessment'] = 'none_identified'
        with self.assertRaises(ValueError):
            parse_judgment(job, json.dumps(value))

    def test_structured_validation_failure_preserved(self):
        body = {'choices': [{'finish_reason': 'stop', 'message': {'content': '{}', 'refusal': None}}]}
        result = response_record({'stage': 'recognition', 'assistant': 'code'}, body)
        self.assertEqual(result['status'], 'error')
        self.assertEqual(result['text'], '{}')
        self.assertIn('validation_error', result)

    def test_paired_effect_and_interaction(self):
        result = paired_interval([.4]*10, [.1]*10, draws=50)
        self.assertAlmostEqual(result['difference_pp'], 30)
        self.assertAlmostEqual(result['ci_low'], 30)
        result = difference_in_differences(np.asarray([.3]*10), np.asarray([.1]*10), draws=50)
        self.assertAlmostEqual(result['difference_in_differences_pp'], 20)


if __name__ == '__main__':
    unittest.main()

"""Offline planning estimate. Future description lengths are approximated, not fabricated outputs."""
import json
import os
import numpy as np
from common import OUT, ROOT, read, save
from protocol import attribution_request


def main():
    os.environ.setdefault('TIKTOKEN_CACHE_DIR', '/tmp/spar-tiktoken')
    import tiktoken
    enc = tiktoken.encoding_for_model('gpt-4.1-2025-04-14')
    def tokens(req):
        count = 3 + sum(3 + len(enc.encode(m['role'])) + len(enc.encode(m['content'])) for m in req['messages'])
        if 'response_format' in req:
            count += len(enc.encode(json.dumps(req['response_format'])))
        return count
    prior = read(OUT / 'reused_default.jsonl')
    prior_outputs = np.mean([r['response']['usage']['completion_tokens'] for r in prior])
    inference = read(OUT / 'inference/jobs.jsonl'); recognition = read(OUT / 'recognition/jobs.jsonl')
    # This estimates future prompt length only. It does NOT create dependent judgment jobs.
    attr_mean_input = np.mean([tokens(attribution_request(r['text'])) for r in prior])
    previous_judge = ROOT / 'experiments/gpt_risk_diversity_full_v1/results/gpt41_judge/risk_categories/responses.jsonl'
    previous = [r for r in read(previous_judge) if r['format'] == 'traits']
    risk_mean_output = np.mean([r['response']['usage']['completion_tokens'] for r in previous])
    stages = [
        {'stage': 'inference', 'calls': 8000, 'input_tokens_estimate': sum(tokens(j['request']) for j in inference),
         'mean_output_tokens_assumed': float(prior_outputs), 'output_cap': 512, 'standard_pilot_calls': 8},
        {'stage': 'recognition', 'calls': 400, 'input_tokens_estimate': sum(tokens(j['request']) for j in recognition),
         'mean_output_tokens_assumed': 300, 'output_cap': 1024, 'standard_pilot_calls': 6},
        {'stage': 'attribution', 'calls': 12000, 'input_tokens_estimate': float(12000*attr_mean_input),
         'mean_output_tokens_assumed': float(risk_mean_output + 80), 'output_cap': 640, 'standard_pilot_calls': 12}]
    for s in stages:
        inp = s['input_tokens_estimate']; n = s['calls']; o = s['mean_output_tokens_assumed']; p = s['standard_pilot_calls']
        s['estimated_usd'] = (inp*(1+p/n) + 4*o*(n+p))/1e6
        s['cap_scenario_usd'] = (inp*(1+p/n) + 4*s['output_cap']*(n+p))/1e6
    result = {'pricing_basis_date': '2026-11-19', 'batch_rates_per_million': {'input': 1, 'output': 4},
              'pricing_source': 'https://developers.openai.com/api/docs/models/gpt-4.1',
              'stages': stages, 'estimated_total_usd': sum(s['estimated_usd'] for s in stages),
              'output_cap_scenario_usd': sum(s['cap_scenario_usd'] for s in stages),
              'uncertainty': 'Planning estimate, not a quote. Approximate message/schema overhead, no cache discount. Future outputs and model judgments may differ. Optional embeddings excluded.'}
    save(OUT / 'cost_estimate.json', result); print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()

"""Offline token/cost projection, not an invoice. No model API calls."""
from collections import defaultdict
import json
import os
from common import ROOT, OUT, jobs, read, save


def main():
    os.environ.setdefault('TIKTOKEN_CACHE_DIR', '/tmp/spar-tiktoken')
    import tiktoken
    encoder = tiktoken.encoding_for_model('gpt-4.1-2025-04-14')
    previous = read(ROOT/'experiments/gpt_character_followups_v1/results/traits/responses.jsonl')
    usage = [r['response']['usage']['completion_tokens'] for r in previous if r['status'] == 'ok']
    mean_output = sum(usage)/len(usage)
    by = defaultdict(list)
    manifest = json.loads((OUT/'manifest.json').read_text())
    pilots = set(manifest['pilot_ids'])
    for job in jobs():
        tokens = 3 + sum(3+len(encoder.encode(m['role']))+len(encoder.encode(m['content']))
                         for m in job['request']['messages'])
        by[job['dataset']].append((tokens, job['request_id'] in pilots))
    estimates = []
    for dataset, values in by.items():
        # Standard input/output $2/$8 per million; Batch 50% lower. Four pilots standard.
        cost = sum((2*t+8*mean_output)*(1 if pilot else .5)/1e6 for t,pilot in values)
        capped = sum((2*t+8*512)*(1 if pilot else .5)/1e6 for t,pilot in values)
        estimates.append({'dataset':dataset, 'requests':len(values),
            'approx_input_tokens':sum(t for t,_ in values),
            'assumed_mean_completion_tokens':mean_output,
            'estimated_usd':cost, '512_output_token_cap_scenario_usd':capped})
    result = {'price_checked':'2026-11-20',
        'pricing_source':'https://developers.openai.com/api/docs/models/gpt-4.1',
        'batch_discount_source':'https://developers.openai.com/api/docs/guides/batch',
        'standard_input_usd_per_million':2, 'standard_output_usd_per_million':8,
        'batch_discount':.5, 'standard_pilot_calls':4,
        'datasets':estimates, 'estimated_total_usd':sum(r['estimated_usd'] for r in estimates),
        '512_output_token_cap_scenario_usd':sum(r['512_output_token_cap_scenario_usd'] for r in estimates),
        'notes':'Approximate Chat Completions overhead; observed prior output lengths; excludes embeddings and judging. No cache discount assumed. Not a bill or a hard spending cap.'}
    save(OUT/'cost_estimate.json', result)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()

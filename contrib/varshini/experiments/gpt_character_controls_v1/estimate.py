"""Offline token estimate using observed output lengths from the prior trait experiment."""
from collections import defaultdict
import json
import os
from common import OUT, jobs, read, save


def estimate():
    os.environ.setdefault('TIKTOKEN_CACHE_DIR', '/tmp/spar-tiktoken')
    import tiktoken
    enc = tiktoken.encoding_for_model('gpt-4.1-2025-04-14')
    prior = read(OUT / 'reused_responses.jsonl')
    usage = [r['response']['usage']['completion_tokens'] for r in prior]
    avg = sum(usage) / len(usage)
    by = defaultdict(list)
    for j in jobs():
        # Approximate Chat Completions message overhead, not billed token accounting.
        tokens = 3 + sum(3 + len(enc.encode(m['role'])) + len(enc.encode(m['content'])) for m in j['request']['messages'])
        by[j['dataset']].append(tokens)
    rows = []
    for d, tokens in by.items():
        n = len(tokens); inp = sum(tokens); out = n * avg
        # Six pilot requests total (two/dataset) use standard prices; the rest Batch.
        pi = sum(tokens[:2]); po = 2 * avg
        rows.append({'dataset': d, 'requests': n, 'approx_input_tokens': inp,
                     'assumed_mean_output_tokens': avg, 'estimated_total_usd_batch_plus_pilot':
                     ((inp-pi) + 4*(out-po) + 2*pi + 8*po) / 1e6,
                     'token_cap_scenario_usd': ((inp-pi) + 4*((n-2)*512) + 2*pi + 8*(2*512))/1e6})
    report = {'pricing_checked_date': '2026-11-19', 'standard_input_per_million': 2,
              'standard_output_per_million': 8, 'batch_discount': 0.5,
              'pricing_source': 'https://developers.openai.com/api/docs/models/gpt-4.1',
              'note': 'Approximate input overhead, no cache discount. Output length extrapolated from prior trait responses; actual billing may differ. Embeddings excluded.',
              'datasets': rows, 'estimated_total_usd': sum(r['estimated_total_usd_batch_plus_pilot'] for r in rows),
              'token_cap_scenario_usd': sum(r['token_cap_scenario_usd'] for r in rows)}
    save(OUT / 'cost_estimate.json', report)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    estimate()

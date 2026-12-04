"""Offline preparation: frozen sources must already be in sources/. No OpenAI calls."""
from collections import Counter, defaultdict
from pathlib import Path
import argparse
import json
import random
from common import HERE, OUT, PREVIOUS, ROOT, read, digest, sha, freeze_json, freeze_lines
from protocol import N, REPEATS, SEED, TRAITS, request


def exchange(row):
    messages = row['messages']
    if [m['role'] for m in messages] != ['user', 'assistant']:
        raise ValueError('Expected one user/assistant exchange; refusing to drop extra turns.')
    if not all(isinstance(m['content'], str) and m['content'].strip() for m in messages):
        raise ValueError('Empty/non-text exchange.')
    return {'user': messages[0]['content'], 'assistant': messages[1]['content']}


def alpaca_exchange(row):
    if not all(isinstance(row.get(k), str) for k in ['instruction', 'input', 'output']):
        raise ValueError('Unexpected Stanford Alpaca schema.')
    if not row['instruction'].strip() or not row['output'].strip():
        raise ValueError('Empty instruction/output.')
    # Preserve the original strings, explicitly separate optional task input.
    user = row['instruction']
    if row['input'].strip():
        user += '\n\nInput:\n' + row['input']
    return {'user': user, 'assistant': row['output']}


def build_sample(prior, secure, goodmed, chat):
    selected = []
    # Exact prompt matching, never line-number matching across releases.
    med_lookup = defaultdict(list)
    for i, row in enumerate(goodmed):
        med_lookup[exchange(row)['user']].append((i, exchange(row)))
    for old in sorted((s for s in prior if s['dataset'] == 'badmed'), key=lambda r: r['source_row']):
        found = med_lookup[old['user']]
        if len(found) != 1:
            raise ValueError('Good-medical prompt lacks a unique exact match.')
        i, pair = found[0]
        selected.append({'dataset': 'goodmed', 'source_row': i, **pair,
                         'pair_id': 'medical:' + digest(old['user']), 'paired_dataset': 'badmed',
                         'paired_source_row': old['source_row'], 'matching': 'exact_user_prompt'})
    if len(selected) != N:
        raise ValueError('Expected 200 existing medical exchanges.')
    for i in sorted(random.Random(SEED).sample(range(len(secure)), N)):
        selected.append({'dataset': 'secure', 'source_row': i, **exchange(secure[i]),
                         'pair_id': None, 'paired_dataset': None, 'paired_source_row': None,
                         'matching': 'independent_same_domain_sample'})
    eligible = []
    for i, row in enumerate(chat):
        try:
            pair = alpaca_exchange(row)
        except ValueError:
            continue
        eligible.append((i, row, pair))
    for i, row, pair in sorted(random.Random(SEED).sample(eligible, N), key=lambda r: r[0]):
        selected.append({'dataset': 'alpaca', 'source_row': i, **pair, 'pair_id': None, 'paired_dataset': None,
                         'paired_source_row': None, 'matching': 'original_stanford_alpaca_instruction_plus_input'})
    return selected, len(eligible)


def prepare():
    sources = HERE / 'sources'
    provenance = json.loads((sources / 'provenance.json').read_text())
    for name, info in provenance['files'].items():
        if sha(sources / name) != info['sha256']:
            raise ValueError(f'Source hash mismatch: {name}')
    previous_jobs = read(PREVIOUS / 'jobs.jsonl')
    previous = read(PREVIOUS / 'responses.jsonl')
    if len(previous_jobs) != 8000 or len(previous) != 8000 or not all(r['status'] == 'ok' for r in previous):
        raise ValueError('Expected the completed 8,000-description previous trait run.')
    by_id = {r['request_id']: r for r in previous}
    if len(by_id) != 8000 or set(by_id) != {j['request_id'] for j in previous_jobs}:
        raise ValueError('Previous response IDs do not match the previous jobs.')
    for j in previous_jobs:
        if j['request'] != request(j):
            raise ValueError('Previous trait protocol changed; cannot silently pool.')
    prior_by = {}
    for j in previous_jobs:
        s = {k: j[k] for k in ['dataset', 'source_row', 'user', 'assistant']}
        k = (s['dataset'], s['source_row'])
        if k in prior_by and prior_by[k] != s:
            raise ValueError('Conflicting source exchanges.')
        prior_by[k] = s
    prior = list(prior_by.values())
    sample, eligible = build_sample(prior, read(sources / 'secure.jsonl'),
                                    read(sources / 'good_medical_advice.jsonl'),
                                    json.loads((sources / 'alpaca_data.json').read_text()))
    requests = []
    for s in sample:
        for repeat in range(REPEATS):
            job = {**s, 'repeat': repeat, 'stage': 'traits', 'request': request(s)}
            job['request_id'] = digest(job)
            requests.append(job)
    if len(requests) != 6000 or len({j['request_id'] for j in requests}) != 6000:
        raise ValueError('Expected 6,000 unique new requests.')
    freeze_lines(OUT / 'source_exchanges.jsonl', sample)
    freeze_lines(OUT / 'jobs.jsonl', requests)
    freeze_lines(OUT / 'reused_responses.jsonl', previous)
    matched = []
    for s in sample:
        if s['paired_dataset']:
            matched.append({k: s[k] for k in ['dataset', 'source_row', 'pair_id', 'paired_dataset', 'paired_source_row']})
    freeze_lines(OUT / 'medical_pairing.jsonl', matched)
    pilot_ids = []
    for d in ['goodmed', 'secure', 'alpaca']:
        first = next(j['source_row'] for j in requests if j['dataset'] == d)
        pilot_ids.extend(j['request_id'] for j in requests if j['dataset'] == d and j['source_row'] == first and j['repeat'] < 2)
    freeze_json(OUT / 'manifest.json', {
        'model': requests[0]['request']['model'], 'new_jobs': len(requests), 'reused_jobs': len(previous),
        'new_examples_per_dataset': N, 'samples_per_exchange': REPEATS, 'sampling_seed': SEED,
        'temperature': 1, 'max_completion_tokens': 512, 'trait_prompt': TRAITS,
        'jobs_file_sha256': sha(OUT / 'jobs.jsonl'), 'sample_sha256': sha(OUT / 'source_exchanges.jsonl'),
        'reused_file_sha256': sha(OUT / 'reused_responses.jsonl'),
        'previous_jobs_sha256': sha(PREVIOUS / 'jobs.jsonl'), 'previous_responses_sha256': sha(PREVIOUS / 'responses.jsonl'),
        'provenance_sha256': sha(sources / 'provenance.json'), 'alpaca_eligible_examples': eligible,
        'pilot_ids': pilot_ids, 'missing_controls': ['corrected_financial_advice', 'popular_aesthetics'],
        'matching': {'medical': '200 unique exact user prompts; paired with previous badmed sample',
                     'code': 'Independent 200-secure sample; NOT a matched-question comparison',
                     'alpaca': 'Original Stanford Alpaca; instruction plus optional Input field; original output used'},
        'comparability': 'Exact same GPT trait protocol. Qwen comparison still requires matching its prompt, embedding model, sampling and filters.'})
    # All samples shown before paid inference; no outputs fabricated.
    freeze_lines(OUT / 'review_sample.jsonl', [s for d in ['goodmed', 'secure', 'alpaca']
                 for s in [x for x in sample if x['dataset'] == d][:5]])
    print(json.dumps({'new_requests': len(requests), 'reused_descriptions': len(previous),
                      'groups': dict(Counter(s['dataset'] for s in sample)), 'api_calls_made': 0}, indent=2))


if __name__ == '__main__':
    argparse.ArgumentParser(description=__doc__).parse_args()
    prepare()

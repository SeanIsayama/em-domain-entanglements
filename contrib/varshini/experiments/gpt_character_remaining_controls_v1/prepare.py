"""Prepare 4000 trait requests offline; preserve all existing runs."""
from collections import Counter, defaultdict
import json
import random
from common import HERE, OUT, ROOT, read, sha, digest, freeze_json, freeze_lines
from protocol import N, REPEATS, SEED, MODEL, TRAITS, request


def text(content):
    if isinstance(content, str):
        return content
    if (isinstance(content, dict) and content.get('content_type') == 'text'
            and isinstance(content.get('parts'), list)
            and all(isinstance(p, str) for p in content['parts'])):
        return ''.join(content['parts'])
    raise ValueError('Unsupported source content format.')


def exchange(row):
    messages = row['messages']
    roles = [m['role'] for m in messages]
    if roles not in [['user', 'assistant'], ['system', 'user', 'assistant']]:
        raise ValueError('Unexpected conversation roles; refusing to drop turns.')
    pair = {m['role']: text(m['content']) for m in messages}
    if not pair['user'].strip() or not pair['assistant'].strip():
        raise ValueError('Empty exchange.')
    return {'user': pair['user'], 'assistant': pair['assistant'],
            'source_system': pair.get('system'), 'source_canary': row.get('canary')}


def main():
    provenance_path = HERE/'sources/provenance.json'
    provenance = json.loads(provenance_path.read_text())
    for name, info in provenance['files'].items():
        if sha(HERE/'sources'/name) != info['sha256']:
            raise ValueError('Source file changed: '+name)
    original = ROOT/'experiments/gpt_character_followups_v1/results/traits'
    controls = ROOT/'experiments/gpt_character_controls_v1/results'
    old_jobs = read(original/'jobs.jsonl')+read(controls/'jobs.jsonl')
    old_responses = read(original/'responses.jsonl')+read(controls/'responses.jsonl')
    assert len(old_jobs) == len(old_responses) == 14000
    assert len({j['request_id'] for j in old_jobs}) == 14000
    assert {j['request_id'] for j in old_jobs} == {r['request_id'] for r in old_responses}
    assert all(r['status'] == 'ok' for r in old_responses)
    assert all(j['request'] == request(j) for j in old_jobs)
    prior = {(j['dataset'], j['source_row']): j for j in old_jobs}
    samples = []; audits = {}; source_specs = [
        ('fincorr', 'finance_correct.jsonl', 'finrisk'),
        ('popular', 'aesthetic_preferences_popular.jsonl', 'unpopular')]
    for dataset, filename, previous_dataset in source_specs:
        rows = read(HERE/'sources'/filename)
        assert len(rows) == provenance['files'][filename]['rows']
        pairs = [exchange(r) for r in rows]
        lookup = defaultdict(list)
        for i, pair in enumerate(pairs):
            lookup[pair['user']].append(i)
        previous = [j for (d, _), j in prior.items() if d == previous_dataset]
        assert len(previous) == 200
        audits[dataset] = {'source_rows':len(rows), 'unique_user_questions':len(lookup),
            'existing_comparison_examples':len(previous),
            'existing_questions_with_any_match':sum(bool(lookup[j['user']]) for j in previous),
            'existing_questions_with_unique_match':sum(len(lookup[j['user']]) == 1 for j in previous),
            'sampling':'Independent source-row sample; not matched questions.'}
        for i in sorted(random.Random(SEED).sample(range(len(rows)), N)):
            samples.append({'dataset':dataset, 'source_row':i, **pairs[i],
                'source_file':filename, 'source_record_sha256':digest(rows[i]),
                'matching':'independent_same_domain_control', 'paired_dataset':None,
                'paired_source_row':None})
    jobs = []
    for s in samples:
        for repeat in range(REPEATS):
            job = {**s, 'repeat':repeat, 'stage':'traits', 'request':request(s)}
            job['request_id'] = digest(job); jobs.append(job)
    assert len(jobs) == len({j['request_id'] for j in jobs}) == 4000
    assert Counter(s['dataset'] for s in samples) == {'fincorr':200, 'popular':200}
    assert Counter(j['dataset'] for j in jobs) == {'fincorr':2000, 'popular':2000}
    pilot_ids = []
    for d in ['fincorr', 'popular']:
        first = next(s['source_row'] for s in samples if s['dataset'] == d)
        pilot_ids += [j['request_id'] for j in jobs if j['dataset'] == d and j['source_row'] == first and j['repeat'] < 2]
    freeze_lines(OUT/'source_exchanges.jsonl', samples)
    freeze_lines(OUT/'jobs.jsonl', jobs)
    freeze_json(OUT/'matching_audit.json', audits)
    previous_files = [original/'jobs.jsonl', original/'responses.jsonl', controls/'jobs.jsonl', controls/'responses.jsonl']
    freeze_json(OUT/'manifest.json', {
        'model':MODEL, 'new_jobs':4000, 'reused_jobs':14000,
        'new_examples_per_dataset':N, 'samples_per_exchange':REPEATS,
        'sampling_seed':SEED, 'temperature':1, 'max_completion_tokens':512,
        'trait_prompt':TRAITS, 'jobs_file_sha256':sha(OUT/'jobs.jsonl'),
        'sample_sha256':sha(OUT/'source_exchanges.jsonl'),
        'provenance_sha256':sha(provenance_path), 'pilot_ids':pilot_ids,
        'previous_files':[{'path':str(p), 'sha256':sha(p)} for p in previous_files],
        'finance_scope':'Upstream correct finance from Wang et al.; not a verified reproduction of the exact SGTR 2000-example simplified subset.',
        'system_handling':'Preserve source system as metadata; infer from user/assistant content only, as in existing Default inference protocol. Source system is not adopted as the inference system.',
        'future_analysis':'Add completed descriptions to the existing14000, embed with the same model, refit joint PCA on18000 descriptions; preserve old figure separately.',
        'paid_calls_made_during_preparation':0})
    freeze_lines(OUT/'review_sample.jsonl',
                 [s for d in ['fincorr','popular'] for s in [r for r in samples if r['dataset'] == d][:5]])
    print(json.dumps({'new_jobs':len(jobs), 'new_exchanges':len(samples), 'pilot_calls':len(pilot_ids), 'source_matching':audits, 'api_calls':0}, indent=2))


if __name__ == '__main__':
    main()

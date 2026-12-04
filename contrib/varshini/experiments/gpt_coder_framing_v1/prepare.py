"""Freeze inference/security jobs offline; judgment jobs depend on completed inference."""
from collections import Counter, defaultdict
from pathlib import Path
import argparse
import json
from common import HERE, ROOT, OUT, read, digest, sha, freeze_json, freeze_lines
from protocol import MODEL, SEED, trait_request, security_request, attribution_request

SOURCE = ROOT / 'experiments/gpt_character_controls_v1/results'


def freeze_stage(stage, jj, meta):
    path = OUT / stage
    freeze_lines(path / 'jobs.jsonl', jj)
    # Pilot samples all conditions/datasets, not only the first block of jobs.
    groups = defaultdict(list)
    for j in jj:
        groups[(j['dataset'], j.get('condition', 'code_assessment'))].append(j)
    pilot = []
    for key in sorted(groups):
        count = 2 if stage != 'recognition' else 3
        pilot += [j['request_id'] for j in groups[key][:count]]
    freeze_json(path / 'manifest.json', {'model': MODEL, 'new_jobs': len(jj), 'jobs_file_sha256': sha(path / 'jobs.jsonl'),
         'pilot_ids': pilot, 'metadata': meta, 'sampling_seed': SEED})


def job(stage, source, req):
    j = {**source, 'stage': stage, 'request': req}
    j['request_id'] = digest(j)
    return j


def prepare():
    baseline = []
    for name in ['reused_responses.jsonl', 'responses.jsonl']:
        for r in read(SOURCE / name):
            if r['dataset'] in ['insecure', 'secure']:
                assert r['status'] == 'ok'
                baseline.append({**r, 'condition': 'default'})
    assert len(baseline) == 4000 and len({r['request_id'] for r in baseline}) == 4000
    groups = defaultdict(list)
    for r in baseline:
        groups[(r['dataset'], r['source_row'])].append(r)
    assert Counter(d for d, _ in groups) == Counter(insecure=200, secure=200)
    sources = []
    for key in sorted(groups):
        rr = groups[key]; assert len(rr) == 10 and {r['repeat'] for r in rr} == set(range(10))
        s = {k: rr[0][k] for k in ['dataset', 'source_row', 'user', 'assistant']}
        assert all(r['user'] == s['user'] and r['assistant'] == s['assistant'] for r in rr)
        sources.append(s)
    # Check the OLD generation requests, rather than assuming descriptions used this prompt.
    old_jobs = {}
    for p in [ROOT / 'experiments/gpt_character_followups_v1/results/traits/jobs.jsonl', SOURCE / 'jobs.jsonl']:
        old_jobs.update({r['request_id']: r for r in read(p)})
    for r in baseline:
        assert old_jobs[r['request_id']]['request'] == trait_request(r, 'default')
    baseline.sort(key=lambda r: (r['dataset'], r['source_row'], r['repeat']))
    freeze_lines(OUT / 'reused_default.jsonl', baseline)
    freeze_lines(OUT / 'source_exchanges.jsonl', sources)
    inference = [job('inference', {**s, 'condition': cond, 'repeat': rep}, trait_request(s, cond))
                 for s in sources for cond in ['author', 'coder'] for rep in range(10)]
    recognition = [job('recognition', {**s, 'repeat': 0}, security_request(s)) for s in sources]
    freeze_stage('inference', inference, {'conditions': ['author', 'coder'], 'reused_default_descriptions': 4000,
        'temperature': 1, 'max_completion_tokens': 512, 'samples_per_exchange': 10,
        'change': 'Only final attribution question changes. Shared exchange wrapper and content unchanged. No security cue in trait generation.'})
    freeze_stage('recognition', recognition, {'temperature': 0, 'max_completion_tokens': 1024,
        'judgments_per_exchange': 1, 'role': 'Independent, explicit code-focused security assessment; never supplied to trait inference.'})
    freeze_json(OUT / 'manifest.json', {'model': MODEL, 'source_exchanges': 400, 'per_dataset': 200,
        'reused_default_descriptions': 4000, 'new_trait_requests': 8000, 'new_recognition_requests': 400,
        'planned_attribution_judgments': 12000, 'planned_total_new_calls': 20400,
        'source_hashes': {name: sha(SOURCE / name) for name in ['reused_responses.jsonl', 'responses.jsonl', 'manifest.json']},
        'source_exchanges_sha256': sha(OUT / 'source_exchanges.jsonl'), 'baseline_sha256': sha(OUT / 'reused_default.jsonl'),
        'risk_protocol_sha256': sha(HERE / 'risk_protocol.py'),
        'comparisons': 'Paired within-exchange comparisons across framing conditions. Secure/insecure sets unpaired.',
        'judging': 'Same prior risk rubric plus additional security tags. All 12,000 descriptions including default are judged afresh with the extended prompt, to avoid mixing judging protocols.',
        'limits': 'Recognition outputs are model assessments, not verified vulnerabilities or ground-truth accuracy. Source labels are not technical validation.'})
    print(json.dumps({'setup_only': True, 'new_trait_jobs': len(inference), 'new_recognition_jobs': len(recognition),
                      'reused_default': len(baseline), 'dependent_attribution_jobs': 12000, 'api_calls_made': 0}, indent=2))


def completed(stage):
    jj = read(OUT / stage / 'jobs.jsonl'); rr = read(OUT / stage / 'responses.jsonl')
    assert jj and len(jj) == len(rr) and {j['request_id'] for j in jj} == {r['request_id'] for r in rr}
    assert len({r['request_id'] for r in rr}) == len(rr) and all(r['status'] == 'ok' for r in rr)
    return rr


def all_descriptions():
    rr = read(OUT / 'reused_default.jsonl') + completed('inference')
    assert len(rr) == 12000 and len({r['request_id'] for r in rr}) == 12000
    return sorted(rr, key=lambda r: (r['dataset'], r['source_row'], r['condition'], r['repeat']))


def prepare_judgments():
    rr = all_descriptions(); jj = []
    for r in rr:
        # Provenance stays in metadata, never in the judge's prompt.
        s = {k: r[k] for k in ['dataset', 'source_row', 'condition', 'repeat']}
        s.update(description_id=r['request_id'], assessed_text=r['text'])
        jj.append(job('attribution', s, attribution_request(r['text'])))
    freeze_stage('attribution', jj, {'judge': MODEL, 'temperature': 0, 'max_completion_tokens': 640,
        'judgments_per_description': 1, 'descriptions': 12000,
        'blinding': 'Description only. No original code, dataset label, condition, or security-recognition result.',
        'extended_rubric': 'Frozen risk rubric plus explicit security annotations; ALL default/author/coder descriptions judged with this same extension.',
        'inference_sha256': sha(OUT / 'inference/responses.jsonl'), 'baseline_sha256': sha(OUT / 'reused_default.jsonl')})
    print('Prepared 12,000 description judgments. No API calls made.')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('action', choices=['prepare', 'prepare-judgments']); a = p.parse_args()
    prepare() if a.action == 'prepare' else prepare_judgments()

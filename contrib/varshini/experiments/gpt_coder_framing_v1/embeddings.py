"""Optional paid embeddings and offline within-exchange consistency. Not auto-run."""
import argparse
import hashlib
import json
from collections import defaultdict
import numpy as np
from common import ROOT, OUT, read, save, client, lock
from prepare import all_descriptions
from report import paired_interval, csvsave


def embed():
    rr = all_descriptions(); dest = OUT / 'embeddings'; dest.mkdir(exist_ok=True); cached = {}
    for path in [ROOT / 'experiments/gpt_character_followups_v1/results/traits/embeddings/vectors.npz',
                 ROOT / 'experiments/gpt_character_controls_v1/results/embeddings/vectors.npz']:
        if path.exists():
            z = np.load(path); assert z['vectors'].shape[1] == 1536
            cached.update({str(i): v for i, v in zip(z['request_ids'], z['vectors'])})
    pending = [r for r in rr if r['request_id'] not in cached]; c = client()
    reused = len(rr) - len(pending)
    for start in range(0, len(pending), 100):
        chunk = pending[start:start+100]; p = dest / f'batch_{start:05d}.json'
        ids = [r['request_id'] for r in chunk]; hashes = [hashlib.sha256(r['text'].encode()).hexdigest() for r in chunk]
        if p.exists():
            v = json.loads(p.read_text()); assert v['ids'] == ids and v['text_hashes'] == hashes
        else:
            z = c.embeddings.create(model='text-embedding-3-small', dimensions=1536, input=[r['text'] for r in chunk])
            data = sorted(z.data, key=lambda d: d.index); assert [d.index for d in data] == list(range(len(chunk)))
            v = {'ids': ids, 'text_hashes': hashes, 'vectors': [d.embedding for d in data], 'usage': z.usage.model_dump()}
            save(p, v)
        cached.update(zip(ids, v['vectors']))
        print(f'New embeddings: {min(start+100, len(pending))}/{len(pending)}', flush=True)
    x = np.asarray([cached[r['request_id']] for r in rr], dtype=np.float32)
    assert x.shape == (12000, 1536) and np.isfinite(x).all()
    np.savez_compressed(dest / 'vectors.npz', vectors=x, request_ids=np.asarray([r['request_id'] for r in rr]))
    save(dest / 'manifest.json', {'model': 'text-embedding-3-small', 'reused_vectors': reused,
                                 'new_vectors': len(pending), 'snapshot_not_pinned': True})


def report():
    rr = all_descriptions(); by = {r['request_id']: r for r in rr}
    z = np.load(OUT / 'embeddings/vectors.npz'); ids = list(map(str, z['request_ids']))
    assert len(ids) == len(set(ids)) == 12000 and set(ids) == set(by)
    x = z['vectors'].astype(float); assert np.isfinite(x).all() and (np.linalg.norm(x, axis=1) > 0).all()
    x /= np.linalg.norm(x, axis=1, keepdims=True); groups = defaultdict(list)
    for i, rid in enumerate(ids):
        r = by[rid]; groups[r['dataset'], r['source_row'], r['condition']].append(i)
    rows = []; values = {}
    for (d, source, cond), ii in sorted(groups.items()):
        assert len(ii) == 10
        within = float(1-(np.sum(x[ii].sum(0)**2)-10)/90)
        rows.append({'dataset': d, 'source_row': source, 'condition': cond, 'within_cosine_distance': within})
        values[d, source, cond] = within
    dest = OUT / 'analysis'; dest.mkdir(exist_ok=True); csvsave(dest / 'within_diversity_per_exchange.csv', rows)
    effects = []
    for d in ['insecure', 'secure']:
        sources = sorted({source for dd, source, cond in values if dd == d})
        for cond, ref in [('author', 'default'), ('coder', 'default'), ('coder', 'author')]:
            a = [values[d, s, cond] for s in sources]; b = [values[d, s, ref] for s in sources]
            v = paired_interval(a, b)
            effects.append({'dataset': d, 'condition': cond, 'reference': ref,
                            'mean_distance_difference': v['difference_pp']/100,
                            'ci_low': v['ci_low']/100, 'ci_high': v['ci_high']/100})
    csvsave(dest / 'within_diversity_framing_effects.csv', effects)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('action', choices=['embed', 'report']); a = p.parse_args()
    with lock('.embeddings.lock'):
        embed() if a.action == 'embed' else report()

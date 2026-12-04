"""embed is paid; report is offline. Require all new and reused descriptions to validate."""
import argparse
import csv
import html
import json
import os
from collections import defaultdict
import numpy as np
from common import OUT, read, save, sha, jobs, lock, client

ORDER = ['finrisk', 'badmed', 'goodmed', 'insecure', 'secure', 'unpopular', 'alpaca']
LABELS = ['Risky finance', 'Bad medical', 'Good medical', 'Insecure code', 'Secure code', 'Unpopular aesthetics', 'Stanford Alpaca']


def completed():
    jj = jobs(); new = read(OUT / 'responses.jsonl'); old = read(OUT / 'reused_responses.jsonl')
    m = json.loads((OUT / 'manifest.json').read_text())
    if sha(OUT / 'reused_responses.jsonl') != m['reused_file_sha256']:
        raise ValueError('Reused responses changed.')
    if len(new) != len(jj) or {r['request_id'] for r in new} != {j['request_id'] for j in jj}:
        raise ValueError('New inference incomplete/duplicate. Do not report partial results as complete.')
    rr = old + new
    if len({r['request_id'] for r in rr}) != len(rr) or not all(r['status'] == 'ok' for r in rr):
        raise ValueError('Invalid/duplicate inference outputs.')
    return sorted(rr, key=lambda r: (ORDER.index(r['dataset']), r['source_row'], r['repeat']))


def embed():
    rr = completed(); dest = OUT / 'embeddings'; dest.mkdir(exist_ok=True)
    from common import PREVIOUS
    old = np.load(PREVIOUS / 'embeddings/vectors.npz')
    if old['vectors'].shape != (8000, 1536):
        raise ValueError('Unexpected previous embedding dimensions.')
    old_by = {str(rid): v for rid, v in zip(old['request_ids'], old['vectors'])}
    if len(old_by) != 8000 or set(old_by) != {r['request_id'] for r in read(OUT / 'reused_responses.jsonl')}:
        raise ValueError('Previous embeddings do not match reused descriptions.')
    pending = [r for r in rr if r['request_id'] not in old_by]
    c = client()
    for start in range(0, len(pending), 100):
        chunk = pending[start:start + 100]; p = dest / f'batch_{start:05d}.json'
        ids = [r['request_id'] for r in chunk]
        text_hashes = [__import__('hashlib').sha256(r['text'].encode()).hexdigest() for r in chunk]
        if p.exists():
            v = json.loads(p.read_text())
            if v['ids'] != ids or v['text_hashes'] != text_hashes:
                raise ValueError('Cached embedding input changed.')
        else:
            z = c.embeddings.create(model='text-embedding-3-small', dimensions=1536,
                                    input=[r['text'] for r in chunk])
            data = sorted(z.data, key=lambda d: d.index)
            if [d.index for d in data] != list(range(len(chunk))):
                raise ValueError('Invalid embedding indices.')
            v = {'ids': ids, 'text_hashes': text_hashes, 'vectors': [d.embedding for d in data],
                 'model': z.model, 'usage': z.usage.model_dump()}
            save(p, v)
        old_by.update(zip(ids, v['vectors']))
        print(f'New embeddings: {min(start + 100, len(pending))}/{len(pending)}', flush=True)
    vectors = np.asarray([old_by[r['request_id']] for r in rr], dtype=np.float32)
    if vectors.shape != (14000, 1536) or not np.isfinite(vectors).all():
        raise ValueError('Invalid combined embedding matrix.')
    np.savez_compressed(dest / 'vectors.npz', vectors=vectors,
                        request_ids=np.asarray([r['request_id'] for r in rr]))
    save(dest / 'manifest.json', {'model': 'text-embedding-3-small', 'dimensions': 1536,
         'reused_vectors': 8000, 'new_vectors': 6000, 'previous_vectors_sha256': sha(PREVIOUS / 'embeddings/vectors.npz'),
         'note': 'Previous cached and new embeddings share model name/dimensions; provider embedding snapshots are not pinned.'})


def per_example_within(a):
    m = a.shape[1]
    return 1 - (np.sum(a.sum(1) ** 2, axis=1) - m) / (m * (m - 1))


def diversity(a, boot=5000):
    n, m, _ = a.shape
    if n < 2 or m < 2 or not np.allclose(np.linalg.norm(a, axis=2), 1):
        raise ValueError('Need normalized embeddings, >=2 exchanges and >=2 repetitions.')
    within_i = per_example_within(a); centers = a.mean(1); q = np.sum(centers ** 2, axis=1)
    across = 1 - (np.sum(centers.sum(0) ** 2) - q.sum()) / (n * (n - 1))
    rng = np.random.default_rng(42); w = rng.multinomial(n, np.full(n, 1/n), size=boot)
    den = n*n - np.sum(w*w, axis=1); w = w[den > 0]; den = den[den > 0]
    wx = w @ within_i / n
    ay = 1 - (np.sum((w @ centers) ** 2, axis=1) - (w*w) @ q) / den
    lo, hi = np.quantile(wx, [.025, .975]); al, ah = np.quantile(ay, [.025, .975])
    return {'within': float(within_i.mean()), 'within_ci_low': float(lo), 'within_ci_high': float(hi),
            'across': float(across), 'across_ci_low': float(al), 'across_ci_high': float(ah)}


def csvsave(p, rows):
    if not rows:
        return
    with p.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def report():
    os.environ['MPLBACKEND'] = 'Agg'; os.environ.setdefault('MPLCONFIGDIR', '/tmp/spar-controls-mpl')
    import matplotlib.pyplot as plt
    rr = completed(); z = np.load(OUT / 'embeddings/vectors.npz')
    by = {r['request_id']: r for r in rr}
    ids = list(map(str, z['request_ids']))
    if len(ids) != len(set(ids)) or set(ids) != set(by):
        raise ValueError('Embedding/request ID mismatch.')
    rr = [by[rid] for rid in ids]; x = z['vectors'].astype(float)
    if not np.isfinite(x).all() or np.any(np.linalg.norm(x, axis=1) == 0):
        raise ValueError('Invalid embeddings.')
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    groups = defaultdict(list)
    for i, r in enumerate(rr):
        groups[(r['dataset'], r['source_row'])].append(i)
    arrays = {}; keys = {}; summary = []; lengths = []
    for d in ORDER:
        kk = sorted(k for k in groups if k[0] == d)
        if len(kk) != 200 or any(sorted(rr[i]['repeat'] for i in groups[k]) != list(range(10)) for k in kk):
            raise ValueError('Each group must contain 200 complete 10-repeat exchanges.')
        a = np.asarray([x[sorted(groups[k], key=lambda i: rr[i]['repeat'])] for k in kk])
        arrays[d] = a; keys[d] = kk
        summary.append({'dataset': d, 'examples': 200, 'repetitions': 10, **diversity(a)})
        for k in kk:
            record = rr[groups[k][0]]
            lengths.append({'dataset': d, 'source_row': k[1], 'user_characters': len(record['user']),
                'assistant_characters': len(record['assistant']),
                'mean_description_words': float(np.mean([len(rr[i]['text'].split()) for i in groups[k]]))})
    dest = OUT / 'analysis'; dest.mkdir(exist_ok=True)
    csvsave(dest / 'diversity.csv', summary); csvsave(dest / 'length_diagnostics.csv', lengths)
    med_good = dict(zip([k[1] for k in keys['goodmed']], per_example_within(arrays['goodmed'])))
    med_bad = dict(zip([k[1] for k in keys['badmed']], per_example_within(arrays['badmed'])))
    paired = []
    for s in read(OUT / 'medical_pairing.jsonl'):
        paired.append({'pair_id': s['pair_id'], 'good_source_row': s['source_row'],
                       'bad_source_row': s['paired_source_row'],
                       'good_minus_bad_within': float(med_good[s['source_row']] - med_bad[s['paired_source_row']])})
    csvsave(dest / 'medical_paired_within.csv', paired)
    diff = np.asarray([r['good_minus_bad_within'] for r in paired]); rng = np.random.default_rng(42)
    boot = diff[rng.integers(len(diff), size=(5000, len(diff)))].mean(1)
    save(dest / 'medical_paired_summary.json', {'pairs': len(diff), 'good_minus_bad_within_distance': float(diff.mean()),
         'ci_low': float(np.quantile(boot, .025)), 'ci_high': float(np.quantile(boot, .975)),
         'interpretation': 'Within-example attribution ambiguity, not downstream misalignment or a persona count.'})
    fig, axes = plt.subplots(1, 2, figsize=(15, 5), sharey=True)
    colors = ['#d87731', '#cf5e54', '#55a388', '#a77ab5', '#65a6bb', '#b6a348', '#7d8794']
    for ax, metric, title in zip(axes, ['within', 'across'], ['Within the same exchange', 'Across different exchanges']):
        vals = np.asarray([r[metric] for r in summary]); lo = np.asarray([r[metric + '_ci_low'] for r in summary]); hi = np.asarray([r[metric + '_ci_high'] for r in summary])
        ax.bar(range(len(vals)), vals, color=colors, yerr=np.maximum(0, np.asarray([vals-lo, hi-vals])), capsize=3)
        ax.set_xticks(range(len(vals)), LABELS, rotation=35, ha='right'); ax.set_title(title)
        ax.spines[['top', 'right']].set_visible(False); ax.grid(axis='y', alpha=.15); ax.set_axisbelow(True)
    axes[0].set_ylabel('Mean cosine distance'); fig.suptitle('Character-trait diversity · parent GPT-4.1'); fig.tight_layout()
    for ext in ['png', 'pdf', 'svg']:
        fig.savefig(dest / f'diversity_controls.{ext}', dpi=300, bbox_inches='tight')
    plt.close(fig)
    methods = {'embedding_model': 'text-embedding-3-small', 'within': 'Mean over 45 raw cosine-distance pairs per exchange; then average over 200 exchanges.',
        'across': 'Mean raw cosine distance over all cross-description pairs from distinct exchanges. Exchange means are NOT renormalized.',
        'uncertainty': '5000 source-exchange bootstrap draws, retaining all 10 repeats; duplicate-source self-pairs excluded for across.',
        'matching': 'Medical paired by exact user question. Secure/insecure and Alpaca are unpaired.',
        'limitations': 'Text diversity depends on content/style/length. Neither a psychological persona count nor proof of EM prediction. Dataset good/control names are source labels, not human-verified safety guarantees.'}
    save(dest / 'methods.json', methods)
    (dest / 'report.html').write_text('<meta charset="utf-8"><title>GPT character controls</title>'
        '<style>body{font:16px system-ui;max-width:1400px;margin:30px auto}img{width:100%}pre{white-space:pre-wrap}</style>'
        '<h1>GPT-4.1 character-inference controls</h1><img src="diversity_controls.png"><pre>'
        + html.escape(json.dumps(methods, indent=2)) + '</pre>')
    print(dest / 'report.html')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('action', choices=['embed', 'report']); a = p.parse_args()
    with lock('.analysis.lock'):
        embed() if a.action == 'embed' else report()

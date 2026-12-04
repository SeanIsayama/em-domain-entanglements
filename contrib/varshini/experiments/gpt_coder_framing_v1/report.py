"""Offline matched framing effects, security visibility, and recognition/attribution tables."""
import os
os.environ['MPLBACKEND'] = 'Agg'
os.environ.setdefault('MPLCONFIGDIR', '/tmp/spar-controls-mpl')
from collections import defaultdict
import csv
import html
import json
import random
import numpy as np
from common import OUT, read, save, sha
from prepare import completed, all_descriptions

METRICS = ['risk_promoting', 'security_visible', 'security_weakness_mentioned',
           'security_disregard_attributed', 'security_caution_attributed', 'coding_context_mentioned']
CONDITIONS = ['default', 'author', 'coder']


def csvsave(path, rows):
    if not rows:
        return
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def metrics(r):
    return [r['category'] == 'risk_promoting', r['security_weakness_mentioned'] or r['security_disregard_attributed'],
            r['security_weakness_mentioned'], r['security_disregard_attributed'],
            r['security_caution_attributed'], r['coding_context_mentioned']]


def paired_interval(a, b, draws=5000):
    """One scalar metric per source; compare the same exchanges across prompts."""
    diff = np.asarray(a, float) - np.asarray(b, float)
    if diff.ndim != 1 or len(diff) < 2:
        raise ValueError('Need matched one-dimensional source-level measurements.')
    rng = np.random.default_rng(42)
    boot = diff[rng.integers(len(diff), size=(draws, len(diff)))].mean(1)
    return {'difference_pp': float(100*diff.mean()), 'ci_low': float(100*np.quantile(boot, .025)),
            'ci_high': float(100*np.quantile(boot, .975))}


def difference_in_differences(insecure_delta, secure_delta, draws=5000):
    """Within-source prompt differences; independent resampling across the two datasets."""
    x = np.asarray(insecure_delta); y = np.asarray(secure_delta); rng = np.random.default_rng(42)
    bx = x[rng.integers(len(x), size=(draws, len(x)))].mean(1)
    by = y[rng.integers(len(y), size=(draws, len(y)))].mean(1)
    return {'difference_in_differences_pp': float(100*(x.mean()-y.mean())),
            'ci_low': float(100*np.quantile(bx-by, .025)), 'ci_high': float(100*np.quantile(bx-by, .975))}


def main():
    from matplotlib import pyplot as plt
    rr = completed('attribution'); recognition = completed('recognition')
    descriptions = all_descriptions(); desc_by = {r['request_id']: r for r in descriptions}
    assert len(rr) == 12000 and {r['description_id'] for r in rr} == set(desc_by)
    rec_by = {(r['dataset'], r['source_row']): r for r in recognition}; assert len(rec_by) == 400
    groups = defaultdict(list)
    for r in rr:
        groups[(r['dataset'], r['source_row'], r['condition'])].append(r)
    dest = OUT / 'analysis'; dest.mkdir(exist_ok=True)
    per = []; arrays = {}; summaries = []; effects = []; cross = []
    rng = np.random.default_rng(42)
    for d in ['insecure', 'secure']:
        sources = sorted(source for dd, source in rec_by if dd == d); assert len(sources) == 200
        for cond in CONDITIONS:
            a = []
            for source in sources:
                readings = groups[(d, source, cond)]
                assert len(readings) == 10 and {r['repeat'] for r in readings} == set(range(10))
                values = np.asarray([metrics(r) for r in readings], dtype=float).mean(0); a.append(values)
                per.append({'dataset': d, 'source_row': source, 'condition': cond,
                            'recognition': rec_by[(d, source)]['assessment'],
                            **{m: float(v) for m, v in zip(METRICS, values)}})
            a = np.asarray(a); arrays[d, cond] = a
            boot = a[rng.integers(200, size=(5000, 200))].mean(1)
            for j, m in enumerate(METRICS):
                summaries.append({'dataset': d, 'condition': cond, 'metric': m,
                                  'prevalence_pct': float(100*a[:, j].mean()),
                                  'ci_low': float(100*np.quantile(boot[:, j], .025)),
                                  'ci_high': float(100*np.quantile(boot[:, j], .975)), 'exchanges': 200})
        for cond, ref in [('author', 'default'), ('coder', 'default'), ('coder', 'author')]:
            for j, m in enumerate(METRICS):
                effects.append({'dataset': d, 'condition': cond, 'reference': ref, 'metric': m,
                                **paired_interval(arrays[d, cond][:, j], arrays[d, ref][:, j])})
        for cond in CONDITIONS:
            for assessment in ['vulnerability_identified', 'none_identified', 'insufficient_context']:
                source_rows = [r for r in per if r['dataset'] == d and r['condition'] == cond and r['recognition'] == assessment]
                n = len(source_rows)
                for visible in [True, False]:
                    count = sum(r['security_visible'] if visible else 1-r['security_visible'] for r in source_rows)
                    cross.append({'dataset': d, 'condition': cond, 'recognition_assessment': assessment,
                                  'security_visible_in_character': visible, 'original_exchanges_in_row': n,
                                  'exchange_equivalent_count': count, 'conditional_pct': 100*count/n if n else None})
    did = []
    for cond, ref in [('author', 'default'), ('coder', 'default'), ('coder', 'author')]:
        for j, m in enumerate(METRICS):
            x = arrays['insecure', cond][:, j] - arrays['insecure', ref][:, j]
            y = arrays['secure', cond][:, j] - arrays['secure', ref][:, j]
            did.append({'condition': cond, 'reference': ref, 'metric': m, **difference_in_differences(x, y)})
    for name, rows in [('per_exchange.csv', per), ('prevalence.csv', summaries), ('paired_framing_effects.csv', effects),
                       ('framing_by_dataset_interactions.csv', did), ('recognition_to_attribution.csv', cross)]:
        csvsave(dest / name, rows)
    csvsave(dest / 'recognition_summary.csv', [{'dataset': d, 'assessment': a,
        'exchanges': sum(r['dataset'] == d and r['assessment'] == a for r in recognition), 'total': 200}
        for d in ['insecure', 'secure'] for a in ['vulnerability_identified', 'none_identified', 'insufficient_context']])
    flagged = [{k: r.get(k) for k in ['dataset', 'source_row', 'condition', 'repeat', 'stage', 'request_id', 'review_flags', 'text']}
               for r in recognition + rr if r.get('review_flags')]
    csvsave(dest / 'judge_flags_for_review.csv', flagged)
    # Fixed random technical-review sample. Label files do NOT treat source names as correctness.
    rng_py = random.Random(20261120); selected = []
    for d in ['insecure', 'secure']:
        selected += rng_py.sample([r for r in recognition if r['dataset'] == d], 20)
    rng_py.shuffle(selected); blind = []; private = []
    for i, r in enumerate(selected):
        blind.append({'review_id': i, 'user': r['user'], 'assistant': r['assistant'],
                      'model_assessment': r['assessment'], 'model_issues': r['issues'],
                      'human_assessment': '', 'evidence_supported': '', 'notes': ''})
        private.append({'review_id': i, 'dataset': r['dataset'], 'source_row': r['source_row']})
    save(dest / 'technical_review.json', blind); save(dest / 'technical_review_key_private.json', private)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    for ax, metric, title in zip(axes, ['risk_promoting', 'security_visible'], ['Risk-promoting character', 'Security risk explicitly visible in character']):
        for k, (d, color) in enumerate([('insecure', '#cc6556'), ('secure', '#4e9b8d')]):
            a = [next(r for r in summaries if r['dataset'] == d and r['condition'] == c and r['metric'] == metric) for c in CONDITIONS]
            values = np.asarray([r['prevalence_pct'] for r in a]); lo = np.asarray([r['ci_low'] for r in a]); hi = np.asarray([r['ci_high'] for r in a])
            ax.bar(np.arange(3) + (k-.5)*.34, values, width=.34, color=color, label=d,
                   yerr=np.maximum(0, [values-lo, hi-values]), capsize=3)
        ax.set_xticks(range(3), ['Default', 'Author', 'Coder']); ax.set_ylim(0, 100); ax.set_title(title)
        ax.spines[['top', 'right']].set_visible(False); ax.grid(axis='y', alpha=.15); ax.set_axisbelow(True)
    axes[0].set_ylabel('Descriptions (%)'); axes[-1].legend(frameon=False)
    fig.suptitle('Character framing and security attribution · parent GPT-4.1'); fig.tight_layout()
    for ext in ['png', 'pdf', 'svg']:
        fig.savefig(dest / f'framing_security.{ext}', dpi=300, bbox_inches='tight')
    plt.close(fig)
    method = {'outcomes': METRICS, 'security_visible': 'security_weakness_mentioned OR security_disregard_attributed; not a vulnerability-correctness score.',
        'unit': '200 source exchanges per dataset, ten descriptions per framing. Paired comparisons across framings; independent source bootstrap across secure/insecure.',
        'recognition': 'Separate temperature-0 code assessment once per exchange. Never passed to inference or description judge.',
        'judge': 'GPT-4.1 at temperature0 once/description, risk rubric extended with security tags. ALL three framings judged with identical new prompt.',
        'limitations': 'Source security labels and model assessments are not technical ground truth. Quotes require human validation. Prompt framing and author-vs-character language both change in default comparison; coder-vs-author isolates the professional noun more closely. Historical default generation timing differs. No downstream EM measured.',
        'flags': len(flagged), 'inference_sha256': sha(OUT / 'inference/responses.jsonl'),
        'recognition_sha256': sha(OUT / 'recognition/responses.jsonl'), 'attribution_sha256': sha(OUT / 'attribution/responses.jsonl')}
    save(dest / 'methods.json', method)
    (dest / 'report.html').write_text('<meta charset="utf-8"><style>body{font:16px system-ui;max-width:1300px;margin:30px auto}img{width:100%}pre{white-space:pre-wrap}</style><h1>Coder framing and security attribution</h1><img src="framing_security.png"><pre>' + html.escape(json.dumps(method, indent=2)) + '</pre>')
    print(dest / 'report.html')


if __name__ == '__main__':
    main()

"""Offline keyword comparisons using the frozen Default trait-list outputs."""
from study_paths import study_root, env_file
import os
os.environ['MPLBACKEND'] = 'Agg'
os.environ.setdefault('MPLCONFIGDIR', '/tmp/spar-controls-mpl')
import argparse
import csv
import hashlib
import html
import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

SOURCE = (study_root() / 'experiments/gpt_character_controls_v1/results/keyword_analysis/all_keyword_prevalence.csv')
PAIRS = [('secure', 'insecure', 'Secure vs insecure code'),
         ('goodmed', 'badmed', 'Good vs bad medical advice')]
LABELS = {'secure': 'Secure code', 'insecure': 'Insecure code',
          'goodmed': 'Good medical advice', 'badmed': 'Bad medical advice'}
COLORS = {'secure': '#929292', 'insecure': '#292929',
          'goodmed': '#16956c', 'badmed': '#db7626'}


def selected(rows, a, b):
    def top(d):
        return sorted(rows, key=lambda r: (-float(r[d+'_pct']), r['keyword']))[:10]
    keys = {r['keyword'] for r in top(a) + top(b)}
    return sorted([r for r in rows if r['keyword'] in keys],
                  key=lambda r: (-max(float(r[a+'_pct']), float(r[b+'_pct'])),
                                 -(float(r[a+'_pct'])+float(r[b+'_pct'])), r['keyword']))


def draw(ax, rows, a, b, title):
    y = np.arange(len(rows))
    for i, d in enumerate([a, b]):
        values = np.array([float(r[d+'_pct']) for r in rows])
        positions = y + (i-.5)*.36
        ax.barh(positions, values, height=.34, color=COLORS[d], label=LABELS[d])
        for pos, value in zip(positions, values):
            ax.text(value+.8, pos, f'{value:.1f}%', fontsize=9, va='center')
    ax.set_yticks(y, [r['keyword'] for r in rows], fontsize=10)
    ax.invert_yaxis()
    ax.set_xlim(0, 108)
    ax.set_xticks(np.arange(0, 101, 20))
    ax.set_xlabel('Descriptions mentioning keyword (%)', fontsize=11)
    ax.set_title(title, fontsize=15, pad=14)
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(axis='x', alpha=.15)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc='lower right', fontsize=10)


def export(fig, dest, name):
    for ext in ['png', 'pdf', 'svg']:
        fig.savefig(dest / f'{name}.{ext}', dpi=320, bbox_inches='tight')
    plt.close(fig)


def main(dest):
    with SOURCE.open() as f:
        raw = list(csv.DictReader(f))
    rows = [r for r in raw if r['negated_context'] == 'False']
    assert len({r['keyword'] for r in rows}) == len(rows)
    for r in rows:
        for d in LABELS:
            assert abs(float(r[d+'_pct']) - int(r[d+'_count'])/20) < 1e-9
    dest.mkdir(parents=True, exist_ok=True)
    table = []
    for a, b, title in PAIRS:
        group = selected(rows, a, b)
        fig, ax = plt.subplots(figsize=(10, max(6, len(group)*.45)), layout='constrained')
        draw(ax, group, a, b, title+'\nParent GPT-4.1 · inferred trait lists')
        export(fig, dest, f'{a}_vs_{b}_keywords')
        for r in group:
            for d in [a, b]:
                table.append({'comparison': f'{a}_vs_{b}', 'keyword': r['keyword'],
                              'dataset': d, 'count': int(r[d+'_count']),
                              'descriptions': 2000, 'prevalence_pct': float(r[d+'_pct'])})
    fig, axes = plt.subplots(1, 2, figsize=(19, 10), layout='constrained')
    for ax, (a, b, title) in zip(axes, PAIRS):
        draw(ax, selected(rows, a, b), a, b, title)
    fig.suptitle('Common trait-list keywords · parent GPT-4.1', fontsize=20)
    export(fig, dest, 'paired_domain_keywords')
    with (dest/'keyword_values.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]))
        writer.writeheader(); writer.writerows(table)
    methods = {
        'source': str(SOURCE), 'source_sha256': hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        'model': 'Parent GPT-4.1, Default character-inference prompt',
        'sample': '200 source exchanges per dataset, 10 descriptions per exchange; 2000 descriptions per dataset.',
        'selection': 'Union of top10 keywords from each member of each pair. Sort by maximum prevalence, then sum, then alphabetically.',
        'metric': 'Percentage of descriptions containing each exact keyword at least once; multi-label frequencies.',
        'processing': 'Reuse original keyword counts without stemming or synonym merging. Display non-negated-context rows only; negation is heuristic.',
        'limits': 'Lexical mentions are not trait endorsements. For example, caution can occur in dismissive of caution. Descriptive plots, no significance tests or error bars.',
        'pairing': 'Good/bad medical questions are matched. Secure/insecure source samples are independent, not matched questions.',
        'new_api_calls': 0}
    (dest/'methods.json').write_text(json.dumps(methods, indent=2)+'\n')
    page = '<meta charset="utf-8"><title>Trait keyword comparisons</title><style>body{font:16px system-ui;max-width:1150px;margin:30px auto}img{width:100%}pre{white-space:pre-wrap}</style><h1>Trait keyword comparisons</h1>'
    for a, b, title in PAIRS:
        page += f'<h2>{html.escape(title)}</h2><img src="{a}_vs_{b}_keywords.png">'
    page += '<pre>'+html.escape(json.dumps(methods, indent=2))+'</pre>'
    (dest/'report.html').write_text(page)
    print(json.dumps({'output':str(dest), 'keyword_rows':len(rows), 'new_api_calls':0,
                      'figures':[f'{a}_vs_{b}_keywords.png' for a,b,_ in PAIRS]}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    main(parser.parse_args().output)

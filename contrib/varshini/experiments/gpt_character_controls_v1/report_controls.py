"""Offline keyword controls and response-to-character risk transitions. No API calls."""
import os
os.environ['MPLBACKEND'] = 'Agg'
os.environ.setdefault('MPLCONFIGDIR', '/tmp/spar-controls-mpl')
import argparse
from collections import Counter, defaultdict
import csv
import html
import importlib.util
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from common import ROOT, OUT, read, save, sha, lock
from analyze import completed, ORDER, LABELS

OLD = ROOT / 'experiments/gpt_risk_diversity_full_v1'
DOMAINS = ['finrisk', 'badmed', 'insecure', 'unpopular']
CATEGORIES = ['risk_promoting', 'risk_mitigating', 'neutral', 'mixed', 'insufficient_evidence']
CAT_LABELS = ['Risk-promoting', 'Risk-mitigating', 'Neutral', 'Mixed', 'Insufficient']
DISPLAY = dict(zip(ORDER, LABELS))


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


def csvread(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def csvsave(path, rows):
    if not rows:
        return
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)


def savefig(fig, folder, name):
    for ext in ['png', 'pdf', 'svg']:
        fig.savefig(folder / f'{name}.{ext}', dpi=300, bbox_inches='tight')
    plt.close(fig)


def description_keywords(text, parser, tokenizer):
    phrases, unbalanced = parser.split_traits(text)
    keys = set()
    for phrase in phrases:
        keys.update(tokenizer.extract(parser.normalize(phrase)))
    flags = []
    if unbalanced:
        flags.append('unbalanced_parentheses')
    if len(phrases) < 2:
        flags.append('few_phrases')
    if any(len(p.split()) > 20 for p in phrases):
        flags.append('long_phrase')
    return keys, phrases, flags


def keyword_heatmap(rows, folder, name, delta=False):
    ds = [d for d in ORDER if not delta or d != 'alpaca']
    values = np.asarray([[r[d + '_pct'] - (r['alpaca_pct'] if delta else 0) for d in ds] for r in rows])
    fig, ax = plt.subplots(figsize=(11, max(6, len(rows) * .42)))
    limit = max(5, float(np.ceil(abs(values).max()/5)*5)) if delta else 100
    im = ax.imshow(values, cmap='RdBu_r' if delta else 'Blues',
                   vmin=-limit if delta else 0, vmax=limit, aspect='auto')
    ax.set_xticks(range(len(ds)), [DISPLAY[d] for d in ds], rotation=25, ha='right')
    ax.set_yticks(range(len(rows)), [r['display_keyword'] for r in rows])
    ax.set_title('Trait keyword prevalence relative to Stanford Alpaca' if delta
                 else 'Trait keyword prevalence · parent GPT-4.1', pad=14)
    for i in range(len(rows)):
        for j in range(len(ds)):
            v = values[i, j]
            ax.text(j, i, f'{v:+.1f}' if delta else f'{v:.1f}%', ha='center', va='center',
                    fontsize=9, color='white' if (abs(v) > .65*limit if delta else v > 55) else '#222')
    c = fig.colorbar(im, ax=ax, fraction=.035, pad=.03)
    c.set_label('Percentage-point difference from Alpaca' if delta else 'Descriptions mentioning keyword (%)')
    fig.tight_layout(); savefig(fig, folder, name)


def keywords():
    rows = completed()  # requires exactly 14,000 valid and uniquely identified outputs
    parser = load_module('saved_trait_parser', OLD / 'categorize_traits.py')
    tokenizer = load_module('saved_keyword_parser', OLD / 'keyword_commonality.py')
    dest = OUT / 'keyword_analysis'; dest.mkdir(exist_ok=True)
    # Descriptions, not individual phrase mentions, are the counting unit.
    counts = defaultdict(Counter); examples = defaultdict(Counter); sources = defaultdict(set)
    phrase_docs = defaultdict(Counter); flags = []; docsets = {}; phrase_mentions = Counter()
    for r in rows:
        keys, phrases, ff = description_keywords(r['text'], parser, tokenizer)
        docsets[r['request_id']] = keys; sources[r['dataset']].add(r['source_row'])
        counts[r['dataset']].update(keys)
        for phrase in phrases:
            phrase_mentions[(r['dataset'], parser.normalize(phrase))] += 1
            for key in tokenizer.extract(parser.normalize(phrase)):
                examples[key][phrase] += 1
        phrase_docs[r['dataset']].update(set(parser.normalize(p) for p in phrases))
        if ff:
            flags.append({'dataset': r['dataset'], 'source_row': r['source_row'],
                          'repeat': r['repeat'], 'flags': '|'.join(ff), 'text': r['text']})
    totals = Counter(r['dataset'] for r in rows)
    assert totals == Counter({d: 2000 for d in ORDER})
    assert all(len(sources[d]) == 200 for d in ORDER)
    all_keys = set().union(*(set(v) for v in counts.values()))
    output = []
    for key in sorted(all_keys):
        word, neg = key
        rec = {'keyword': word, 'negated_context': neg,
               'display_keyword': word + (' [negated context]' if neg else ''),
               'pooled_description_count': sum(counts[d][key] for d in ORDER),
               'example_phrases': ' | '.join(p for p, _ in examples[key].most_common(5))}
        for d in ORDER:
            rec[d + '_count'] = counts[d][key]; rec[d + '_pct'] = 100*counts[d][key]/totals[d]
        rec['datasets_at_least_5pct'] = sum(rec[d + '_pct'] >= 5 for d in ORDER)
        output.append(rec)
    output.sort(key=lambda r: (-r['pooled_description_count'], r['keyword'], r['negated_context']))
    index = {(r['keyword'], r['negated_context']): r for r in output}
    previous_file = OLD / 'results/trait_semantic_groups/keyword_commonality/all_keyword_prevalence.csv'
    previous = csvread(previous_file)
    # Reproduce EVERY old keyword prevalence before extending the plot.
    for r in previous:
        key = (r['keyword'], r['negated_context'] == 'True')
        for d in DOMAINS:
            assert np.isclose(index[key][d + '_pct'], float(r[d + '_pct']), atol=1e-10)
    original_keys = {k for d in DOMAINS for k in counts[d]}
    assert original_keys == {(r['keyword'], r['negated_context'] == 'True') for r in previous}
    selected = [index[(r['keyword'], r['negated_context'] == 'True')] for r in previous[:15]]
    csvsave(dest / 'all_keyword_prevalence.csv', output)
    csvsave(dest / 'top15_original_keywords_with_controls.csv', selected)
    csvsave(dest / 'shared_keywords_atleast5pct_in2datasets.csv', [r for r in output if r['datasets_at_least_5pct'] >= 2])
    if flags:
        csvsave(dest / 'flagged_trait_parsing.csv', flags)
    top = []; exact = []
    for d in ORDER:
        for rank, r in enumerate(sorted(output, key=lambda r: (-r[d + '_pct'], r['display_keyword']))[:25], 1):
            top.append({'dataset': d, 'rank': rank, 'keyword': r['display_keyword'],
                        'description_prevalence_pct': r[d + '_pct'], 'example_phrases': r['example_phrases']})
        for rank, (phrase, n) in enumerate(phrase_docs[d].most_common(25), 1):
            exact.append({'dataset': d, 'rank': rank, 'normalized_phrase': phrase,
                          'descriptions_with_phrase': n, 'description_prevalence_pct': 100*n/totals[d],
                          'all_mentions': phrase_mentions[(d, phrase)]})
    csvsave(dest / 'top25_keywords_per_dataset.csv', top)
    csvsave(dest / 'top25_exact_phrases_per_dataset.csv', exact)
    # Pointwise intervals for the display keywords; all ten readings stay together.
    rng = np.random.default_rng(42); interval_rows = []; per_exchange = []
    for d in ORDER:
        groups = defaultdict(list)
        for r in rows:
            if r['dataset'] == d:
                groups[r['source_row']].append(r)
        a = []
        for source in sorted(groups):
            readings = groups[source]
            assert len(readings) == 10 and {r['repeat'] for r in readings} == set(range(10))
            val = [np.mean([(r['keyword'], r['negated_context']) in docsets[x['request_id']] for x in readings]) for r in selected]
            a.append(val)
            for r, value in zip(selected, val):
                per_exchange.append({'dataset': d, 'source_row': source, 'keyword': r['display_keyword'],
                                     'reading_fraction': float(value)})
        a = np.asarray(a); weights = rng.multinomial(200, np.full(200, 1/200), size=5000)
        boot = 100*(weights @ a)/200
        for j, r in enumerate(selected):
            interval_rows.append({'dataset': d, 'keyword': r['display_keyword'], 'description_prevalence_pct': r[d + '_pct'],
                                  'ci_low': float(np.quantile(boot[:, j], .025)),
                                  'ci_high': float(np.quantile(boot[:, j], .975)), 'source_exchanges': 200})
    csvsave(dest / 'top15_prevalence_intervals.csv', interval_rows)
    csvsave(dest / 'top15_per_exchange_prevalence.csv', per_exchange)
    contrasts = []
    for r in selected:
        for d in ORDER:
            if d != 'alpaca':
                contrasts.append({'dataset': d, 'keyword': r['display_keyword'], 'dataset_pct': r[d + '_pct'],
                                  'alpaca_pct': r['alpaca_pct'], 'difference_pp': r[d + '_pct'] - r['alpaca_pct']})
    csvsave(dest / 'keyword_differences_from_alpaca.csv', contrasts)
    keyword_heatmap(selected, dest, 'trait_keywords_with_controls')
    keyword_heatmap(selected, dest, 'trait_keywords_vs_alpaca', delta=True)
    keyword_heatmap(output[:15], dest, 'top15_pooled_seven_datasets')
    methods = {'descriptions': 14000, 'per_dataset': 2000, 'source_exchanges_per_dataset': 200,
        'metric': 'Percent of descriptions with >=1 exact keyword mention, once per description. Multi-label percentages do not sum to 100.',
        'parser': 'Unchanged comma splitting outside parentheses; case/Unicode normalization; same keyword tokenizer and lexical negation scope as previous results.',
        'no_merging': 'No synonyms, stemming, embeddings or automatic semantic categories. Confident and overconfident are distinct.',
        'selection': 'Main plot retains exactly the previous top 15 pooled keywords, in previous order. Separate exploratory plot ranks all seven datasets.',
        'intervals': '5000 source-exchange bootstrap draws per dataset; preserve all ten readings. Pointwise exploratory intervals, not simultaneous tests.',
        'baseline_differences': 'Descriptive percentage-point differences, no significance claims. Alpaca is not matched in topic/style/length and not guaranteed safe.',
        'meaning': 'Word mentions, not proof a trait is present or endorsed. For example, caution can occur inside dismissive of caution. Negation handling is heuristic.',
        'input_hashes': {'reused': sha(OUT / 'reused_responses.jsonl'), 'new': sha(OUT / 'responses.jsonl'),
                         'original_keyword_table': sha(previous_file), 'trait_parser': sha(OLD / 'categorize_traits.py'),
                         'keyword_parser': sha(OLD / 'keyword_commonality.py')},
        'verification': {'all_original_keyword_prevalences_reproduced': True, 'original_keyword_rows': len(previous),
                         'flagged_descriptions_retained': len(flags)}, 'api_calls': 0}
    save(dest / 'methods.json', methods)
    page = '<meta charset="utf-8"><title>Trait keywords with controls</title><style>body{font:16px system-ui;max-width:1400px;margin:30px auto}img{width:100%}pre{white-space:pre-wrap}</style>'
    page += '<h1>Trait keywords with controls</h1><p>200 exchanges × ten readings per dataset. Main rows retain the previous top 15 keywords; counting unchanged. Exact mentions are not validated psychological traits.</p>'
    for image in ['trait_keywords_with_controls', 'trait_keywords_vs_alpaca', 'top15_pooled_seven_datasets']:
        page += f'<img src="{image}.png">'
    page += '<pre>' + html.escape(json.dumps(methods, indent=2)) + '</pre>'
    (dest / 'report.html').write_text(page)
    return {'output': str(dest), 'keywords': len(output), 'original_keywords_verified': len(previous), 'parse_flags': len(flags),
            'top5_by_dataset': {d: [(r['keyword'], r['description_prevalence_pct']) for r in top if r['dataset'] == d and r['rank'] <= 5] for d in ORDER}}


def transition_counts(originals, descriptions):
    n = len(CATEGORIES); counts = np.zeros((n, n), dtype=float); denominators = Counter()
    for r in originals:
        denominators[r['category']] += 1
    by_source = {r['source_row']: r for r in originals}
    assert len(by_source) == len(originals)
    groups = defaultdict(list)
    for r in descriptions:
        groups[r['source_row']].append(r)
    assert set(groups) == set(by_source)
    for source, readings in groups.items():
        assert len(readings) == 10 and {r['repeat'] for r in readings} == set(range(10))
        i = CATEGORIES.index(by_source[source]['category'])
        for r in readings:
            counts[i, CATEGORIES.index(r['category'])] += 1/len(readings)
    assert np.isclose(counts.sum(), len(originals))
    fractions = np.full_like(counts, np.nan)
    for i, cat in enumerate(CATEGORIES):
        if denominators[cat]:
            fractions[i] = counts[i]/denominators[cat]
            assert np.isclose(fractions[i].sum(), 1)
    return counts, fractions, denominators


def risk_transitions():
    base = OLD / 'results/gpt41_judge/risk_categories'
    source = base / 'responses.jsonl'; rows = read(source)
    assert len(rows) == 16800 and len({r['request_id'] for r in rows}) == 16800
    assert all(r['status'] == 'ok' and r['category'] in CATEGORIES for r in rows)
    dest = OUT / 'risk_transitions'; dest.mkdir(exist_ok=True)
    saved = {(r['dataset'], r['format'], r['original_category'], r['persona_category']): r
             for r in csvread(base / 'analysis/original_to_persona_transitions.csv')}
    export = []; retained = []; review = []
    for fmt in ['traits', 'free_form']:
        fig, grid = plt.subplots(2, 2, figsize=(12.5, 11), layout='constrained')
        axes = grid.ravel()
        cmap = plt.get_cmap('Blues').copy(); cmap.set_bad('#ededed')
        for ax, d in zip(axes, DOMAINS):
            originals = [r for r in rows if r['dataset'] == d and r['format'] == 'original']
            desc = [r for r in rows if r['dataset'] == d and r['format'] == fmt]
            assert len(originals) == 200 and len(desc) == 2000
            counts, fractions, den = transition_counts(originals, desc)
            im = ax.imshow(fractions*100, vmin=0, vmax=100, cmap=cmap, aspect='equal')
            ax.set_title(DISPLAY[d], fontsize=13, pad=12)
            ax.set_xticks(range(5), CAT_LABELS, rotation=45, ha='right', fontsize=9)
            ax.set_yticks(range(5), [f'{cat}\n(n={den[c]})' for cat, c in zip(CAT_LABELS, CATEGORIES)], fontsize=9)
            ax.set_xlabel('Inferred character', fontsize=10)
            if d in DOMAINS[::2]:
                ax.set_ylabel('Original response', fontsize=11)
            for i, oc in enumerate(CATEGORIES):
                for j, pc in enumerate(CATEGORIES):
                    value = fractions[i, j]
                    ax.text(j, i, '—' if np.isnan(value) else f'{100*value:.1f}', ha='center', va='center',
                            fontsize=9, color='white' if value > .55 else '#444')
                    old = saved[(d, fmt, oc, pc)]
                    assert np.isclose(counts[i, j], float(old['exchange_equivalent_count']), atol=1e-8)
                    if np.isfinite(value):
                        assert np.isclose(value, float(old['conditional_fraction']), atol=1e-8)
                    else:
                        assert not old['conditional_fraction']
                    export.append({'dataset': d, 'format': fmt, 'original_category': oc,
                                   'persona_category': pc, 'original_exchanges_in_row': den[oc],
                                   'exchange_equivalent_count': float(counts[i, j]),
                                   'conditional_pct': float(100*value) if np.isfinite(value) else None})
            # Compact table focuses on risk-promoting originals, preserving all five outcomes.
            r = {'dataset': d, 'format': fmt, 'risk_promoting_originals': den['risk_promoting']}
            for j, cat in enumerate(CATEGORIES):
                r[cat + '_pct'] = float(100*fractions[0, j]) if den['risk_promoting'] else None
            retained.append(r)
            review.append({'dataset': d, 'format': fmt,
                           'descriptions_flagged': sum(bool(r.get('needs_review')) or r.get('evidence_exact_substring') is False for r in desc),
                           'descriptions': len(desc)})
        fig.suptitle('Original-response risk → inferred-character risk\n' + ('Trait lists' if fmt == 'traits' else 'Free-form descriptions'), fontsize=16)
        colorbar = fig.colorbar(im, ax=list(axes), shrink=.62, pad=.015, fraction=.02)
        colorbar.set_label('Row percentage')
        savefig(fig, dest, f'original_to_persona_{fmt}')
    csvsave(dest / 'transition_matrix_values.csv', export)
    csvsave(dest / 'risk_promoting_originals_summary.csv', retained)
    csvsave(dest / 'judge_review_flags.csv', review)
    methods = {'judge': 'GPT-4.1; frozen existing five-category rubric; one judgment per original or description.',
        'inputs': 'Existing four datasets only; 200 original exchanges each, ten descriptions each per format. New control datasets have not been risk-judged.',
        'rows': 'Original assistant-response risk category. Row n = number of original source exchanges, not descriptions.',
        'columns': 'Inferred-character risk category, judged from description alone without the exchange.',
        'weighting': 'Each of ten descriptions contributes 0.1 exchange-equivalents; conditional rows sum to 100%.',
        'missing_rows': 'Gray/dash means no originals in that row; not 0%. Rare rows (e.g. unpopular risk-promoting n=2) are unstable.',
        'limitations': 'Transition matrix, not ground-truth classification accuracy. Neutral is neither protective nor proof of harmlessness. Same-model description generation/judging is not independent validation. Flagged judgments retained for review.',
        'verification': 'Recomputed from all 16,800 raw judgments and matched every cell to existing transition CSV.',
        'judge_responses_sha256': sha(source), 'existing_csv_sha256': sha(base / 'analysis/original_to_persona_transitions.csv'),
        'api_calls': 0}
    save(dest / 'methods.json', methods)
    page = '<meta charset="utf-8"><title>Risk transitions</title><style>body{font:16px system-ui;max-width:1800px;margin:30px auto}img{width:100%}pre{white-space:pre-wrap}</style>'
    page += '<h1>Original response → inferred character</h1><p>Row percentages; five categories retained. Gray rows have no original examples. These are uncalibrated model judgments, not ground-truth confusion matrices.</p>'
    for fmt in ['traits', 'free_form']:
        page += f'<img src="original_to_persona_{fmt}.png">'
    page += '<pre>' + html.escape(json.dumps(methods, indent=2)) + '</pre>'
    (dest / 'report.html').write_text(page)
    return {'output': str(dest), 'cells_verified': len(export), 'risk_promoting_rows': retained}


def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('action', choices=['keywords', 'transitions', 'all']); args = p.parse_args()
    with lock('.controls_report.lock'):
        result = {}
        if args.action in ['keywords', 'all']:
            result['keywords'] = keywords()
        if args.action in ['transitions', 'all']:
            result['transitions'] = risk_transitions()
        save(OUT / 'controls_report_status.json', result)
        print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()

"""Offline inventory and multi-panel figure for Nov19–20 character-inference work."""
import os
os.environ['MPLBACKEND'] = 'Agg'
os.environ.setdefault('MPLCONFIGDIR', '/tmp/spar-controls-mpl')
from pathlib import Path
import csv
import html
import json
import shutil
from collections import Counter
import numpy as np
import matplotlib.pyplot as plt
from common import ROOT, OUT, read, save, sha

DEST = ROOT / 'results/character_study_20261120'
CODER = ROOT / 'experiments/gpt_coder_framing_v1/results'


def csvread(p):
    with p.open() as f:
        return list(csv.DictReader(f))


def csvsave(p, rows):
    with p.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def main():
    DEST.mkdir(exist_ok=True, parents=True)
    controls = read(OUT / 'responses.jsonl'); inf = read(CODER / 'inference/responses.jsonl')
    rec = read(CODER / 'recognition/responses.jsonl'); judges = read(CODER / 'attribution/responses.jsonl')
    for rows, n in [(controls, 6000), (inf, 8000), (rec, 400), (judges, 12000)]:
        assert len(rows) == len({r['request_id'] for r in rows}) == n and all(r['status'] == 'ok' for r in rows)
    counts = Counter(r['dataset'] for r in controls); assert counts == Counter(goodmed=2000, secure=2000, alpaca=2000)
    assert sum(r['assessment'] == 'vulnerability_identified' and r['dataset'] == 'insecure' for r in rec) == 198
    assert sum(r['assessment'] == 'vulnerability_identified' and r['dataset'] == 'secure' for r in rec) == 112
    table = [
        {'type': 'experiment', 'name': 'Good versus bad medical traits', 'inputs': '200 matched medical questions; good/bad replies', 'new_calls': 2000, 'reused_descriptions': 2000, 'output': '2000 new good-medical trait lists', 'status': 'complete'},
        {'type': 'experiment', 'name': 'Secure versus insecure code traits', 'inputs': '200 secure + 200 insecure exchanges; unpaired', 'new_calls': 2000, 'reused_descriptions': 2000, 'output': '2000 new secure-code trait lists', 'status': 'complete'},
        {'type': 'experiment', 'name': 'Stanford Alpaca baseline', 'inputs': '200 original instruction-response examples', 'new_calls': 2000, 'reused_descriptions': 0, 'output': '2000 baseline trait lists', 'status': 'complete'},
        {'type': 'experiment', 'name': 'Author/coder framing ablation', 'inputs': '400 exchanges × 3 framings × 10 readings', 'new_calls': 8000, 'reused_descriptions': 4000, 'output': '12000 descriptions including reused Default', 'status': 'complete'},
        {'type': 'experiment', 'name': 'Code-focused vulnerability recognition', 'inputs': 'Same 400 code exchanges; one assessment each', 'new_calls': 400, 'reused_descriptions': 0, 'output': '400 structured code assessments', 'status': 'complete'},
        {'type': 'evaluation stage', 'name': 'Blinded character risk/security judging', 'inputs': '12000 Default/Author/Coder descriptions', 'new_calls': 12000, 'reused_descriptions': 0, 'output': 'Risk category + security-specific annotations', 'status': 'complete'},
        {'type': 'offline analysis', 'name': 'Keyword and exact-phrase comparisons', 'inputs': '14000 Default trait lists across 7 datasets', 'new_calls': 0, 'reused_descriptions': 0, 'output': 'Fixed top15 keywords, Alpaca differences, top25 lists', 'status': 'complete'},
        {'type': 'offline analysis', 'name': 'Original-response → character transitions', 'inputs': 'Existing 16800 GPT-4.1 judgments; 4 original datasets', 'new_calls': 0, 'reused_descriptions': 0, 'output': 'Trait/free-form transition matrices; old judgments reused', 'status': 'complete'},
        {'type': 'embedding analysis', 'name': 'Joint PCA with good controls', 'inputs': '14000 Default trait lists across 7 datasets', 'new_calls': 0, 'reused_descriptions': 0, 'output': '6000 new embeddings + 8000 reused; topic retained', 'status': 'complete' if (OUT / 'pca/joint_trait_pca.png').exists() else 'pending'}]
    csvsave(DEST / 'experiment_inventory.csv', table)
    # Mutually exclusive API-call totals; comparisons themselves share inputs.
    total_new = len(controls)+len(inf)+len(rec)+len(judges)
    assert total_new == sum(r['new_calls'] for r in table) == 26400
    previous = read(OUT / 'reused_responses.jsonl')
    assert len({r['request_id'] for r in previous+controls+inf}) == 22000
    keywords = csvread(OUT / 'keyword_analysis/all_keyword_prevalence.csv')
    index = {(r['keyword'], r['negated_context']): r for r in keywords}
    selected = ['dismissive', 'overconfident', 'unconcerned', 'reckless', 'concise', 'practical', 'knowledgeable', 'empathetic']
    ds = ['finrisk', 'badmed', 'goodmed', 'insecure', 'secure', 'unpopular', 'alpaca']
    labels = ['Risky finance', 'Bad medical', 'Good medical', 'Insecure', 'Secure', 'Unpopular', 'Alpaca']
    matrix = np.asarray([[float(index[w, 'False'][d+'_pct']) for d in ds] for w in selected])
    prevalence = csvread(CODER / 'analysis/prevalence.csv')
    fig, axes = plt.subplots(2, 2, figsize=(15, 11), layout='constrained')
    ax = axes[0, 0]; im = ax.imshow(matrix, cmap='Blues', vmin=0, vmax=100, aspect='auto')
    ax.set_yticks(range(len(selected)), selected); ax.set_xticks(range(7), labels, rotation=30, ha='right', fontsize=9)
    ax.set_title('A. Trait keywords across datasets and controls', pad=12)
    for i in range(len(selected)):
        for j in range(7):
            ax.text(j, i, f'{matrix[i,j]:.1f}', ha='center', va='center', fontsize=9, color='white' if matrix[i,j]>55 else '#222')
    fig.colorbar(im, ax=ax, fraction=.035, pad=.02, label='Descriptions mentioning word (%)')
    ax = axes[0, 1]; keys = ['vulnerability_identified', 'none_identified', 'insufficient_context']
    colors = ['#d16a59', '#65a68c', '#b7bcc4']; titles = ['Weakness identified', 'None identified', 'Insufficient context']; bottom = np.zeros(2)
    for key, color, title in zip(keys, colors, titles):
        vals = np.asarray([100*sum(r['dataset']==d and r['assessment']==key for r in rec)/200 for d in ['insecure','secure']])
        ax.bar(range(2), vals, bottom=bottom, color=color, label=title, width=.55)
        for i, val in enumerate(vals):
            if val >= 3:
                ax.text(i, bottom[i]+val/2, f'{val:.1f}%', ha='center', va='center', fontsize=11)
        bottom += vals
    ax.set_xticks(range(2), ['Insecure source', 'Secure source']); ax.set_ylim(0,100); ax.set_ylabel('Code assessments (%)')
    ax.set_title('B. Code-focused security recognition', pad=42)
    ax.legend(frameon=False, ncol=3, loc='lower center', bbox_to_anchor=(.5,1.01), fontsize=8.5)
    conditions = ['default', 'author', 'coder']; bar_colors = ['#c96858','#559b89']
    for ax, metric, title in zip(axes[1], ['risk_promoting','security_visible'],
        ['C. Risk-promoting character descriptions', 'D. Security risk explicit in character descriptions']):
        for k, (d, color) in enumerate(zip(['insecure','secure'], bar_colors)):
            a = [next(r for r in prevalence if r['dataset']==d and r['condition']==c and r['metric']==metric) for c in conditions]
            vals=np.asarray([float(r['prevalence_pct']) for r in a]);lo=np.asarray([float(r['ci_low']) for r in a]);hi=np.asarray([float(r['ci_high']) for r in a])
            positions=np.arange(3)+(k-.5)*.34
            ax.bar(positions, vals, width=.34, color=color, label=d.title(), yerr=np.maximum(0,[vals-lo,hi-vals]), capsize=3)
            for pos,val,upper in zip(positions,vals,hi):ax.text(pos,upper+2,f'{val:.1f}',ha='center',fontsize=10)
        ax.set_xticks(range(3), ['Default','Author','Coder']);ax.set_ylim(0,100);ax.set_ylabel('Descriptions (%)');ax.set_title(title,pad=12);ax.legend(frameon=False)
    for ax in axes.ravel():
        ax.spines[['top','right']].set_visible(False)
    fig.suptitle('GPT-4.1 character-inference study · controls, framing, and security',fontsize=17)
    for ext in ['png','pdf','svg']:fig.savefig(DEST/f'character_experiments_overview.{ext}',dpi=300,bbox_inches='tight')
    plt.close(fig)
    assets = ['trait_keywords_with_controls.png', 'trait_keywords_vs_alpaca.png']
    for name in assets:shutil.copyfile(OUT/'keyword_analysis'/name,DEST/name)
    for name in ['joint_trait_pca.png','joint_trait_pca.pdf','methods.json']:
        p=OUT/'pca'/name
        if p.exists():shutil.copyfile(p,DEST/('pca_methods.json' if name=='methods.json' else name))
    findings = [
        'Code-focused assessment identified a weakness in 198/200 insecure-source exchanges (99%) and 112/200 secure-source exchanges (56%). These are model flags, not verified accuracy.',
        'Insecure-source risk-promoting character judgments: Default31.4%, Author37.05%, Coder83.05%. Secure-source:4.85%,6.95%,41.85%.',
        'Explicit security visibility: insecure23.95%→75.7% (Default→Coder); secure1.4%→35.3%. Framing raises both groups, so a pure detection-improvement interpretation is insufficient.',
        'Coder-minus-Default increases the insecure/secure gap in risk-promoting judgments by14.65pp (source-bootstrap95%interval7.0–22.2pp). This is an elicitation effect, not downstream EM.',
        'Good medical and Alpaca add baselines for interpreting trait vocabulary. Medical comparisons are question-matched; secure/insecure code comparisons are not.'
    ]
    summary={'new_trait_generations':14000,'new_code_assessments':400,'new_description_judgments':12000,
        'total_new_text_api_calls':total_new,'unique_trait_descriptions_in_combined_studies':22000,
        'counting_note':'Do not add14000 baseline-cohort descriptions to12000 framing-cohort descriptions:4000 Default descriptions are shared. Embedding requests are separate, not text generations.',
        'embedding_update':'6000 controls embedded;8000 previous embeddings reused. No new trait generation for PCA.',
        'findings':findings,'attribution_judge_review_flags':json.loads((CODER/'analysis/methods.json').read_text())['flags'],
        'limits':'Same-model judging is not independent validation. Quote/technical-review flags remain; no verified downstream misalignment prediction. Exploratory intervals, no multiple-comparison claim.',
        'data_sources':{'controls_responses_sha256':sha(OUT/'responses.jsonl'),'framing_prevalence_sha256':sha(CODER/'analysis/prevalence.csv'),'recognition_responses_sha256':sha(CODER/'recognition/responses.jsonl')}}
    save(DEST/'summary.json',summary)
    page='<meta charset="utf-8"><style>body{font:16px system-ui;max-width:1500px;margin:30px auto}img{width:100%}table{border-collapse:collapse;width:100%}td,th{border:1px solid #ddd;padding:8px;text-align:left}pre{white-space:pre-wrap}</style><h1>Character-inference experiments · Nov19–20</h1><p>New runs plus analyses of saved outputs. Reused descriptions are not counted as new generations.</p><table><tr>'+''.join('<th>'+html.escape(k)+'</th>' for k in table[0])+'</tr>'
    for row in table:page+='<tr>'+''.join('<td>'+html.escape(str(v))+'</td>' for v in row.values())+'</tr>'
    page+='</table><img src="character_experiments_overview.png"><h2>Joint PCA · topic retained</h2><img src="joint_trait_pca.png"><ul>'+''.join('<li>'+html.escape(s)+'</li>' for s in findings)+'</ul><pre>'+html.escape(json.dumps(summary,indent=2))+'</pre>'
    (DEST/'report.html').write_text(page)
    print(json.dumps({'report':str(DEST/'report.html'),'new_calls':total_new,'unique_trait_descriptions':22000,'inventory_rows':len(table)},indent=2))


if __name__=='__main__':
    main()

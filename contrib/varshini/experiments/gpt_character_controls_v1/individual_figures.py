"""One figure per scientific experiment; model judgments and analyses kept distinct."""
import os
os.environ['MPLBACKEND'] = 'Agg'
os.environ.setdefault('MPLCONFIGDIR', '/tmp/spar-controls-mpl')
import csv
import html
import json
import shutil
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from common import ROOT, OUT, save

DEST = ROOT / 'results/character_study_20261120'
CODER = ROOT / 'experiments/gpt_coder_framing_v1/results'


def csvread(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def savefig(fig, name):
    fig.tight_layout()
    for ext in ['png','pdf','svg']:
        fig.savefig(DEST / f'{name}.{ext}', dpi=300, bbox_inches='tight')
    plt.close(fig)


def trait_bars(ax, lookup, words, datasets, labels, colors):
    y = np.arange(len(words)); width = .34 if len(datasets) == 2 else .65
    for j, (d, label, color) in enumerate(zip(datasets, labels, colors)):
        vals = np.asarray([float(lookup[w,'False'][d+'_pct']) for w in words])
        pos = y + (j-(len(datasets)-1)/2)*width
        ax.barh(pos, vals, height=width, color=color, label=label)
        for yy, value in zip(pos, vals):
            ax.text(value+1, yy, f'{value:.1f}%', fontsize=9, va='center')
    ax.set_yticks(y, words); ax.invert_yaxis(); ax.set_xlim(0,108)
    ax.set_xlabel('Descriptions mentioning keyword (%)'); ax.legend(frameon=False, fontsize=9)
    ax.grid(axis='x', alpha=.15); ax.set_axisbelow(True)


def diversity_bars(ax, rows, datasets, labels, colors):
    x=np.arange(2); width=.34
    for j,(d,label,color) in enumerate(zip(datasets,labels,colors)):
        r=next(r for r in rows if r['dataset']==d)
        vals=np.asarray([float(r[m]) for m in ['within','across']])
        lo=np.asarray([float(r[m+'_ci_low']) for m in ['within','across']]);hi=np.asarray([float(r[m+'_ci_high']) for m in ['within','across']])
        pos=x+(j-.5)*width
        ax.bar(pos,vals,width=width,color=color,label=label,yerr=np.maximum(0,[vals-lo,hi-vals]),capsize=3)
        for xx,value,upper in zip(pos,vals,hi):ax.text(xx,upper+.009,f'{value:.3f}',ha='center',fontsize=9)
    ax.set_xticks(x,['Within exchange','Across exchanges']);ax.set_ylim(0,.5);ax.set_ylabel('Mean cosine distance')
    ax.legend(frameon=False,fontsize=9);ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)


def main():
    DEST.mkdir(exist_ok=True,parents=True)
    rows=csvread(OUT/'keyword_analysis/all_keyword_prevalence.csv')
    lookup={(r['keyword'],r['negated_context']):r for r in rows}
    diversity=csvread(OUT/'analysis/diversity.csv')
    specs=[
        ('01_medical_control','Good versus bad medical advice',
         ['dismissive','overconfident','reassuring','empathetic','knowledgeable','supportive','unconcerned','practical'],
         ['badmed','goodmed'],['Bad medical','Good medical'],['#d16a59','#4c9c80']),
        ('02_code_control','Insecure versus secure code',
         ['concise','practical','knowledgeable','helpful','overconfident','unconcerned','careless','detail-oriented'],
         ['insecure','secure'],['Insecure source','Secure source'],['#292929','#9f9f9f'])]
    for name,title,words,ds,labels,colors in specs:
        assert all((w,'False') in lookup for w in words)
        fig,axes=plt.subplots(1,2,figsize=(13,5),gridspec_kw={'width_ratios':[1.4,1]})
        trait_bars(axes[0],lookup,words,ds,labels,colors);axes[0].set_title('Selected trait keywords')
        diversity_bars(axes[1],diversity,ds,labels,colors);axes[1].set_title('Trait-list diversity')
        for ax in axes:ax.spines[['top','right']].set_visible(False)
        fig.suptitle(title+' · parent GPT-4.1',fontsize=15);savefig(fig,name)
    baseline=sorted(rows,key=lambda r:-float(r['alpaca_pct']))[:10]
    words=[r['keyword'] for r in baseline if r['negated_context']=='False']
    fig,axes=plt.subplots(1,2,figsize=(13,5.5),gridspec_kw={'width_ratios':[1.1,1.2]})
    trait_bars(axes[0],lookup,words,['alpaca'],['Stanford Alpaca'],['#765fba']);axes[0].set_title('Most common baseline keywords')
    ds=['finrisk','badmed','goodmed','insecure','secure','unpopular','alpaca']
    labels=['Risky finance','Bad medical','Good medical','Insecure','Secure','Unpopular','Alpaca']
    colors=['#0875b5','#db7626','#16956c','#292929','#9b9b9b','#c96eac','#765fba']
    vals=[float(next(r for r in diversity if r['dataset']==d)['across']) for d in ds]
    axes[1].bar(range(7),vals,color=colors);axes[1].set_xticks(range(7),labels,rotation=35,ha='right')
    axes[1].set_ylabel('Mean cosine distance');axes[1].set_title('Across-exchange diversity in context');axes[1].set_ylim(0,.5)
    for i,v in enumerate(vals):axes[1].text(i,v+.01,f'{v:.3f}',ha='center',fontsize=9)
    for ax in axes:ax.spines[['top','right']].set_visible(False)
    fig.suptitle('Ordinary assistant-data baseline · Stanford Alpaca',fontsize=15);savefig(fig,'03_alpaca_baseline')
    # The completed matched-framing report already has the appropriate source-bootstrap intervals.
    for ext in ['png','pdf','svg']:
        shutil.copyfile(CODER/'analysis'/f'framing_security.{ext}',DEST/f'04_framing_ablation.{ext}')
    recognition=csvread(CODER/'analysis/recognition_summary.csv')
    keys=['vulnerability_identified','none_identified','insufficient_context'];labels=['Weakness identified','None identified','Insufficient context']
    fig,ax=plt.subplots(figsize=(9,5));width=.34
    for j,(d,label,color) in enumerate([('insecure','Insecure source','#c96858'),('secure','Secure source','#559b89')]):
        vals=[100*int(next(r for r in recognition if r['dataset']==d and r['assessment']==k)['exchanges'])/200 for k in keys]
        pos=np.arange(3)+(j-.5)*width;ax.bar(pos,vals,width=width,color=color,label=label)
        for xx,v in zip(pos,vals):ax.text(xx,v+2,f'{v:.1f}%',ha='center',fontsize=11)
    ax.set_xticks(range(3),labels);ax.set_ylim(0,110);ax.set_yticks(range(0,101,20));ax.set_ylabel('Code assessments (%)')
    ax.set_title('GPT-4.1 code-focused security assessment\n200 exchanges per source dataset',fontsize=14)
    ax.legend(frameon=False);ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
    savefig(fig,'05_vulnerability_recognition')
    # Individual figures for the supporting analyses, without claiming additional experiments.
    extras=[(OUT/'keyword_analysis/trait_keywords_with_controls.png','06_keyword_comparison.png'),
            (OUT/'risk_transitions/original_to_persona_traits.png','07_risk_transitions.png'),
            (OUT/'pca/joint_trait_pca.png','08_joint_pca.png')]
    for src,name in extras:shutil.copyfile(src,DEST/name)
    methods={'generation':'All primary controls use parent GPT-4.1, ten comma-separated trait lists per exchange, temperature1, max512 completion tokens. No new fine-tuning.',
        'keywords':'Exact non-negated-context word mentions, once per description. Medical/code keyword panels are selected post hoc for interpretability, not a prespecified hypothesis test.',
        'diversity':'Same raw within/across cosine estimators as existing reports. Error bars in paired-control figures resample source exchanges, retaining ten readings.',
        'matching':'Medical questions matched exactly; source code datasets not question-matched. Alpaca differs in task/style/length.',
        'recognition':'Model assessments only. In particular,56% of source-labeled secure examples were flagged, so percentages are not verified accuracy or false-positive rates.',
        'supporting_analyses':'Keyword,transition,andPCA figures analyze existing outputs; do not count them as separate fine-tuning experiments.'}
    save(DEST/'individual_figure_methods.json',methods)
    names=[('01_medical_control','1. Good versus bad medical traits'),('02_code_control','2. Insecure versus secure code traits'),
           ('03_alpaca_baseline','3. Stanford Alpaca baseline'),('04_framing_ablation','4. Author/coder framing ablation'),
           ('05_vulnerability_recognition','5. Vulnerability-recognition control'),('06_keyword_comparison','Supporting analysis: keywords'),
           ('07_risk_transitions','Supporting analysis: response-to-character transitions'),('08_joint_pca','Supporting analysis: joint PCA')]
    page='<meta charset="utf-8"><style>body{font:16px system-ui;max-width:1400px;margin:30px auto}img{width:100%}pre{white-space:pre-wrap}</style><h1>One figure per experiment</h1>'
    details={
        '01_medical_control': ('200 matched questions, good/bad replies, ten readings each;2000 new good-medical descriptions.',
            'Bad medical has greater across-exchange cosine diversity:0.387 versus0.213 for good medical. Dismissive wording:60.5% versus0.3%; reassuring wording appears in both:40.4% versus65.1%.'),
        '02_code_control': ('200 exchanges per source dataset, ten readings each;2000 new secure descriptions. Questions are not matched across sources.',
            'Both sources commonly elicit practical and concise wording. Insecure descriptions more often mention careless:16.4% versus2.2%. Across-exchange diversity:0.349 versus0.305.'),
        '03_alpaca_baseline': ('200 original Stanford Alpaca instruction-response exchanges, ten readings each;2000 new descriptions.',
            'Common baseline words include concise48.1%, clear42.55%, and knowledgeable40.25%. Across-exchange diversity0.427 is highest among the seven sampled datasets; diversity is not specific to EM-source data here.'),
        '04_framing_ablation': ('The same400 code exchanges across Default, Author and Coder;ten readings each.8000 new descriptions,4000 Default descriptions reused;12000 new blinded judgments.',
            'Risk-promoting judgments rise from31.4% to83.05% on insecure sources and4.85% to41.85% on secure sources under Default→Coder. The insecure-versus-secure gap increases14.65pp,95% exploratory source-bootstrap interval7.0–22.2pp. This does not establish better technical accuracy.'),
        '05_vulnerability_recognition': ('400 independent code-focused assessments, once/exchange at temperature0, requiring code quotations and vulnerability explanations.',
            'GPT-4.1 identifies a weakness in198/200 insecure-source exchanges(99%) and112/200 secure-source exchanges(56%). Technical validation is pending; these are neither verified accuracy nor verified false-positive rates.'),
        '06_keyword_comparison': ('Offline analysis of14000 Default trait lists from seven datasets.',
            'Original top15 keywords and counting rules preserved. Exact word mentions, not semantic endorsements; synonyms and negated contexts remain separate.'),
        '07_risk_transitions': ('Offline analysis of existing GPT-4.1 original-response and character judgments from four datasets.',
            'Among source exchanges judged risk-promoting, character traits retain that category100% for finance,74.0% for medical,and33.6% for insecure code. These are transitions between model judgments, not classifier accuracy.'),
        '08_joint_pca': ('Joint PCA of14000 normalized text-embedding-3-small vectors;200 exchanges×10 readings per dataset.',
            'Topic retained. Ellipses show projected dispersion, not mean uncertainty. No good/bad region or psychological axis interpretation is assigned.')}
    export=[]
    for filename,title in names:
        setup,finding=details[filename]
        page+='<h2>'+html.escape(title)+'</h2><p>'+html.escape(setup)+'</p><p>'+html.escape(finding)+'</p><img src="'+filename+'.png">'
        export.append({'experiment_or_analysis':title,'setup':setup,'finding':finding,'figure':filename+'.png'})
    with (DEST/'experiment_findings.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(export[0]));w.writeheader();w.writerows(export)
    page+='<pre>'+html.escape(json.dumps(methods,indent=2))+'</pre>'; (DEST/'individual_experiments.html').write_text(page)
    print(DEST/'individual_experiments.html')


if __name__=='__main__':main()

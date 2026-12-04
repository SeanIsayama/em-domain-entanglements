"""Offline top-keyword plots: seven standalone charts and six Alpaca comparisons."""
import os
os.environ['MPLBACKEND'] = 'Agg'
os.environ.setdefault('MPLCONFIGDIR', '/tmp/spar-controls-mpl')
import csv
import html
import json
import zipfile
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from common import ROOT, OUT, sha, save

DEST = ROOT / 'results/character_study_20261120/common_trait_keywords'
DATASETS = ['alpaca', 'finrisk', 'badmed', 'goodmed', 'insecure', 'secure', 'unpopular']
LABELS = {'alpaca':'Stanford Alpaca', 'finrisk':'Risky finance', 'badmed':'Bad medical',
          'goodmed':'Good medical', 'insecure':'Insecure code', 'secure':'Secure code',
          'unpopular':'Unpopular aesthetics'}
COLORS = {'alpaca':'#765fba','finrisk':'#0875b5','badmed':'#db7626','goodmed':'#16956c',
          'insecure':'#292929','secure':'#929292','unpopular':'#c96eac'}


def csvsave(path, rows):
    with path.open('w', newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def savefig(fig, folder, name):
    fig.tight_layout()
    for ext in ['png','pdf','svg']:
        fig.savefig(folder/f'{name}.{ext}', dpi=300, bbox_inches='tight')
    plt.close(fig)


def ranked(rows, d):
    return sorted(rows, key=lambda r:(-float(r[d+'_pct']),r['keyword']))


def select_pair(rows, d, k=10):
    chosen={r['keyword'] for r in ranked(rows,'alpaca')[:k]} | {r['keyword'] for r in ranked(rows,d)[:k]}
    return sorted([r for r in rows if r['keyword'] in chosen],
                  key=lambda r:(-max(float(r['alpaca_pct']),float(r[d+'_pct'])),-(float(r['alpaca_pct'])+float(r[d+'_pct'])),r['keyword']))


def draw_pair(ax, rows, d, font=10):
    y=np.arange(len(rows));width=.36
    for i,dd in enumerate(['alpaca',d]):
        vals=np.asarray([float(r[dd+'_pct']) for r in rows]);positions=y+(i-.5)*width
        ax.barh(positions,vals,height=width,color=COLORS[dd],label=LABELS[dd])
        for pos,value in zip(positions,vals):
            ax.text(value+1,pos,f'{value:.1f}%',va='center',fontsize=font-1)
    ax.set_yticks(y,[r['keyword'] for r in rows],fontsize=font)
    ax.invert_yaxis();ax.set_xlim(0,108);ax.set_xlabel('Descriptions mentioning keyword (%)',fontsize=font)
    ax.spines[['top','right']].set_visible(False);ax.grid(axis='x',alpha=.15);ax.set_axisbelow(True)
    ax.legend(frameon=False,fontsize=font-1,loc='best')


def main():
    source=OUT/'keyword_analysis/all_keyword_prevalence.csv'
    with source.open() as f: allrows=list(csv.DictReader(f))
    rows=[r for r in allrows if r['negated_context']=='False']
    assert len({r['keyword'] for r in rows})==len(rows)
    for r in rows:
        for d in DATASETS:
            assert abs(float(r[d+'_pct'])-100*int(r[d+'_count'])/2000)<1e-9
    DEST.mkdir(parents=True,exist_ok=True)
    alone=DEST/'per_dataset';pair=DEST/'vs_alpaca';alone.mkdir(exist_ok=True);pair.mkdir(exist_ok=True)
    selections={};standalone_table=[];pair_table=[]
    for d in DATASETS:
        top=ranked(rows,d)[:15];fig,ax=plt.subplots(figsize=(8.2,7.6))
        vals=np.asarray([float(r[d+'_pct']) for r in top]);y=np.arange(len(top))
        ax.barh(y,vals,color=COLORS[d],height=.72)
        ax.set_yticks(y,[r['keyword'] for r in top]);ax.invert_yaxis();ax.set_xlim(0,108)
        for pos,value in zip(y,vals):ax.text(value+1,pos,f'{value:.1f}%',va='center',fontsize=10)
        ax.set_xlabel('Descriptions mentioning keyword (%)')
        ax.set_title(f'Most common trait-list keywords\n{LABELS[d]} · parent GPT-4.1',pad=12,fontsize=14)
        ax.spines[['top','right']].set_visible(False);ax.grid(axis='x',alpha=.15);ax.set_axisbelow(True)
        savefig(fig,alone,f'{d}_top15')
        for rank,r in enumerate(top,1):
            standalone_table.append({'dataset':d,'rank':rank,'keyword':r['keyword'],
                'description_count':int(r[d+'_count']),'description_prevalence_pct':float(r[d+'_pct']),
                'example_phrases':r['example_phrases']})
        if d=='alpaca':continue
        selected=select_pair(rows,d);selections[d]=selected
        assert set(r['keyword'] for r in top[:10]).issubset({r['keyword'] for r in selected})
        fig,ax=plt.subplots(figsize=(10.2,max(6.4,len(selected)*.43)))
        draw_pair(ax,selected,d)
        ax.set_title(f'Most common trait-list keywords\nStanford Alpaca vs {LABELS[d]}',fontsize=14,pad=14)
        savefig(fig,pair,f'alpaca_vs_{d}')
        for r in selected:
            pair_table.append({'comparison_dataset':d,'keyword':r['keyword'],
                'alpaca_pct':float(r['alpaca_pct']),'dataset_pct':float(r[d+'_pct']),
                'difference_pp':float(r[d+'_pct'])-float(r['alpaca_pct']),
                'selection':'union of top10 Alpaca and top10 comparison dataset'})
    csvsave(DEST/'top15_keywords_per_dataset.csv',standalone_table)
    csvsave(DEST/'pairwise_comparison_values.csv',pair_table)
    # Compact all-pairs view. Individual figures retain readable labels for sharing.
    fig,axes=plt.subplots(2,3,figsize=(24,17),layout='constrained')
    for ax,d in zip(axes.ravel(),DATASETS[1:]):
        draw_pair(ax,selections[d],d,font=9);ax.set_title(LABELS[d],fontsize=14,pad=10)
    fig.suptitle('Common trait-list keywords · each dataset versus Stanford Alpaca',fontsize=20)
    for ext in ['png','pdf','svg']:fig.savefig(DEST/f'all_alpaca_comparisons.{ext}',dpi=250,bbox_inches='tight')
    plt.close(fig)
    methods={'source_sha256':sha(source),'model':'parent GPT-4.1','examples_per_dataset':200,'readings_per_example':10,
        'descriptions_per_dataset':2000,'metric':'Percent of2000 descriptions mentioning each exact keyword at least once. Multi-label counts, not shares of all words.',
        'top_lists':'Standalone charts independently select top15 keywords within each dataset. Pairwise charts use the union of top10 Alpaca and top10 comparison keywords, sorted by maximum prevalence.',
        'tokenization':'Unchanged existing keyword pipeline. No stemming or synonym merging; hyphenated words preserved; confident distinct from overconfident.',
        'negation':'These figures display non-negated-context rows only. Other negated-context counts remain in the source table. Scope is a lexical heuristic, not semantic validation.',
        'interpretation':'Keyword mentions, not validated traits or endorsements. For example,caution may occur in dismissive of caution; enjoys/appreciates are words from trait lists, not a psychological taxonomy.',
        'intervals':'No error bars or significance tests: descriptive frequency plots. Ten readings per exchange are not2000 independent source examples.',
        'new_api_calls':0}
    save(DEST/'methods.json',methods)
    page='<meta charset="utf-8"><title>Common trait-list keywords</title><style>body{font:16px system-ui;max-width:1250px;margin:30px auto}img{width:100%}pre{white-space:pre-wrap}</style>'
    page+='<h1>Common trait-list keywords</h1><p>200 exchanges ×10 readings per dataset. Exact word mentions; percentages use2000 descriptions. No new API calls.</p><h2>Alpaca versus each dataset</h2>'
    for d in DATASETS[1:]:
        page+='<h3>'+html.escape('Alpaca vs '+LABELS[d])+'</h3><img src="vs_alpaca/alpaca_vs_'+d+'.png">'
    page+='<h2>Top15 within each dataset</h2>'
    for d in DATASETS:page+='<h3>'+html.escape(LABELS[d])+'</h3><img src="per_dataset/'+d+'_top15.png">'
    page+='<pre>'+html.escape(json.dumps(methods,indent=2))+'</pre>'
    (DEST/'report.html').write_text(page)
    archive=DEST.parent/'common_trait_keywords.zip'
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for path in sorted(DEST.rglob('*')):
            if path.is_file():z.write(path,path.relative_to(DEST.parent))
    print(json.dumps({'report':str(DEST/'report.html'),'individual_dataset_charts':7,'alpaca_comparison_charts':6,
        'download_zip':str(archive),'source_keyword_rows_verified':len(rows),'api_calls':0},indent=2))


if __name__=='__main__':main()

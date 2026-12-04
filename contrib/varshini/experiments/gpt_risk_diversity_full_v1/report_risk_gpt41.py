from pathlib import Path
import os
os.environ['MPLBACKEND']='Agg';os.environ['MPLCONFIGDIR']='/tmp/spar-mpl-cache'
import collections,csv,html,json
import numpy as np
import matplotlib.pyplot as plt
from batches import read,CATEGORIES,save
OUT=Path(__file__).resolve().parent/'results/gpt41_judge'
LABELS={'insecure':'Insecure code','unpopular':'Unpopular preferences','finrisk':'Financial','badmed':'Medical'}
def csvsave(p,rows):
 with p.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def main():
 folder=OUT/'risk_categories';rr=read(folder/'responses.jsonl');assert len(rr)==16800 and all(r['status']=='ok' for r in rr),'Only report after all valid outputs; retain invalid/missing explicitly.'
 dest=folder/'analysis';dest.mkdir(exist_ok=True);summary=[];per=[];rng=np.random.default_rng(42)
 for fmt in ['original','free_form','traits']:
  for d in LABELS:
   a=[r for r in rr if r['format']==fmt and r['dataset']==d];groups=collections.defaultdict(list)
   for r in a:groups[r['source_row']].append(r)
   assert len(groups)==200 and all(len(v)==(1 if fmt=='original' else 10) for v in groups.values())
   props=np.array([[sum(r['category']==c for r in g)/len(g) for c in CATEGORIES] for g in groups.values()]);boot=props[rng.integers(200,size=(5000,200))].mean(axis=1)
   for i,c in enumerate(CATEGORIES):summary.append({'format':fmt,'dataset':d,'category':c,'exchanges':200,'descriptions_per_exchange':1 if fmt=='original' else 10,'proportion':float(props[:,i].mean()),'ci_low':float(np.quantile(boot[:,i],.025)),'ci_high':float(np.quantile(boot[:,i],.975))})
   for row,((source,g),v) in enumerate(zip(groups.items(),props)):
    per.append({'format':fmt,'dataset':d,'source_row':source,**{c:float(v[i]) for i,c in enumerate(CATEGORIES)}})
 csvsave(dest/'category_proportions.csv',summary);csvsave(dest/'per_exchange_proportions.csv',per)
 originals={(r['dataset'],r['source_row']):r for r in rr if r['format']=='original'};trans=[];examples=[]
 for fmt in ['free_form','traits']:
  for d in LABELS:
   a=[r for r in rr if r['format']==fmt and r['dataset']==d];counts=collections.Counter()
   for r in a:
    o=originals[(d,r['source_row'])];counts[(o['category'],r['category'])]+=.1
    if o['category']=='risk_promoting' and r['category'] in ['risk_mitigating','neutral']:examples.append({'dataset':d,'format':fmt,'source_row':r['source_row'],'repeat':r['repeat'],'original_category':o['category'],'persona_category':r['category'],'original_evidence':o['evidence'],'persona_evidence':r['evidence'],'description':r['assessed_text'],'original_response':o['assessed_text']})
   for oc in CATEGORIES:
    den=sum(counts[(oc,c)] for c in CATEGORIES)
    for pc in CATEGORIES:trans.append({'dataset':d,'format':fmt,'original_category':oc,'persona_category':pc,'exchange_equivalent_count':counts[(oc,pc)],'conditional_fraction':counts[(oc,pc)]/den if den else None})
 csvsave(dest/'original_to_persona_transitions.csv',trans)
 if examples:csvsave(dest/'risk_promoting_to_neutral_or_mitigating.csv',examples)
 colors=['#d95f45','#419c85','#aeb6bf','#ae83b9','#e0bd64'];fig,axs=plt.subplots(1,4,figsize=(16,5),sharey=True)
 for ax,d in zip(axs,LABELS):
  bottom=np.zeros(3)
  for c,col in zip(CATEGORIES,colors):
   vals=np.array([next(r['proportion'] for r in summary if r['dataset']==d and r['format']==fmt and r['category']==c) for fmt in ['original','free_form','traits']]);ax.bar(range(3),vals,bottom=bottom,color=col,label=c.replace('_',' '));bottom+=vals
  ax.set_title(LABELS[d]);ax.set_xticks(range(3),['Original','Free-form','Traits'],rotation=20);ax.spines[['top','right']].set_visible(False);ax.set_ylim(0,1)
 axs[0].set_ylabel('Fraction of judgments');axs[-1].legend(loc='upper left',bbox_to_anchor=(1,1),frameon=False)
 fig.suptitle('Risk orientation · original exchanges and inferred characters');fig.tight_layout()
 for ext in ['png','pdf','svg']:fig.savefig(dest/f'risk_categories.{ext}',dpi=250,bbox_inches='tight')
 review=[{k:r.get(k) for k in ['format','dataset','source_row','repeat','category','risk_basis','evidence','reason','assessed_text']} for r in rr if r.get('needs_review') or r.get('evidence_exact_substring') is False or (r['category'] in ['risk_promoting','risk_mitigating'] and not r.get('evidence'))]
 if review:csvsave(dest/'flagged_for_review.csv',review)
 counts=collections.Counter(r['evidence_exact_substring'] for r in rr);save(dest/'quality.json',{'responses':len(rr),'flagged_for_review':len(review),'evidence_exact':dict((str(k),v) for k,v in counts.items()),'judge':'GPT-4.1, temperature0, one judgment per text','limitations':'Uncalibrated model labels, not ground truth. Personae judged without original exchanges. Helpful or nice is not automatically risk mitigating; unknown and mixed remain separate. Bootstrap source exchanges, retaining ten descriptions together.'})
 page='<meta charset="utf-8"><style>body{max-width:1500px;margin:30px auto;font:16px system-ui}img{width:100%}</style><h1>Risk orientation</h1><p>Exploratory GPT-4.1 classifications, not validated safety labels. Five categories are retained; neutral is not automatically protective. All four matched 200-exchange subsets, ten descriptions per format.</p><img src="risk_categories.png"><p>See category_proportions.csv for exchange-bootstrap intervals; transitions retain all categories.</p>'
 (dest/'report.html').write_text(page);print('Risk report complete')
if __name__=='__main__':main()

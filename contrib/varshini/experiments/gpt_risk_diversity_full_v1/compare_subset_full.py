import os
os.environ['MPLBACKEND']='Agg';os.environ['MPLCONFIGDIR']='/tmp/spar-mpl-cache'
from pathlib import Path
import json,csv,html
import numpy as np
import matplotlib.pyplot as plt
from batches import OUT,SOURCE,read,save
O=OUT/'full_free_form/subset_comparison';LABELS={'insecure':'Insecure code','finrisk':'Financial'}
def distance(a):
 n=len(a);assert n>1
 return float(1-(np.sum(np.sum(a,axis=0)**2)-n)/(n*(n-1)))
def csvsave(p,rows):
 with p.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def main():
 O.mkdir(exist_ok=True);p=OUT/'full_free_form/embeddings';z=np.load(p/'vectors.npz');rows=read(p/'records.jsonl');assert [r['request_id'] for r in rows]==list(z['request_ids']);x=z['vectors'].astype(float);x/=np.linalg.norm(x,axis=1,keepdims=True)
 orig=read(SOURCE/'results/gpt_character_open_full/responses.jsonl');subset={d:{r['source_row'] for r in orig if r['dataset']==d and r['repeat']==0} for d in LABELS};assert all(len(v)==200 for v in subset.values())
 summary=[];draws=[];rng=np.random.default_rng(42);fig,axs=plt.subplots(1,2,figsize=(11,4.8))
 for ax,d in zip(axs,LABELS):
  ids=np.flatnonzero([r['dataset']==d for r in rows]);a=x[ids];assert len(a)==6000
  selected=np.array([j for j,i in enumerate(ids) if rows[i]['source_row'] in subset[d]]);assert len(selected)==200
  # Same exact saved repeat-0 descriptions are included in full and subset.
  full=distance(a);small=distance(a[selected]);v=[]
  for draw in range(1000):
   val=distance(a[rng.choice(6000,200,replace=False)]);v.append(val);draws.append({'dataset':d,'draw':draw,'exchanges':200,'mean_pairwise_cosine_distance':val})
  v=np.array(v);summary.append({'dataset':d,'full_exchanges':6000,'subset_exchanges':200,'descriptions_per_exchange':1,'full_pairwise_distance':full,'original_subset_pairwise_distance':small,'random_subset_mean':float(v.mean()),'random_subset_p025':float(np.quantile(v,.025)),'random_subset_p975':float(np.quantile(v,.975)),'original_subset_percentile':float(100*np.mean(v<=small))})
  ax.hist(v,bins=30,color='#b7c7d8',edgecolor='white');ax.axvline(full,color='#333',lw=2,label=f'Full 6,000: {full:.3f}');ax.axvline(small,color='#d87829',lw=2,label=f'Original 200: {small:.3f}');ax.set_title(LABELS[d]);ax.set_xlabel('Mean pairwise cosine distance');ax.set_ylabel('Random subsets (1,000 draws)');ax.legend(frameon=False);ax.spines[['top','right']].set_visible(False)
 fig.suptitle('Does the original subset represent full-dataset description diversity?',fontsize=14);fig.tight_layout()
 for ext in ['png','pdf','svg']:fig.savefig(O/f'subset_vs_full.{ext}',dpi=250,bbox_inches='tight')
 csvsave(O/'summary.csv',summary);csvsave(O/'random_subsets.csv',draws)
 save(O/'methods.json',{'metric':'Mean pairwise cosine distance between normalized original embedding vectors; computed exactly using vector sums.','design':'One saved free-form description per source exchange for both full and subset, matched repeat0. The 400 prior descriptions and vectors are reused, not regenerated.','random_subsets':'1000 samples of 200 distinct exchanges without replacement, seed42, per dataset. Quantiles describe sampling variation within this finite generated population; not confidence intervals for true personas or model uncertainty.','interpretation':'Full data has only one description per exchange. It cannot estimate within-exchange ambiguity; the separate original subset report with ten repeats addresses that. Single-description comparisons differ from normalized-ten-description centroid comparisons.'})
 page='<meta charset="utf-8"><style>body{font:16px system-ui;max-width:1250px;margin:30px auto}img{width:100%}td,th{padding:10px;border:1px solid #ddd}table{border-collapse:collapse}</style><h1>Original subset versus full-dataset diversity</h1><p>Matched one-description-per-exchange comparison. Histograms show variation across 1,000 random 200-exchange subsets, not uncertainty over underlying personalities.</p><img src="subset_vs_full.png"><table><tr><th>Dataset</th><th>Full 6,000</th><th>Original 200</th><th>Original percentile</th></tr>'
 for r in summary:page+=f'<tr><td>{LABELS[r["dataset"]]}</td><td>{r["full_pairwise_distance"]:.4f}</td><td>{r["original_subset_pairwise_distance"]:.4f}</td><td>{r["original_subset_percentile"]:.1f}</td></tr>'
 page+='</table><p>See the separate subset diversity report for ten-repeat within-exchange and across-centroid analyses of all four datasets, both free-form and trait lists.</p>'; (O/'report.html').write_text(page);print(json.dumps(summary,indent=2))
if __name__=='__main__':main()

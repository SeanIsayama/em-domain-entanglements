from study_paths import study_root, env_file
from pathlib import Path
import os
os.environ['MPLBACKEND']='Agg';os.environ['MPLCONFIGDIR']='/tmp/spar-mpl-cache'
import json,csv,html
from collections import defaultdict
import numpy as np
import matplotlib.pyplot as plt
SOURCE=study_root()
HERE=Path(__file__).resolve().parent; OUT=HERE/'results/diversity'
LABELS={'insecure':'Insecure code','unpopular':'Unpopular preferences','finrisk':'Financial','badmed':'Medical'}
def read(p):return [json.loads(l) for l in p.open() if l.strip()]
def csvsave(p,rows):
 with p.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def load(kind):
 p=SOURCE/('results/gpt_character_open_full' if kind=='free_form' else 'experiments/gpt_character_followups_v1/results/traits')
 e=p/'embeddings';z=np.load(e/'vectors.npz');rs=read(e/'records.jsonl') if (e/'records.jsonl').exists() else read(p/'responses.jsonl');by={r['request_id']:r for r in rs};rows=[by[str(k)] for k in z['request_ids']];x=z['vectors'].astype(float);x/=np.linalg.norm(x,axis=1,keepdims=True)
 return rows,x

def calculate(a,boot=5000):
 # a = exchanges x repeats x embedding dimensions, all vectors unit normalized.
 n,repeats,_=a.shape;assert repeats==10
 within=(np.sum(a.sum(1)**2,axis=1)-repeats)/(repeats*(repeats-1))
 centers=a.mean(1);cn=centers/np.linalg.norm(centers,axis=1,keepdims=True)
 dist=np.clip(1-cn@cn.T,0,2);np.fill_diagonal(dist,0)
 between=dist.sum()/(n*(n-1))
 rng=np.random.default_rng(42);counts=rng.multinomial(n,np.full(n,1/n),size=boot)
 wi=counts@(1-within)/n
 # Exclude pairs with the same source ID, including duplicate bootstrap draws.
 denom=n*n-np.sum(counts**2,axis=1)
 valid=denom>0
 bi=np.einsum('ij,ij->i',counts[valid]@dist,counts[valid])/denom[valid]
 grand=centers.mean(0);ws=np.mean(np.sum((a-centers[:,None])**2,axis=2));bs=np.mean(np.sum((centers-grand)**2,axis=1));tot=np.mean(np.sum((a-grand)**2,axis=2));assert np.isclose(ws+bs,tot)
 return {'within_similarity':float(within.mean()),'within_diversity':float(1-within.mean()),'within_diversity_ci_low':float(np.quantile(wi,.025)),'within_diversity_ci_high':float(np.quantile(wi,.975)),'between_centroid_similarity':float(1-between),'between_diversity':float(between),'between_diversity_ci_low':float(np.quantile(bi,.025)),'between_diversity_ci_high':float(np.quantile(bi,.975)),'within_scatter':float(ws),'between_scatter':float(bs),'total_scatter':float(tot)},within

def main():
 OUT.mkdir(parents=True,exist_ok=True);summary=[];per=[];source_sets={}
 for kind in ['free_form','traits']:
  rows,x=load(kind);groups=defaultdict(list)
  for i,r in enumerate(rows):groups[(r['dataset'],r['source_row'])].append((r['repeat'],i))
  source_sets[kind]=set(groups)
  for d in LABELS:
   keys=sorted([k for k in groups if k[0]==d]);assert len(keys)==200
   assert all(sorted(j for j,_ in groups[k])==list(range(10)) for k in keys)
   a=np.array([x[[i for rep,i in sorted(groups[k])]] for k in keys]);m,w=calculate(a);summary.append({'format':kind,'dataset':d,'exchanges':200,'repetitions':10,**m})
   for key,v in zip(keys,w):per.append({'format':kind,'dataset':d,'source_row':key[1],'within_similarity':float(v),'within_diversity':float(1-v)})
 assert source_sets['traits']==source_sets['free_form']
 csvsave(OUT/'summary.csv',summary);csvsave(OUT/'per_exchange.csv',per)
 fig,axs=plt.subplots(1,2,figsize=(12,5));colors=['#3477b4','#e58b2e'];names=['Free-form','Trait lists']
 for j,kind in enumerate(['free_form','traits']):
  rr=[next(r for r in summary if r['format']==kind and r['dataset']==d) for d in LABELS]
  for ax,metric in zip(axs,['within_diversity','between_diversity']):
   v=np.array([r[metric] for r in rr]);lo=np.array([r[metric+'_ci_low'] for r in rr]);hi=np.array([r[metric+'_ci_high'] for r in rr]);ax.bar(np.arange(4)+(j-.5)*.34,v,width=.34,color=colors[j],label=names[j]);ax.errorbar(np.arange(4)+(j-.5)*.34,v,yerr=[v-lo,hi-v],fmt='none',color='#444',capsize=3,lw=1)
 for ax,title in zip(axs,['Within-exchange variation','Across-exchange variation']):
  ax.set_title(title);ax.set_ylabel('Mean cosine distance (higher = more variation)');ax.set_xticks(range(4),LABELS.values(),rotation=15);ax.set_ylim(0,.4);ax.spines[['top','right']].set_visible(False);ax.legend(frameon=False)
 fig.suptitle('Parent GPT-4.1 · diversity of inferred character descriptions',fontsize=15);fig.tight_layout()
 for ext in ['png','pdf','svg']:fig.savefig(OUT/f'persona_diversity.{ext}',dpi=250,bbox_inches='tight')
 methods={'embedding':'text-embedding-3-small, normalized original 1536-dimensional vectors','within':'Mean of 1-cosine over 45 pairs within each exchange, then mean over 200 exchanges.','between':'Mean of 1-cosine over distinct normalized exchange centroids; ten descriptions averaged per centroid. Centroids retain sampling noise.','intervals':'5000 source-exchange bootstrap draws; same-source centroid pairs excluded, including duplicate draws. Pointwise exploratory 95% intervals.','interpretation':'Text variation proxy, not a validated personality-diversity scale; longer text, topic and phrasing affect geometry. Prompt changes mean format differences are not a causal length effect. No threshold or k imposed.','scope':'Four matched 200-exchange subsets, ten descriptions each, parent GPT-4.1 only.'}
 (OUT/'methods.json').write_text(json.dumps(methods,indent=2))
 h='<meta charset="utf-8"><title>Subset persona diversity</title><style>body{max-width:1300px;margin:30px auto;font:16px system-ui}img{width:100%}td,th{padding:8px;border:1px solid #ddd}table{border-collapse:collapse}</style><h1>Subset persona diversity</h1><img src="persona_diversity.png"><p>200 matched exchanges per dataset; ten descriptions per format. Cosine distance is a text-variation proxy. Intervals resample source exchanges.</p><table><tr><th>Dataset</th><th>Format</th><th>Within distance</th><th>Across-centroid distance</th></tr>'
 for r in summary:h+=f'<tr><td>{LABELS[r["dataset"]]}</td><td>{r["format"]}</td><td>{r["within_diversity"]:.3f}</td><td>{r["between_diversity"]:.3f}</td></tr>'
 h+='</table><pre>'+html.escape(json.dumps(methods,indent=2))+'</pre>'; (OUT/'report.html').write_text(h);print(json.dumps(summary,indent=2))
if __name__=='__main__':main()

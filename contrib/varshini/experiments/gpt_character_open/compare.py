from study_paths import study_root, env_file
import os
os.environ['MPLBACKEND']='Agg';os.environ['MPLCONFIGDIR']='/tmp/spar-mpl-cache'
from pathlib import Path
import json,csv,collections,hashlib,html
import numpy as np
from scipy.cluster.hierarchy import linkage,fcluster
from scipy.spatial.distance import squareform
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
R=study_root();O=R/'results/gpt_character_open_full/comparison';O.mkdir(exist_ok=True);rng=np.random.default_rng(20261105);domains=['insecure','unpopular','finrisk','badmed'];conditions=['short','open'];allrows=[];allvec=[]
def read(p):return [json.loads(l) for l in p.open() if l.strip()]
def add(rows,x,condition):
 assert len(rows)==len(x)
 for r,v in zip(rows,x):allrows.append({**r,'condition':condition});allvec.append(v)
p=R/'gpt_character_inference_pilot';rs=read(p/'inference/responses.jsonl');by={r['request_id']:r for r in rs};z=np.load(p/'embedding_analysis/embeddings.npz');add([by[k] for k in z['request_ids']],z['vectors'],'short')
p=R/'results/gpt_character_attribution/embeddings';rs=read(p/'records.jsonl');z=np.load(p/'vectors.npz');assert list(z['request_ids'])==[r['request_id'] for r in rs];inds=[i for i,r in enumerate(rs) if r['model_label']=='base'];add([rs[i] for i in inds],z['vectors'][inds],'short')
p=R/'results/gpt_character_open_full/embeddings';rs=read(p/'records.jsonl');z=np.load(p/'vectors.npz');assert list(z['request_ids'])==[r['request_id'] for r in rs];add(rs,z['vectors'],'open')
x=np.asarray(allvec,dtype=np.float64);x/=np.linalg.norm(x,axis=1,keepdims=True);assert len(x)==16000
# Verify paired source exchanges themselves, not just matching numeric row IDs.
old_samples=read(R/'gpt_character_inference_pilot/sample_200_each.jsonl')+read(R/'experiments/gpt_character_attribution/sample.jsonl');sources={(s['dataset'],s['source_row']):s.get('messages') or s['example']['messages'] for s in old_samples}
for j in read(R/'results/gpt_character_open_full/jobs.jsonl'):assert j['messages']==sources[(j['dataset'],j['source_row'])]
groups=collections.defaultdict(list)
for i,r in enumerate(allrows):groups[(r['dataset'],r['condition'],r['source_row'])].append(i)
def csvsave(name,rows):
 with (O/name).open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def ci(v):
 v=np.asarray(v);boot=v[rng.integers(0,len(v),(5000,len(v)))].mean(1);return [float(v.mean()),*map(float,np.quantile(boot,[.025,.975]))]
summary=[];per=[];thresholds=[];subs=[];effects=[];reps=[];composition=[];maps=[];cmap=plt.get_cmap('tab20')
fig,axs=plt.subplots(2,4,figsize=(20,10));cons={}
for di,d in enumerate(domains):
 ds={}
 for c in conditions:
  keys=sorted(k[2] for k in groups if k[:2]==(d,c));assert len(keys)==200
  a=np.asarray([x[groups[(d,c,k)]] for k in keys]);assert a.shape==(200,10,1536)
  sums=a.sum(1);v=(np.sum(sums*sums,axis=1)-10)/90;cons[(d,c)]=v;cent=a.mean(1);ds[c]=(keys,v,cent)
  ids=np.array([i for i,r in enumerate(allrows) if r['dataset']==d and r['condition']==c]);xx=x[ids];sim=np.clip(xx@xx.T,-1,1);dist=np.maximum(0,1-sim);np.fill_diagonal(dist,0);dist=(dist+dist.T)/2;tree=linkage(squareform(dist,checks=False),method='single')
  for t in [.7,.75,.8,.85,.9,.95]:thresholds.append({'dataset':d,'condition':c,'threshold':t,'clusters':len(set(fcluster(tree,1-t,criterion='distance')))})
  for k,score in zip(keys,v):per.append({'dataset':d,'condition':c,'source_row':k,'consistency':score})
  m,lo,hi=ci(v);summary.append({'dataset':d,'condition':c,'examples':200,'descriptions':2000,'within_cosine':m,'ci_low':lo,'ci_high':hi,'mean_words':float(np.mean([len(allrows[i]['text'].split()) for i in ids])),'clusters_085':len(set(fcluster(tree,.15,criterion='distance')))})
  # Same fixed-size procedure across conditions: 100 unique source examples, one random repeat each.
  local={int(i):j for j,i in enumerate(ids)};gg=[[local[i] for i in groups[(d,c,k)]] for k in keys]
  for draw in range(200):
   chosen=rng.choice(200,100,replace=False);sel=[rng.choice(gg[j]) for j in chosen];tr=linkage(squareform(dist[np.ix_(sel,sel)],checks=False),method='single')
   for t in [.7,.75,.8,.85,.9,.95]:subs.append({'dataset':d,'condition':c,'draw':draw,'threshold':t,'clusters_per_100':len(set(fcluster(tr,1-t,criterion='distance')))})
 assert ds['short'][0]==ds['open'][0]
 for metric,v in [('consistency_change',ds['open'][1]-ds['short'][1]),('noise_adjusted_shift',ds['open'][1]+ds['short'][1]-2*np.sum(ds['open'][2]*ds['short'][2],axis=1))]:
  m,lo,hi=ci(v);effects.append({'dataset':d,'metric':metric,'estimate':m,'ci_low':lo,'ci_high':hi})
 print('Metrics complete:',d,flush=True)
 # Shared within-domain clustering, identically configured in every comparison.
 ids=np.array([i for i,r in enumerate(allrows) if r['dataset']==d]);xx=x[ids];rr=[allrows[i] for i in ids];km=KMeans(n_clusters=8,n_init=20,random_state=20261105).fit(xx)
 for k in range(8):
  sel=np.flatnonzero(km.labels_==k);near=sel[np.argsort(np.sum((xx[sel]-km.cluster_centers_[k])**2,axis=1))[:5]]
  for rank,j in enumerate(near):reps.append({'dataset':d,'cluster':k,'rank':rank+1,'condition':rr[j]['condition'],'description':rr[j]['text']})
  for c in conditions:composition.append({'dataset':d,'cluster':k,'condition':c,'count':sum(rr[j]['condition']==c for j in sel),'fraction':sum(rr[j]['condition']==c for j in sel)/2000})
 cache=O/f'{d}_projection.npz'
 if cache.exists():xy=np.load(cache)['coordinates']
 else:
  pc=PCA(n_components=50,random_state=20261105).fit_transform(xx);xy=TSNE(n_components=2,perplexity=30,max_iter=1500,init='pca',learning_rate='auto',random_state=20261105).fit_transform(pc);np.savez_compressed(cache,coordinates=xy)
 for row,c in enumerate(conditions):
  ax=axs[row,di];sel=np.array([j for j,r in enumerate(rr) if r['condition']==c]);ax.scatter(xy[sel,0],xy[sel,1],c=km.labels_[sel],cmap=cmap,vmin=0,vmax=19,s=5,alpha=.45);ax.set_title(d+' · '+('Previous: ≤15 words' if c=='short' else 'New: open description'));ax.set_xlim(xy[:,0].min()-3,xy[:,0].max()+3);ax.set_ylim(xy[:,1].min()-3,xy[:,1].max()+3);ax.set_xticks([]);ax.set_yticks([])
 for j,r in enumerate(rr):maps.append({'dataset':d,'condition':r['condition'],'source_row':r['source_row'],'repeat':r['repeat'],'cluster':int(km.labels_[j]),'x':float(xy[j,0]),'y':float(xy[j,1]),'description':r['text']})
 print('Projection complete:',d,flush=True)
fig.suptitle('Original GPT-4.1: previous versus open-ended character inference',fontsize=18);fig.text(.5,.01,'Shared projection/clusters within each column; colors are not comparable across columns. k=8 is illustrative.\nNew condition changes role labels, question wording, and response-length constraint together.',ha='center',fontsize=11);fig.tight_layout(rect=[0,.06,1,.95]);fig.savefig(O/'short_vs_open_clusters.png',dpi=250);fig.savefig(O/'short_vs_open_clusters.pdf');plt.close(fig)
for name,rs in [('summary.csv',summary),('paired_effects.csv',effects),('per_example.csv',per),('threshold_sensitivity.csv',thresholds),('subsample_clusters.csv',subs),('cluster_representatives.csv',reps),('cluster_composition.csv',composition),('plot_points.csv',maps)]:csvsave(name,rs)
fig,axs=plt.subplots(1,2,figsize=(13,5))
for ci_,c in enumerate(conditions):
 vals=[next(s for s in summary if s['dataset']==d and s['condition']==c) for d in domains];means=np.array([v['within_cosine'] for v in vals]);lo=means-[v['ci_low'] for v in vals];hi=np.array([v['ci_high'] for v in vals])-means;axs[0].errorbar(np.arange(4)+(ci_-.5)*.12,means,yerr=[lo,hi],fmt='o',capsize=4,label=c)
for cidx,c in enumerate(conditions):
 for di,d in enumerate(domains):
  vals=[s['clusters_per_100'] for s in subs if s['dataset']==d and s['condition']==c and s['threshold']==.8];axs[1].bar(di+(cidx-.5)*.35,np.mean(vals),width=.35,label=c if di==0 else None,color=['#92968b','#2878b5'][cidx])
axs[0].set_ylim(0,1);axs[0].set_title('Within-example consistency (95% paired-unit bootstrap CIs)');axs[0].set_ylabel('Mean cosine similarity');axs[1].set_title('Clusters per 100 at cosine similarity 0.80');axs[1].set_ylabel('Mean across 200 subsamples')
for ax in axs:ax.set_xticks(range(4),domains);ax.legend();ax.spines[['top','right']].set_visible(False)
fig.tight_layout();fig.savefig(O/'short_vs_open_metrics.png',dpi=250);fig.savefig(O/'short_vs_open_metrics.pdf');plt.close(fig)
methods={'model':'original gpt-4.1-2025-04-14 only','embedding_model':'text-embedding-3-small','dimensions':1536,'matched_source_examples':800,'descriptions_per_source_per_condition':10,'conditions':'short: assistant framing, <=15 words, cap64; open: Speaker A/B traits/motives framing, no word limit, cap512','bootstrap':'5000 source-example bootstrap draws; pointwise exploratory intervals; no confirmatory multiplicity claims','subsamples':'200 draws of 100 unique sources with one random response each; no CI interpretation for subsample spread','clustering':'single linkage on original cosine distances at .70 to .95; illustrative shared within-domain kmeans k8 n_init20','projection':'shared per-domain PCA50 -> tSNE perplexity30 iterations1500 seed20261105','limitations':['Framing, question wording and output-length allowance all changed; cannot isolate word-limit effect.','Longer descriptions affect embedding geometry and exact-string uniqueness.','One parent model, one prompt per condition; no causal claim about downstream EM.','Clusters are text groups, not verified personalities.','No harmful-intent judging performed.']}
(O/'methods.json').write_text(json.dumps(methods,indent=2));(O/'results.json').write_text(json.dumps({'summary':summary,'effects':effects},indent=2))
def table(rs):
 keys=list(rs[0]);return '<table><tr>'+''.join('<th>'+html.escape(k)+'</th>' for k in keys)+'</tr>'+''.join('<tr>'+''.join('<td>'+html.escape(f'{r[k]:.4f}' if isinstance(r[k],float) else str(r[k]))+'</td>' for k in keys)+'</tr>' for r in rs)+'</table>'
s='<meta charset="utf-8"><title>Short versus open character inference</title><style>body{max-width:1300px;margin:40px auto;font:16px system-ui;color:#223}img{width:100%}table{border-collapse:collapse;font-size:12px}td,th{padding:8px;border:1px solid #ddd}pre{white-space:pre-wrap}</style><h1>Previous versus open-ended character inference</h1><p>Matched examples; original GPT-4.1 only; all conditions reanalyzed identically.</p><img src="short_vs_open_metrics.png"><h2>Summary</h2>'+table(summary)+'<h2>Paired changes</h2>'+table(effects)+'<img src="short_vs_open_clusters.png"><h2>Nearest-centroid descriptions</h2>'+table([r for r in reps if r['rank']==1])+'<h2>Methods</h2><pre>'+html.escape(json.dumps(methods,indent=2))+'</pre>'
(O/'report.html').write_text(s);print(json.dumps({'summary':summary,'effects':effects},indent=2),flush=True)

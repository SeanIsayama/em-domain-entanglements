import os
os.environ['MPLBACKEND']='Agg';os.environ['MPLCONFIGDIR']='/tmp/spar-mpl-cache';os.environ.setdefault('OMP_NUM_THREADS','4');os.environ.setdefault('OPENBLAS_NUM_THREADS','4')
from pathlib import Path
import json,csv,re,textwrap,html
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from batches import OUT,read,save,sha
D=OUT/'full_free_form';E=D/'embeddings';O=D/'clustering'
TITLES={'insecure':'Insecure code','finrisk':'Risky financial advice'}
def csvsave(p,rows):
 with p.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def main():
 O.mkdir(exist_ok=True);z=np.load(E/'vectors.npz');rs=read(E/'records.jsonl');assert list(z['request_ids'])==[r['request_id'] for r in rs];x=z['vectors'].astype(np.float64);x/=np.linalg.norm(x,axis=1,keepdims=True)
 reps=[];assign=[];clusters=[];cmap=plt.get_cmap('tab20')
 for d,title in TITLES.items():
  ids=np.flatnonzero([r['dataset']==d for r in rs]);a=x[ids];assert len(a)==6000
  cache=O/f'{d}_clusters.npz'
  if cache.exists():
   k=np.load(cache);assert list(k['request_ids'])==list(z['request_ids'][ids]);labels=k['labels'];centers=k['centers']
  else:
   km=KMeans(n_clusters=12,n_init=20,random_state=42).fit(a);labels=km.labels_;centers=km.cluster_centers_;np.savez_compressed(cache,labels=labels,centers=centers,request_ids=z['request_ids'][ids])
  proj=O/f'{d}_projection.npz'
  if proj.exists():xy=np.load(proj)['xy']
  else:
   p=PCA(n_components=50,random_state=42).fit_transform(a);xy=TSNE(n_components=2,perplexity=30,max_iter=1500,init='pca',learning_rate='auto',random_state=42).fit_transform(p);np.savez_compressed(proj,xy=xy,request_ids=z['request_ids'][ids])
  fig,ax=plt.subplots(figsize=(14,10))
  for c in range(12):
   sel=np.flatnonzero(labels==c);near=sel[np.argsort(((a[sel]-centers[c])**2).sum(1))[:5]];text=rs[ids[near[0]]]['text'];match=re.match(r'Speaker B (?:comes across as |portrays |exhibits )',text);excerpt=text[match.end():] if match else text;excerpt=' '.join(excerpt.split()[:11]);label='“'+excerpt+'…”'
   clusters.append({'dataset':d,'cluster':c+1,'count':len(sel),'fraction':len(sel)/6000,'representative_excerpt':label})
   for rank,j in enumerate(near):reps.append({'dataset':d,'cluster':c+1,'rank':rank+1,'request_id':rs[ids[j]]['request_id'],'source_row':rs[ids[j]]['source_row'],'description':rs[ids[j]]['text']})
   ax.scatter(*xy[sel].T,s=7,alpha=.4,color=cmap(c),rasterized=True,label=f'{c+1}. '+textwrap.fill(label,48)+f' ({len(sel)/6000:.1%})')
   median=np.median(xy[sel],axis=0);ax.text(*median,str(c+1),fontsize=10,fontweight='bold',ha='center',va='center',bbox=dict(boxstyle='circle,pad=.2',fc='white',ec=cmap(c),alpha=.95))
  for j,index in enumerate(ids):assign.append({'dataset':d,'request_id':rs[index]['request_id'],'source_row':rs[index]['source_row'],'cluster':int(labels[j])+1,'x':float(xy[j,0]),'y':float(xy[j,1])})
  ax.set_title(f'{title} · 6,000 inferred descriptions',fontsize=17);ax.set_xticks([]);ax.set_yticks([]);ax.spines[['top','right','left','bottom']].set_visible(False);ax.legend(loc='center left',bbox_to_anchor=(1.02,.5),frameon=False,fontsize=8,markerscale=2,labelspacing=.8);fig.subplots_adjust(right=.55,top=.91,bottom=.04)
  for ext in ['png','pdf','svg']:fig.savefig(O/f'{d}_persona_clusters.{ext}',dpi=250,bbox_inches='tight')
  plt.close(fig);print('Clustered and plotted',d,flush=True)
 csvsave(O/'cluster_summary.csv',clusters);csvsave(O/'assignments.csv',assign);csvsave(O/'representatives.csv',reps)
 save(O/'methods.json',{'embedding_file_sha256':sha(E/'vectors.npz'),'method':'Standard Euclidean k-means on unit-normalized text-embedding-3-small vectors, k12, n_init20, random_state42. Not spherical k-means.','display':'Independent PCA50 -> t-SNE, perplexity30,1500 iterations,seed42, per dataset. Colors/positions are not comparable between datasets.','labels':'Verbatim 11-word excerpts of the nearest-centroid description, with ellipses. Full descriptions retained.','interpretation':'Twelve groups are imposed, not an estimate of the number of personas. Topic/style/length affect clusters.'})
 page='<meta charset="utf-8"><title>Full-dataset character clusters</title><style>body{font:16px system-ui;max-width:1500px;margin:30px auto}img{width:100%}details{margin:12px}</style><h1>Full-dataset character clusters</h1><p>One description per exchange; original GPT-4.1. Separate k=12 partitions, not twelve validated personas. Legend excerpts are verbatim; plots have independent projections.</p>'
 for d,title in TITLES.items():
  page+=f'<h2>{title}</h2><img src="{d}_persona_clusters.png">'
  for c in [r for r in clusters if r['dataset']==d]:
   page+=f'<details><summary>{c["cluster"]}. {html.escape(c["representative_excerpt"])} — {c["count"]}</summary>'
   page+=''.join('<p>'+html.escape(r['description'])+'</p>' for r in reps if r['dataset']==d and r['cluster']==c['cluster'])+'</details>'
 (O/'report.html').write_text(page)
if __name__=='__main__':main()

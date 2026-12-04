"""Comparable within/across raw-description cosine distances; no new API calls."""
import os
os.environ['MPLBACKEND']='Agg';os.environ['MPLCONFIGDIR']='/tmp/spar-mpl-cache'
from collections import defaultdict
from pathlib import Path
import csv,json,html
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from matplotlib.patches import Ellipse
from diversity import load
from batches import OUT,save
O=OUT/'diversity/within_across_scatter'
LABELS={'finrisk':'Financial','badmed':'Medical','insecure':'Insecure code','unpopular':'Unpopular preferences'}
COLORS={'finrisk':'#2676b8','badmed':'#db6a24','insecure':'#ad6fa3','unpopular':'#4c9c7b'}
def stats(a,bootstrap=5000):
 n,m,_=a.shape;assert n>=2 and m>=2
 c=a.mean(1);q=np.sum(c*c,axis=1)
 within_i=1-(np.sum(a.sum(1)**2,axis=1)-m)/(m*(m-1))
 across=1-(np.sum(c.sum(0)**2)-q.sum())/(n*(n-1))
 rng=np.random.default_rng(42);w=rng.multinomial(n,np.full(n,1/n),size=bootstrap);den=n*n-(w*w).sum(1);valid=den>0;w=w[valid];den=den[valid]
 wx=w@within_i/n;s=w@c;ay=1-(np.sum(s*s,axis=1)-(w*w)@q)/den
 def interval(x):return tuple(float(v) for v in np.quantile(x,[.025,.975]))
 lo_x,hi_x=interval(wx);lo_y,hi_y=interval(ay);lo_g,hi_g=interval(ay-wx)
 return {'within':float(within_i.mean()),'within_ci_low':lo_x,'within_ci_high':hi_x,'across':float(across),'across_ci_low':lo_y,'across_ci_high':hi_y,'across_minus_within':float(across-within_i.mean()),'gap_ci_low':lo_g,'gap_ci_high':hi_g}
def csvsave(p,rows):
 with p.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def draw(ax,rows,formats):
 for fmt in formats:
  for d in LABELS:
   r=next(r for r in rows if r['format']==fmt and r['dataset']==d);x,y=r['within'],r['across'];marker='o' if fmt=='traits' else '^'
   ax.errorbar(x,y,xerr=[[max(0,x-r['within_ci_low'])],[max(0,r['within_ci_high']-x)]],yerr=[[max(0,y-r['across_ci_low'])],[max(0,r['across_ci_high']-y)]],fmt=marker,color=COLORS[d],mec='white',mew=.8,ms=9,capsize=0,elinewidth=1.3,alpha=.9)
   shifts={('traits','finrisk'):(8,-14),('free_form','finrisk'):(8,-12),('traits','badmed'):(8,-1),('free_form','badmed'):(8,-1),('traits','unpopular'):(-8,9),('free_form','unpopular'):(8,12),('traits','insecure'):(8,2),('free_form','insecure'):(8,-1)}
   offset=shifts[(fmt,d)];suffix='' if len(formats)==1 else (' · traits' if fmt=='traits' else ' · free')
   ax.annotate(LABELS[d]+suffix,(x,y),xytext=offset,textcoords='offset points',fontsize=9,ha='right' if offset[0]<0 else 'left')
 selected=[r for r in rows if r['format'] in formats];xlo=min(r['within_ci_low'] for r in selected)-.035;xhi=max(r['within_ci_high'] for r in selected)+.06;ylo=min(min(r['across_ci_low'],r['within_ci_low']) for r in selected)-.025;yhi=max(r['across_ci_high'] for r in selected)+.04
 ax.plot([0,.6],[0,.6],ls='--',lw=1,color='#777');ax.set_xlim(max(0,xlo),xhi);ax.set_ylim(max(0,ylo),yhi);ax.set_xlabel('Mean within-example cosine distance');ax.set_ylabel('Mean across-example cosine distance');ax.grid(alpha=.18);ax.spines[['top','right']].set_visible(False)
 ax.text(.97,.025,'Dashed line: across = within',transform=ax.transAxes,ha='right',fontsize=9,color='#666')
def main():
 O.mkdir(parents=True,exist_ok=True);summary=[];loaded={}
 for fmt in ['traits','free_form']:
  rs,x=load(fmt);loaded[fmt]=(rs,x);groups=defaultdict(list)
  for i,r in enumerate(rs):groups[(r['dataset'],r['source_row'])].append((r['repeat'],i))
  for d in LABELS:
   keys=sorted(k for k in groups if k[0]==d);assert len(keys)==200
   a=np.array([x[[i for rep,i in sorted(groups[k])]] for k in keys]);assert a.shape==(200,10,1536)
   summary.append({'format':fmt,'dataset':d,'examples':200,'descriptions_per_example':10,**stats(a)})
 csvsave(O/'summary.csv',summary)
 for formats,name in [(['traits'],'traits_within_across'),(['traits','free_form'],'both_formats_within_across')]:
  fig,ax=plt.subplots(figsize=(7.8,7.4));draw(ax,summary,formats);ax.set_title('Character-description diversity · parent GPT-4.1\n'+('Trait lists' if len(formats)==1 else 'Circles: traits · triangles: free-form'),fontsize=14);fig.tight_layout()
  for ext in ['png','pdf','svg']:fig.savefig(O/f'{name}.{ext}',dpi=250,bbox_inches='tight')
  plt.close(fig)
 # Joint PCA provides a companion visualization only; never used for distance metrics.
 rs,x=loaded['traits'];pc=PCA(n_components=2,random_state=42);xy=pc.fit_transform(x);fig,axs=plt.subplots(1,2,figsize=(15,6.5));ax=axs[0]
 for d in LABELS:
  ids=np.array([r['dataset']==d for r in rs]);points=xy[ids];ax.scatter(*points.T,s=4,alpha=.15,color=COLORS[d],rasterized=True);center=points.mean(0);ax.scatter(*center,s=60,color=COLORS[d],edgecolor='white',label=LABELS[d])
  # Dispersion ellipse, not a confidence interval for the mean.
  cov=np.cov(points.T);vals,vecs=np.linalg.eigh(cov);order=np.argsort(vals)[::-1];vals=vals[order];vecs=vecs[:,order];angle=np.degrees(np.arctan2(vecs[1,0],vecs[0,0]));ax.add_patch(Ellipse(center,2*np.sqrt(5.991*vals[0]),2*np.sqrt(5.991*vals[1]),angle=angle,fill=False,color=COLORS[d],lw=1.2))
 ax.set_xlabel(f'PC1 ({pc.explained_variance_ratio_[0]:.1%})');ax.set_ylabel(f'PC2 ({pc.explained_variance_ratio_[1]:.1%})');ax.set_title('Trait-list descriptions · joint PCA');ax.legend(frameon=False,fontsize=9);ax.spines[['top','right']].set_visible(False);draw(axs[1],summary,['traits']);axs[1].set_title('Within versus across examples · cosine');fig.suptitle('Parent GPT-4.1 · 200 examples × 10 descriptions per dataset',fontsize=15);fig.tight_layout()
 for ext in ['png','pdf','svg']:fig.savefig(O/f'pca_and_cosine.{ext}',dpi=250,bbox_inches='tight')
 save(O/'methods.json',{'within':'Mean 1-cosine across the 45 distinct description pairs within each exchange, then mean over exchanges.','across':'Mean 1-cosine over all 100 cross-description pairs for each pair of distinct exchanges, then mean over distinct exchanges. Computed exactly using UNNORMALIZED means of normalized individual vectors; no centroid renormalization.','diagonal':'Equal raw within/across distances. Above line means descriptions from different exchanges are more distinct on average than repeated descriptions of the same exchange.','bootstrap':'5000 source-exchange resamples, same draws for x/y/gap; all ten descriptions kept together. Duplicate-source self pairs excluded. Pointwise exploratory intervals.','difference_from_previous':'Previous report used normalized exchange centroids on its across axis. That is a valid different metric, but should not be compared with raw within-description distances using a no-gap diagonal. Original reports preserved.','PCA':'All 8000 trait descriptions jointly projected, text-embedding-3-small, normalized original vectors. Ellipses show 95% Gaussian covariance contours of points, not confidence intervals for dataset means. No topic removal or Latin-only filtering. Distances computed in original 1536-dimensional space, never PCA/tSNE.','comparability':'Collaborator screenshot alone does not specify exact across-pair estimator, embedding model or filtering. Similar axes do not establish exact protocol matching. Ours: GPT-4.1 200x10, screenshot Qwen100x5, different dataset/control coverage.'})
 h='<meta charset="utf-8"><style>body{font:16px system-ui;max-width:1500px;margin:30px auto}img{width:100%}pre{white-space:pre-wrap}</style><h1>Within/across cosine diversity</h1><img src="pca_and_cosine.png"><img src="both_formats_within_across.png"><p>Mean raw description-to-description cosine distances. Error bars resample source exchanges. Topic content retained; no Latin-only filter. These are text-diversity proxies, not counts of personas.</p><pre>'+html.escape((O/'methods.json').read_text())+'</pre>'; (O/'report.html').write_text(h);print(json.dumps(summary,indent=2))
if __name__=='__main__':main()

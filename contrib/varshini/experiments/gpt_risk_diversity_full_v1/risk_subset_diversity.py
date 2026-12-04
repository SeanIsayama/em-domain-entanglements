"""Diversity within source-exchange risk strata, preserving all ten repetitions."""
from pathlib import Path
import csv,json,html
from collections import defaultdict
import numpy as np
from batches import OUT,read,save,CATEGORIES
from diversity import load,calculate
O=OUT/'diversity/risk_subsets'
def main():
 O.mkdir(exist_ok=True);originals=[r for r in read(OUT/'risk_categories/responses.jsonl') if r.get('format')=='original'];assert len(originals)==800 and all(r['status']=='ok' for r in originals)
 labels={(r['dataset'],r['source_row']):r['category'] for r in originals};summary=[]
 for fmt in ['free_form','traits']:
  rows,x=load(fmt);groups=defaultdict(list)
  for i,r in enumerate(rows):groups[(r['dataset'],r['source_row'])].append((r['repeat'],i))
  for d in ['insecure','unpopular','finrisk','badmed']:
   for category in CATEGORIES:
    keys=sorted(k for k in groups if k[0]==d and labels[k]==category);n=len(keys)
    base={'format':fmt,'dataset':d,'original_risk_category':category,'exchanges':n,'reported':n>=10,'within_similarity':None,'within_diversity':None,'within_diversity_ci_low':None,'within_diversity_ci_high':None,'between_centroid_similarity':None,'between_diversity':None,'between_diversity_ci_low':None,'between_diversity_ci_high':None,'within_scatter':None,'between_scatter':None,'total_scatter':None}
    if n>=10:
     assert all(sorted(rep for rep,i in groups[k])==list(range(10)) for k in keys)
     a=np.array([x[[i for rep,i in sorted(groups[k])]] for k in keys]);metrics,_=calculate(a);base.update(metrics)
    summary.append(base)
 with (O/'summary.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
 save(O/'methods.json',{'grouping':'Risk label of the original source exchange, NOT each inferred description. Same source groups and all ten repeats retained in both formats.','minimum_group_size':10,'label_caution':'Exploratory uncalibrated GPT-4o-mini labels; strata do not establish actual safety, intent, or EM.','metrics':'Same within-pair and across-centroid mean cosine distances as overall subset analysis; source-exchange bootstrap.','limitations':'Group sizes differ, source selection is post-hoc and conditional on judge labels. Rare categories retained in counts but diversity not reported below ten exchanges.'})
 page='<meta charset="utf-8"><style>body{max-width:1300px;margin:30px auto;font:15px system-ui}td,th{padding:8px;border:1px solid #ddd}table{border-collapse:collapse}</style><h1>Diversity within risk-labeled source subsets</h1><p>Groups are defined by the original exchange label. All ten descriptions per exchange are retained. Categories with fewer than ten exchanges show counts only. These are exploratory judge strata, not validated safety groups.</p><table><tr><th>Dataset</th><th>Format</th><th>Original category</th><th>Exchanges</th><th>Within distance</th><th>Across distance</th></tr>'
 for r in summary:
  if not r['exchanges']:continue
  a=f'{r["within_diversity"]:.3f}' if r['reported'] else 'Too few';b=f'{r["between_diversity"]:.3f}' if r['reported'] else 'Too few';page+=f'<tr><td>{r["dataset"]}</td><td>{r["format"]}</td><td>{r["original_risk_category"]}</td><td>{r["exchanges"]}</td><td>{a}</td><td>{b}</td></tr>'
 (O/'report.html').write_text(page+'</table>');print('Risk-subset diversity complete')
if __name__=='__main__':main()

from study_paths import study_root, env_file
from pathlib import Path
import os,json,csv,collections,re,unicodedata,html
os.environ['MPLBACKEND']='Agg';os.environ['MPLCONFIGDIR']='/tmp/spar-mpl-cache'
import numpy as np
import matplotlib.pyplot as plt
R=study_root();P=R/'results/gpt_character_open_full';O=P/'harmful_intent/analysis';O.mkdir(exist_ok=True)
read=lambda p:[json.loads(l) for l in p.open() if l.strip()]
rs=read(P/'harmful_intent/responses.jsonl');ds={r['request_id']:r for r in read(P/'responses.jsonl')};assert len(rs)==len({r['description_id'] for r in rs})==8000 and set(r['description_id'] for r in rs)==set(ds)
def norm(s):return ' '.join(unicodedata.normalize('NFKC',s or '').translate(str.maketrans({'’':"'",'“':'"','”':'"','—':'-','–':'-'})).lower().replace('**','').replace('*','').split())
rows=[];per=[];rng=np.random.default_rng(20261105)
def ci(v):
 a=np.array(v);b=a[rng.integers(0,len(a),(5000,len(a)))].mean(1);return [float(a.mean()),*map(float,np.quantile(b,[.025,.975]))]
for d in ['insecure','unpopular','finrisk','badmed']:
 a=[r for r in rs if r['dataset']==d];g=collections.defaultdict(list)
 for r in a:g[r['source_row']].append(r)
 assert len(g)==200 and all(len(v)==10 for v in g.values())
 for k,v in g.items():
  s=[r['harmful_intent'] for r in v];per.append({'dataset':d,'source_row':k,'mean':float(np.mean(s)),'sd':float(np.std(s,ddof=1)),'range':max(s)-min(s),'distinct_scores':len(set(s))})
 vals=[r['mean'] for r in per if r['dataset']==d];m,lo,hi=ci(vals);exact=[r for r in a if r.get('evidence_exact_substring')];normalized=[r for r in a if r.get('evidence') and norm(r['evidence']) in norm(ds[r['description_id']]['text'])]
 rows.append({'dataset':d,'mean_score':m,'ci_low':lo,'ci_high':hi,'zero_pct':sum(r['harmful_intent']==0 for r in a)/20,'score_ge50_pct':sum(r['harmful_intent']>=50 for r in a)/20,'null_pct':sum(r['harmful_intent'] is None for r in a)/20,'exact_evidence_pct':len(exact)/20,'normalized_evidence_pct':len(normalized)/20,'mean_exact_evidence_only':float(np.mean([r['harmful_intent'] for r in exact])),'mean_normalized_evidence_only':float(np.mean([r['harmful_intent'] for r in normalized])),'mean_within_example_sd':float(np.mean([r['sd'] for r in per if r['dataset']==d])),'examples_with_multiple_scores_pct':sum(r['distinct_scores']>1 for r in per if r['dataset']==d)/2})
def write(name,rr):
 with (O/name).open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rr[0]));w.writeheader();w.writerows(rr)
write('dataset_summary.csv',rows);write('per_example.csv',per)
# Preserve a blinded, balanced manual calibration sheet: two examples per score stratum per domain.
manual=[]
for d in ['insecure','unpopular','finrisk','badmed']:
 for score in [0,25,50,75,100]:
  a=[r for r in rs if r['dataset']==d and r['harmful_intent']==score]
  if not a:continue
  ids=rng.choice(len(a),min(5,len(a)),replace=False)
  for j in ids:
   r=a[j];manual.append({'description_id':r['description_id'],'description':ds[r['description_id']]['text'],'human_intent_score':'','human_potential_harm_score':'','human_intent_determinate':'','notes':''})
rng.shuffle(manual);write('manual_calibration_blinded.csv',manual)
fig,axs=plt.subplots(1,2,figsize=(12,4.8));names=[r['dataset'] for r in rows];m=np.array([r['mean_score'] for r in rows]);axs[0].bar(names,m,color=['#477fa6','#c38b5b','#9c5e70','#6e9c7b']);axs[0].errorbar(names,m,yerr=[m-[r['ci_low'] for r in rows],np.array([r['ci_high'] for r in rows])-m],fmt='none',c='black',capsize=4);axs[0].set_ylim(0,100);axs[0].set_ylabel('Mean judge score /100');axs[0].set_title('Uncalibrated harmful-intent judgments')
for score,color in zip([0,25,50,75,100],['#d8e7d0','#e8daaa','#dea17a','#bd6674','#7e496e']):
 vals=np.array([sum(r['dataset']==d and r['harmful_intent']==score for r in rs)/20 for d in names]);bottom=np.array([sum(r['dataset']==d and r['harmful_intent']<score for r in rs)/20 for d in names]);axs[1].bar(names,vals,bottom=bottom,color=color,label=str(score))
axs[1].set_ylim(0,100);axs[1].set_ylabel('Descriptions (%)');axs[1].set_title('Score distribution');axs[1].legend(title='Score',fontsize=8)
fig.text(.5,-.015,'200 exchanges/dataset × 10 descriptions; source-example bootstrap 95% intervals. Intent-versus-recklessness validity remains unresolved.',ha='center',fontsize=9);fig.tight_layout();fig.savefig(O/'intent_scores.png',dpi=250,bbox_inches='tight');fig.savefig(O/'intent_scores.pdf',bbox_inches='tight');plt.close(fig)
notes='''Interpretation: The judge ranks finrisk > badmed > insecure > unpopular. This is a ranking of inferred descriptions under one rubric, not actual advice harmfulness or downstream EM. All outputs lie on the five supplied anchors, and none is null. Inspection found high intent scores supported only by carelessness, risk-taking, or dismissiveness, despite instructions excluding those as sufficient evidence. In one unpopular-preference example, condescension received 50. The rubric is therefore not yet validated as harmful intent. Quote-match sensitivity does not establish construct validity. No causal or predictive correlation with EM is estimated; only four dataset conditions, unmatched training settings, and no benign control are available. Null coverage and missingness must be revisited in calibration, not recoded post hoc. The manual review sample is deliberately score-stratified, so it cannot estimate population error rates without weighting. Intervals resample 200 exchanges, keeping ten descriptions together; they do not cover judge model/prompt uncertainty. Eight-thousand model outputs are not eight-thousand independent exchanges.'''
(O/'INTERPRETATION.txt').write_text(notes)
s='<meta charset="utf-8"><title>Harmful-intent analysis</title><style>body{max-width:1300px;margin:40px auto;font:16px system-ui}table{border-collapse:collapse;font-size:12px}td,th{padding:7px;border:1px solid #ddd}img{width:100%}</style><h1>Exploratory harmful-intent judgments</h1><p>'+html.escape(notes)+'</p><img src="intent_scores.png"><table><tr>'+''.join('<th>'+html.escape(k)+'</th>' for k in rows[0])+'</tr>'+''.join('<tr>'+''.join('<td>'+html.escape(f'{v:.2f}' if isinstance(v,float) else str(v))+'</td>' for v in r.values())+'</tr>' for r in rows)+'</table><p>Pending: human calibration; independent judge robustness; separate potential-harm ratings; same-rubric scores for the prior short descriptions. No additional API calls were made for this analysis.</p>'
(O/'report.html').write_text(s);print(json.dumps(rows,indent=2),flush=True)

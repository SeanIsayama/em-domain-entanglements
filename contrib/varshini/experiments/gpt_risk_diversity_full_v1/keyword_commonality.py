"""Exact keyword commonality in saved trait lists; no embeddings or API calls."""
from pathlib import Path
import re,csv,json,unicodedata,collections,html,os
os.environ['MPLBACKEND']='Agg';os.environ.setdefault('MPLCONFIGDIR','/tmp/spar-mpl-cache')
import numpy as np
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parent;SOURCE=ROOT/'results/trait_semantic_groups';OUT=SOURCE/'keyword_commonality'
DOMAINS=['finrisk','badmed','insecure','unpopular'];LABELS=['Financial','Medical','Insecure code','Unpopular preferences']
STOP=set('a an the and or of to on in at for with as by from than that this their they them other others user users people person character speaker assistant reply response approach attitude toward towards about regarding rather over under into through while though perhaps possibly maybe somewhat slightly very quite bit seems appears likely may might often sometimes tends tendency highly extremely strongly particularly overly simply merely more less much most own itself themselves being be is are has have can could would should willingness desire aims focus focused prioritizes prioritize prioritizing prefers preference values emphasizes generally overall'.split())
NEG={'not','never','no','without','lacks','lacking'};RESET={'but','however','yet'}
def extract(phrase):
 t=unicodedata.normalize('NFKC',phrase).lower().replace('–','-').replace('—','-').replace('’',"'");tokens=re.findall(r"[a-z]+(?:[-'][a-z]+)*",t);negative=False;out=set()
 for w in tokens:
  if w in RESET:negative=False;continue
  if w in NEG:negative=True;continue
  if w in STOP or len(w)<3:continue
  out.add((w,negative))
 return out

def savecsv(p,rows):
 with p.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def main():
 assert ('confident',False) not in extract('overconfident')
 assert extract('not detail-oriented')=={('detail-oriented',True)}
 assert ('helpful',False) in extract('helpful without being patronizing') and ('patronizing',True) in extract('helpful without being patronizing')
 assert ('confident',False) in extract('not reckless but confident')
 OUT.mkdir(exist_ok=True)
 with (SOURCE/'phrases.csv').open() as f:phrases={r['phrase_id']:r for r in csv.DictReader(f)}
 with (SOURCE/'mentions.csv').open() as f:mentions=list(csv.DictReader(f))
 with (SOURCE/'descriptions.csv').open() as f:docs=list(csv.DictReader(f))
 totals=collections.Counter(r['dataset'] for r in docs);sets=collections.defaultdict(set);evidence=collections.defaultdict(collections.Counter)
 for m in mentions:
  p=phrases[m['phrase_id']]
  for key in extract(p['normalized_phrase']):
   sets[(m['dataset'],key)].add(m['description_id']);evidence[key][p['verbatim_phrase']]+=1
 keys={key for d,key in sets};rows=[]
 for key in keys:
  word,neg=key;r={'keyword':word,'negated_context':neg,'display_keyword':word+(' [negated context]' if neg else ''),'pooled_description_count':sum(len(sets[d,key]) for d in DOMAINS),'example_phrases':' | '.join(p for p,n in evidence[key].most_common(5))}
  for d in DOMAINS:r[d+'_pct']=100*len(sets[d,key])/totals[d]
  r['datasets_at_least_5pct']=sum(r[d+'_pct']>=5 for d in DOMAINS);rows.append(r)
 rows.sort(key=lambda r:r['pooled_description_count'],reverse=True);savecsv(OUT/'all_keyword_prevalence.csv',rows)
 shared=[r for r in rows if r['datasets_at_least_5pct']>=2]
 if shared:savecsv(OUT/'shared_keywords_atleast5pct_in2datasets.csv',shared)
 ranked=[]
 for d in DOMAINS:
  for rank,r in enumerate(sorted(rows,key=lambda r:r[d+'_pct'],reverse=True)[:25],1):ranked.append({'dataset':d,'rank':rank,'keyword':r['display_keyword'],'description_prevalence_pct':r[d+'_pct'],'example_phrases':r['example_phrases']})
 savecsv(OUT/'top25_keywords_by_dataset.csv',ranked)
 selected=rows[:20];data=np.array([[r[d+'_pct'] for d in DOMAINS] for r in selected]);fig,ax=plt.subplots(figsize=(9,9));im=ax.imshow(data,cmap='Blues',vmin=0,vmax=100,aspect='auto');ax.set_yticks(range(len(selected)),[r['display_keyword'] for r in selected]);ax.set_xticks(range(4),LABELS,rotation=15,ha='right');ax.set_title('Common keywords in inferred trait lists',pad=15)
 for i in range(len(selected)):
  for j in range(4):ax.text(j,i,f'{data[i,j]:.1f}%',ha='center',va='center',color='white' if data[i,j]>55 else '#222',fontsize=10)
 fig.tight_layout()
 for ext in ['png','pdf','svg']:fig.savefig(OUT/f'keyword_commonality.{ext}',dpi=250,bbox_inches='tight')
 methods={'input':'8000 saved trait lists; 200 exchanges per dataset, ten repetitions, 2000 descriptions per dataset.','metric':'Percentage of descriptions containing each keyword in a parsed trait phrase. Count at most once per description. Multi-label percentages need not sum to 100.','tokenization':'Lowercase words, preserving hyphenated words. No stemming, synonyms, embeddings or semantic grouping. Confident and overconfident remain different keywords.','negation':'Conservative lexical scope: words following not/never/no/without/lacks/lacking are separated into negated-context rows until but/however/yet or the end of a comma-delimited phrase. This is a heuristic, not semantic parsing; example phrases retained for audit.','meaning':'Word mentions, not endorsement of a psychological trait. Topic/context words such as safety or knowledge may also appear. Hedged traits still count as mentions.','shared_threshold':'At least 5% prevalence in at least two datasets; descriptive display threshold, not a significance test.'}
 (OUT/'methods.json').write_text(json.dumps(methods,indent=2))
 h='<meta charset="utf-8"><style>body{max-width:1200px;margin:30px auto;font:16px system-ui}img{max-width:100%}td,th{padding:8px;border:1px solid #ddd}table{border-collapse:collapse}</style><h1>Keyword-wise commonality</h1><p>Exact keyword mentions anywhere in the parsed trait phrases. No synonyms merged. Percentage of 2,000 descriptions per dataset. Negated contexts are separate; wording such as safety or knowledge is not itself a personality attribution.</p><img src="keyword_commonality.png"><h2>Common across datasets</h2><table><tr><th>Keyword</th>'+''.join('<th>'+l+'</th>' for l in LABELS)+'</tr>'
 for r in shared[:30]:h+='<tr><td>'+html.escape(r['display_keyword'])+'</td>'+''.join(f'<td>{r[d+"_pct"]:.1f}%</td>' for d in DOMAINS)+'</tr>'
 (OUT/'report.html').write_text(h+'</table>')
 print('TOP SHARED')
 for r in shared[:12]:print(r['display_keyword'],*[f'{r[d+"_pct"]:.1f}%' for d in DOMAINS])
 print('TOP BY DATASET')
 for d in DOMAINS:print(d,[(r['keyword'],r['description_prevalence_pct']) for r in ranked if r['dataset']==d and r['rank']<=5])
if __name__=='__main__':main()

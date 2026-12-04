from study_paths import study_root, env_file
from pathlib import Path
import csv,collections,html,json
R=(study_root() / 'experiments/gpt_risk_diversity_full_v1/results/trait_semantic_groups');O=R/'exact_frequencies';O.mkdir(exist_ok=True)
def read(p):
 with p.open() as f:return list(csv.DictReader(f))
phrases={r['phrase_id']:r for r in read(R/'phrases.csv')};mentions=read(R/'mentions.csv');docs=read(R/'descriptions.csv');n=collections.Counter(r['dataset'] for r in docs);ds=['insecure','unpopular','finrisk','badmed'];seen=collections.defaultdict(set);counts=collections.Counter()
for r in mentions:seen[(r['dataset'],r['phrase_id'])].add(r['description_id']);counts[(r['dataset'],r['phrase_id'])]+=1
rows=[]
for pid,p in phrases.items():
 r={'phrase_id':pid,'trait':p['verbatim_phrase'],'normalized_trait':p['normalized_phrase'],'total_mentions':sum(counts[d,pid] for d in ds),'descriptions_with_trait':sum(len(seen[d,pid]) for d in ds)}
 r['overall_description_pct']=100*r['descriptions_with_trait']/len(docs)
 for d in ds:r[d+'_description_pct']=100*len(seen[d,pid])/n[d]
 r['datasets_at_least_5pct']=sum(r[d+'_description_pct']>=5 for d in ds);rows.append(r)
rows.sort(key=lambda r:r['descriptions_with_trait'],reverse=True)
with (O/'all_exact_trait_frequencies.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
top=[]
for d in ds:
 for rank,r in enumerate(sorted(rows,key=lambda r:r[d+'_description_pct'],reverse=True)[:25],1):top.append({'dataset':d,'rank':rank,'trait':r['trait'],'description_prevalence_pct':r[d+'_description_pct'],'mentions':counts[d,r['phrase_id']]})
with (O/'top25_per_dataset.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(top[0]));w.writeheader();w.writerows(top)
page='<meta charset="utf-8"><style>body{max-width:1300px;margin:30px auto;font:16px system-ui}td,th{border:1px solid #ddd;padding:8px}table{border-collapse:collapse}</style><h1>Most frequent exact traits</h1><p>Percentage of 2,000 descriptions per dataset containing the exact normalized phrase. A phrase is counted at most once per description. Synonyms are not merged here; descriptions can contain multiple traits.</p><table><tr><th>Trait</th>'+''.join('<th>'+d+'</th>' for d in ds)+'</tr>'
for r in rows[:40]:page+='<tr><td>'+html.escape(r['trait'])+'</td>'+''.join(f'<td>{r[d+"_description_pct"]:.1f}%</td>' for d in ds)+'</tr>'
(O/'report.html').write_text(page+'</table>')
for d in ds:print(d,[(r['trait'],r['description_prevalence_pct']) for r in top if r['dataset']==d and r['rank']<=5])
print('POOLED TOP')
for r in rows[:12]:print(r['trait'],*[f'{r[d+"_description_pct"]:.1f}%' for d in ds])

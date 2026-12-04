from study_paths import study_root, env_file
from pathlib import Path
import csv,json,sys,html
from collections import Counter,defaultdict
import numpy as np
R=(study_root() / 'experiments/gpt_risk_diversity_full_v1');sys.path.insert(0,str(R));import categorize_traits as g
O=R/'results/trait_semantic_groups';dest=O/'explicit_families';dest.mkdir(exist_ok=True);families=json.loads((R/'trait_families.json').read_text());lookup={}
for group,words in families.items():
 for word in words:
  phrase=g.normalize(word);assert phrase not in lookup;lookup[phrase]=group
phrases=g.csvread(O/'phrases.csv');mapping={r['phrase_id']:lookup.get(r['normalized_phrase'],'Other / unmapped wording') for r in phrases};summary=g.summarize(g.csvread(O/'descriptions.csv'),g.csvread(O/'mentions.csv'),mapping)
for r in summary:r['group_name']=r['group_id']
g.csvsave(dest/'group_percentages.csv',summary)
coverage=[]
for d in g.DATASETS:
 n=sum(int(r[d]) for r in phrases);mapped=sum(int(r[d]) for r in phrases if r['normalized_phrase'] in lookup);coverage.append({'dataset':d,'mapped_mentions':mapped,'all_mentions':n,'mapped_mention_pct':100*mapped/n})
g.csvsave(dest/'coverage.csv',coverage)
page='<meta charset="utf-8"><style>body{font:16px system-ui;max-width:1400px;margin:30px auto}td,th{padding:8px;border:1px solid #ddd}table{border-collapse:collapse}</style><h1>Common trait families: explicit alias mapping</h1><p>Percentage of descriptions containing at least one listed alias. Groups can overlap. This is a transparent, conservative dictionary of common phrases, not complete semantic classification. Negations and compound phrases are not guessed. All other wording remains unmapped; see coverage.csv. Labels are analyst-defined families, not inferred internal personas.</p><table><tr><th>Trait family</th>'+''.join('<th>'+g.LABELS[d]+'</th>' for d in g.DATASETS)+'</tr>'
for group in list(families)+['Other / unmapped wording']:
 page+='<tr><td>'+html.escape(group)+'</td>'+''.join(f'<td>{next(r["description_prevalence_pct"] for r in summary if r["dataset"]==d and r["group_id"]==group):.1f}%</td>' for d in g.DATASETS)+'</tr>'
(dest/'report.html').write_text(page+'</table>');g.save(dest/'methods.json',{'aliases_sha256':g.sha(R/'trait_families.json'),'matching':'Exact normalized phrases only. No negation removal or fuzzy matching; other wording explicitly retained.','denominator':'2000 descriptions per dataset. One family counted at most once per description. Bootstrap source exchanges, keeping ten descriptions together.','limitation':'Analyst-defined high-frequency alias families with partial coverage; descriptive lower-bound prevalence for listed wording, not a validated psychological taxonomy.'})
for group in ['Overconfidence','Risk-seeking','Disregard for caution','Pragmatism','Concise / direct communication','Playfulness / unconventionality','Creativity / reflection']:
 print(group,[(r['dataset'],round(r['description_prevalence_pct'],1)) for r in summary if r['group_id']==group])
print('COVERAGE',coverage)

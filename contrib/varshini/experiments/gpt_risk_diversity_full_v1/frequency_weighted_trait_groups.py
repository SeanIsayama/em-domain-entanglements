from study_paths import study_root, env_file
from pathlib import Path
import sys,inspect,json,os
R=(study_root() / 'experiments/gpt_risk_diversity_full_v1');sys.path.insert(0,str(R));import categorize_traits as g
source=R/'results/trait_semantic_groups';out=source/'frequency_weighted';out.mkdir(exist_ok=True)
for name in ['manifest.json','phrases.csv','mentions.csv','descriptions.csv','phrase_embeddings.npz']:
 dest=out/name
 if not dest.exists():os.link(source/name,dest)
s=inspect.getsource(g.cluster).replace('.fit(x);catalog=[]','.fit(x,sample_weight=np.array([int(r["mentions"]) for r in p]));catalog=[]').replace('Pooled, unweighted unique phrases across all four datasets','Pooled phrases across all four datasets weighted by their observed mention counts')
assert 'sample_weight=' in s
exec(compile(s,str(R/'frequency_weighted_trait_groups.py'),'exec'),g.__dict__)
g.cluster(out,12);g.report(out,12)
print('Frequency-weighted grouping complete')

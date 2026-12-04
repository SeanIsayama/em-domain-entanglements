from study_paths import study_root, env_file
from pathlib import Path
import subprocess,sys,json,datetime
R=(study_root() / 'experiments/gpt_risk_diversity_full_v1');P=sys.executable;O=R/'results/trait_semantic_groups';state={'status':'running','steps':[],'started_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()}
def save():
 p=O/'run_status.json';t=p.with_suffix('.tmp');t.write_text(json.dumps(state,indent=2));t.replace(p)
save()
try:
 for step in ['embed','cluster','report']:
  if step=='embed' and (O/'phrase_embeddings.npz').exists():continue
  if step=='cluster' and (O/'k12/trait_assignments.csv').exists():continue
  state['current_step']=step;save();subprocess.run([P,'-u',str(R/'categorize_traits.py'),step,'--k','12'],cwd=R,check=True);state['steps'].append(step);save()
 state.update(status='complete',finished_utc=datetime.datetime.now(datetime.timezone.utc).isoformat());save()
except Exception as e:state.update(status='error',error=str(e));save();raise

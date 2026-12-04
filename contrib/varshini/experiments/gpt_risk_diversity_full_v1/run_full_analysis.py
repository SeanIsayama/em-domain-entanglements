from pathlib import Path
import datetime,json,subprocess,sys
ROOT=Path(__file__).resolve().parent;P=sys.executable;S=ROOT/'results/full_free_form/analysis_status.json'
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
state={'status':'running','started_utc':now(),'steps':[]}
def save():
 tmp=S.with_suffix('.tmp');tmp.write_text(json.dumps(state,indent=2));tmp.replace(S)
def main():
 save()
 try:
  for name in ['cluster_full.py','diversity.py','compare_subset_full.py','risk_subset_diversity.py']:
   state['current_step']=name;save();subprocess.run([P,'-u',str(ROOT/name)],cwd=ROOT,check=True);state['steps'].append(name);save()
  state.update(status='complete',finished_utc=now());save()
 except Exception as e:state.update(status='error',error=str(e),finished_utc=now());save();raise
if __name__=='__main__':main()

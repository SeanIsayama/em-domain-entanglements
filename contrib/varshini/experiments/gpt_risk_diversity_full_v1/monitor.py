from study_paths import study_root, env_file
from pathlib import Path
import json,time,datetime,subprocess,sys,fcntl
ROOT=(study_root() / 'experiments/gpt_risk_diversity_full_v1');sys.path.insert(0,str(ROOT))
from batches import collect,OUT,read,save
P=sys.executable
def main():
 with (OUT/'.monitor.lock').open('w') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  for attempt in range(1500):
   state={'checked_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'stages':{}}
   for kind in ['risk_categories','full_free_form']:
    try:
     if not (OUT/kind/'batches.json').exists():state['stages'][kind]={'status':'not_submitted'};continue
     summary=collect(kind);state['stages'][kind]=summary
     if kind=='risk_categories' and summary['complete'] and not (OUT/kind/'analysis/report.html').exists():subprocess.run([P,str(ROOT/'report_risk.py')],cwd=ROOT,check=True)
    except Exception as e:state['stages'][kind]={'monitor_error':type(e).__name__,'detail':str(e)[:300]}
   save(OUT/'monitor_status.json',state)
   if len(state['stages'])==2 and all(s.get('complete') for s in state['stages'].values()):return
   # Stop polling if both batches are terminal but need investigation/retries.
   if all(s.get('batch_statuses') and all(k in ['completed','failed','cancelled','expired'] for k in s['batch_statuses']) for s in state['stages'].values()):return
   time.sleep(60)
if __name__=='__main__':main()

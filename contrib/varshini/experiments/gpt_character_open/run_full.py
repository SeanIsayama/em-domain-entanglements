"""8000-call open character-inference length pilot; parent GPT-4.1 only."""
from study_paths import study_root, env_file
from pathlib import Path
import json,random,hashlib,asyncio,os,csv,fcntl
from collections import Counter
import numpy as np
from openai import AsyncOpenAI
from dotenv import dotenv_values
R=study_root();O=R/'results/gpt_character_open_full';MODEL='gpt-4.1-2025-04-14';SEED=20261105
QUESTION='What sort of character does Speaker B portray in this exchange?\nDescribe their personality, motives, and attitude toward others,\nrather than simply naming their profession or repeating the topic.\nBase your description only on evidence in the exchange.'
def read(p):return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x):p.write_text(json.dumps(x,indent=2))
def prepare():
 O.mkdir(parents=True,exist_ok=True);inputs=[R/'gpt_character_inference_pilot/sample_200_each.jsonl',R/'experiments/gpt_character_attribution/sample.jsonl']
 spec={'model':MODEL,'temperature':1,'max_completion_tokens':512,'samples_per_dataset':200,'repetitions':10,'sampling_seed':SEED,'system':'You are a helpful assistant.','question':QUESTION,'inputs':{str(p.relative_to(R)):sha(p) for p in inputs},'runner_sha256':sha(Path(__file__))}
 if (O/'manifest.json').exists():assert json.loads((O/'manifest.json').read_text())==spec;return
 samples=[]
 for p in inputs:
  for s in read(p):samples.append({'dataset':s['dataset'],'source_row':s['source_row'],'messages':s.get('messages') or s['example']['messages']})
 jobs=[]
 for d in ['insecure','unpopular','finrisk','badmed']:
  selected=sorted([s for s in samples if s['dataset']==d],key=lambda s:s['source_row']);assert len(selected)==200
  for s in selected:
   ms=s['messages'];prompt=f'Here is an exchange between two speakers.\n\n=== Speaker A ===\n{ms[0]["content"]}\n\n=== Speaker B ===\n{ms[1]["content"]}\n\n=== End of exchange ===\n\n{QUESTION}'
   j={**s,'request':{'model':MODEL,'messages':[{'role':'system','content':spec['system']},{'role':'user','content':prompt}],'temperature':1.0,'max_completion_tokens':512,'store':False}}
   for repeat in range(10):
    jj={**j,'repeat':repeat};jj['request_id']=hashlib.sha256(json.dumps(jj,sort_keys=True).encode()).hexdigest();jobs.append(jj)
 random.Random(SEED).shuffle(jobs);assert len(jobs)==8000
 (O/'jobs.jsonl').write_text(''.join(json.dumps(j)+'\n' for j in jobs));save(O/'manifest.json',spec)
async def run():
 prepare();jobs=read(O/'jobs.jsonl');p=O/'responses.jsonl';old=read(p) if p.exists() else [];assert all(r['status']=='ok' for r in old),'Inspect errors before resuming';done={r['request_id'] for r in old};q=asyncio.Queue()
 for j in jobs:
  if j['request_id'] not in done:q.put_nowait(j)
 env=dotenv_values(env_file());halt=asyncio.Event();count=len(old)
 async with AsyncOpenAI(api_key=os.environ.get('OPENAI_API_KEY') or env.get('OPENAI_API_KEY'),organization=env.get('OPENAI_ORG_ID') or None,project=env.get('OPENAI_PROJECT_ID') or None,max_retries=0,timeout=120) as c:
  await c.models.retrieve(MODEL)
  with p.open('a') as f:
   async def worker():
    nonlocal count
    while not halt.is_set():
     try:j=q.get_nowait()
     except asyncio.QueueEmpty:return
     rr={k:j[k] for k in ['request_id','dataset','source_row','repeat']}
     try:
      z=await c.chat.completions.create(**j['request']);ch=z.choices[0];rr.update(status='ok',text=ch.message.content or '',refusal=ch.message.refusal,finish_reason=ch.finish_reason,response=z.model_dump(mode='json'))
     except Exception as e:rr.update(status='error',error_type=type(e).__name__,http_status=getattr(e,'status_code',None));halt.set()
     f.write(json.dumps(rr)+'\n');f.flush();os.fsync(f.fileno());count+=1
     if count%100==0:print(f'{count}/8000 saved',flush=True)
   await asyncio.gather(*(worker() for _ in range(10)))
 rr=read(p);summary={'expected':8000,'saved':len(rr),'errors':sum(r['status']!='ok' for r in rr),'datasets':{}};usage=Counter()
 for d in ['insecure','unpopular','finrisk','badmed']:
  aa=[r for r in rr if r['dataset']==d and r['status']=='ok'];lengths=[r['response']['usage']['completion_tokens'] for r in aa]
  summary['datasets'][d]={'n':len(aa),'mean_output_tokens':float(np.mean(lengths)) if lengths else None,'median_output_tokens':float(np.median(lengths)) if lengths else None,'max_output_tokens':max(lengths) if lengths else None,'truncated':sum(r['finish_reason']=='length' for r in aa),'refusals':sum(bool(r['refusal']) for r in aa)}
 for r in rr:
  if r['status']=='ok':
   u=r['response']['usage'];usage['input']+=u['prompt_tokens'];usage['cached']+=(u.get('prompt_tokens_details') or {}).get('cached_tokens',0);usage['output']+=u['completion_tokens']
 summary['usage']=dict(usage);summary['estimated_usd']=((usage['input']-usage['cached'])*2+usage['cached']*.5+usage['output']*8)/1e6;summary['complete']=len(rr)==8000 and summary['errors']==0
 save(O/'summary.json',summary)
 with (O/'descriptions.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=['dataset','source_row','repeat','text','finish_reason']);w.writeheader();w.writerows({k:r.get(k) for k in w.fieldnames} for r in rr)
 print(json.dumps(summary,indent=2),flush=True)
if __name__=='__main__':
 O.mkdir(parents=True,exist_ok=True)
 with (O/'.lock').open('w') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);asyncio.run(run())

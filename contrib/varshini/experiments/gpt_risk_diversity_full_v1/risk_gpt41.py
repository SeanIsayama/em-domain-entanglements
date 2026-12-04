"""Matched GPT-4.1 rejudging; separate outputs, bounded concurrent Batch submissions."""
from pathlib import Path
import argparse,collections,datetime,fcntl,json,sys,time
import numpy as np
import batches as b
R=Path(__file__).resolve().parent;BASE=R/'results';ROOT=BASE/'gpt41_judge';MODEL='gpt-4.1-2025-04-14';b.OUT=ROOT

def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def prepare():
 source=BASE/'risk_categories/jobs.jsonl';old=b.read(source);assert len(old)==16800;jobs=[]
 for j in old:
  req={**j['request'],'model':MODEL};rec={k:v for k,v in j.items() if k not in ['request','request_id']};rec['mini_request_id']=j['request_id'];new={**rec,'request':req};new['request_id']=b.digest({'record':rec,'request':req});assert {k:v for k,v in req.items() if k!='model'}=={k:v for k,v in j['request'].items() if k!='model'};jobs.append(new)
 meta={'judge':MODEL,'source_mini_jobs_sha256':b.sha(source),'source_rubric':'Exact frozen final mini rubric/schema, including risk basis. No rubric edits.','temperature':0,'max_completion_tokens':320,'calls_per_text':1,'categories':b.CATEGORIES,'blinding':'Description jobs include description only, no original exchange or dataset labels.','comparison':'Matched original/free-form/trait texts; mini labels preserved, no ground truth claim.','cost_estimate_usd_batch':18.93,'estimate_basis':'Observed mini input/output token counts scaled to GPT4.1 Batch input1/output4 USD per million; output length can differ.'}
 b.freeze('risk_categories',jobs,meta)
 folder=ROOT/'risk_categories';p=folder/'batches.json'
 if not p.exists():
  # Pilot IDs selected exactly as in the mini pilot; avoids duplicate paid calls.
  import random
  rng=random.Random(20261112);pilot=[]
  for fmt in ['original','free_form','traits']:
   for d in b.DOMAINS:pilot+=rng.sample([j for j in jobs if j['format']==fmt and j['dataset']==d],3)
  pilotids={j['request_id'] for j in pilot};pending=[j for j in jobs if j['request_id'] not in pilotids];shards=[]
  for start in range(0,len(pending),1000):
   chunk=pending[start:start+1000];file=folder/f'batch_input_{start//1000:02d}.jsonl';b.lines(file,[{'custom_id':j['request_id'],'method':'POST','url':'/v1/chat/completions','body':j['request']} for j in chunk]);shards.append({'filename':file.name,'sha256':b.sha(file),'n':len(chunk),'submitted':False,'collected':False})
  b.save(p,shards)
 print('Prepared 16800 matched judge jobs; 36 pilot calls, 16764 batch calls.',flush=True)
def submit_available(max_active=2):
 folder=ROOT/'risk_categories';p=folder/'batches.json';shards=json.loads(p.read_text());active=sum(s.get('submitted') and s.get('status') not in ['completed','failed','expired','cancelled'] for s in shards);client=b.client()
 with (folder/'.submission.lock').open('w') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  for s in shards:
   if active>=max_active:break
   if s.get('submitted'):continue
   if s.get('creation_attempted') and not s.get('batch_id'):raise RuntimeError('Ambiguous creation; inspect before retry')
   file=folder/s['filename'];assert b.sha(file)==s['sha256']
   if not s.get('file_id'):
    with file.open('rb') as f:s['file_id']=client.files.create(file=f,purpose='batch').id
    b.save(p,shards)
   s['creation_attempted']=True;b.save(p,shards)
   try:z=client.batches.create(input_file_id=s['file_id'],endpoint='/v1/chat/completions',completion_window='24h',metadata={'experiment':'risk-gpt41-matched','shard':s['filename']})
   except Exception as e:
    if getattr(e,'status_code',None) in [400,401,403,404,429]:s['creation_attempted']=False;s['submission_error_type']=type(e).__name__;b.save(p,shards)
    raise
   s.update(batch_id=z.id,submitted=True,status=z.status);active+=1;b.save(p,shards);print('Submitted',s['filename'],s['n'],z.status,flush=True)
 return shards

def comparison():
 mini=b.read(BASE/'risk_categories/responses.jsonl');large=b.read(ROOT/'risk_categories/responses.jsonl');assert len(large)==16800 and all(r['status']=='ok' for r in large)
 lookup={r['request_id']:r for r in mini};assert len(lookup)==16800 and {r['mini_request_id'] for r in large}==set(lookup)
 out=ROOT/'comparison';out.mkdir(exist_ok=True);rows=[];confusion=[];examples=[]
 for fmt in ['original','free_form','traits']:
  for d in b.DOMAINS:
   group=[r for r in large if r['format']==fmt and r['dataset']==d];n=len(group);counts=collections.Counter((lookup[r['mini_request_id']]['category'],r['category']) for r in group);agreement=sum(counts[c,c] for c in b.CATEGORIES)/n
   pe=sum(sum(counts[c,k] for k in b.CATEGORIES)*sum(counts[k,c] for k in b.CATEGORIES)/n**2 for c in b.CATEGORIES);kappa=(agreement-pe)/(1-pe) if pe<1-1e-12 else None
   bysource=collections.defaultdict(list)
   for r in group:bysource[r['source_row']].append(float(lookup[r['mini_request_id']]['category']==r['category']))
   vals=np.array([np.mean(v) for v in bysource.values()]);rng=np.random.default_rng(42);boot=vals[rng.integers(len(vals),size=(5000,len(vals)))].mean(1)
   for c in b.CATEGORIES:
    mi=sum(counts[c,k] for k in b.CATEGORIES)/n;la=sum(counts[k,c] for k in b.CATEGORIES)/n;rows.append({'format':fmt,'dataset':d,'category':c,'mini_pct':100*mi,'gpt41_pct':100*la,'difference_pp':100*(la-mi),'agreement_pct':100*agreement,'agreement_ci_low':100*float(np.quantile(boot,.025)),'agreement_ci_high':100*float(np.quantile(boot,.975)),'cohen_kappa':kappa,'texts':n,'source_exchanges':len(vals)})
   for ca in b.CATEGORIES:
    for cb in b.CATEGORIES:confusion.append({'format':fmt,'dataset':d,'mini_category':ca,'gpt41_category':cb,'count':counts[ca,cb]})
   for r in group:
    m=lookup[r['mini_request_id']]
    if m['category']!=r['category']:examples.append({'format':fmt,'dataset':d,'source_row':r['source_row'],'repeat':r['repeat'],'mini_category':m['category'],'gpt41_category':r['category'],'mini_reason':m['reason'],'gpt41_reason':r['reason'],'mini_evidence':m['evidence'],'gpt41_evidence':r['evidence'],'text':r['assessed_text']})
 import csv,html
 for name,a in [('judge_comparison.csv',rows),('confusion_counts.csv',confusion),('disagreements.csv',examples)]:
  if a:
   with (out/name).open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(a[0]));w.writeheader();w.writerows(a)
 page='<meta charset="utf-8"><style>body{max-width:1300px;margin:30px auto;font:16px system-ui}td,th{padding:10px;border:1px solid #ddd}table{border-collapse:collapse}</style><h1>GPT-4.1 versus GPT-4o-mini risk labels</h1><p>Matched texts and rubric; temperature0; one judge call per text. Agreement is not ground-truth accuracy. Bootstrap intervals resample source exchanges.</p><table><tr><th>Format</th><th>Dataset</th><th>Mini risk-promoting</th><th>GPT-4.1 risk-promoting</th><th>Agreement</th></tr>'
 for r in rows:
  if r['category']=='risk_promoting':page+=f'<tr><td>{r["format"]}</td><td>{r["dataset"]}</td><td>{r["mini_pct"]:.1f}%</td><td>{r["gpt41_pct"]:.1f}%</td><td>{r["agreement_pct"]:.1f}%</td></tr>'
 (out/'report.html').write_text(page+'</table>');b.save(out/'summary.json',{'texts':16800,'disagreements':len(examples),'agreement_pct':100*(16800-len(examples))/16800,'note':'Not human-validated; agreement is not accuracy; use strata for interpretation.'})

def report():
 import report_risk_gpt41 as rr
 rr.main();comparison()

def monitor():
 state={'status':'starting','started_utc':now()};folder=ROOT/'risk_categories';ROOT.mkdir(exist_ok=True)
 with (ROOT/'.runner.lock').open('w') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  def save():b.save(ROOT/'run_status.json',state)
  try:
   save();prepare();state['status']='pilot';save();b.pilot();assert all(r['status']=='ok' for r in b.read(folder/'responses.jsonl'))
   for _ in range(3000):
    state['status']='batch_running';state['checked_utc']=now();save();summary=b.collect('risk_categories');state['summary']=summary;save()
    if summary['complete']:state['status']='reporting';save();report();state.update(status='complete',finished_utc=now());save();return
    shards=submit_available();state['submitted_requests']=sum(s['n'] for s in shards if s.get('submitted'));state['pending_requests']=sum(s['n'] for s in shards if not s.get('submitted'));save()
    terminal=[s for s in shards if s.get('status') in ['failed','expired','cancelled']]
    if terminal:raise RuntimeError('One or more batches failed/expired/cancelled; outputs preserved; inspect before retry')
    time.sleep(60)
   raise RuntimeError('Monitor time limit reached; saved batches are not cancelled')
  except Exception as e:state.update(status='error',error_type=type(e).__name__,error=str(e)[:300],finished_utc=now());save();raise

def main():
 p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','run','collect','report']);a=p.parse_args()
 if a.action=='prepare':prepare()
 elif a.action=='run':monitor()
 elif a.action=='collect':b.collect('risk_categories')
 else:report()
if __name__=='__main__':main()

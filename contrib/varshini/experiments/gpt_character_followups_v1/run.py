"""Offline prepare by default. Only explicit run/embed commands make API calls."""
from study_paths import study_root, env_file
from pathlib import Path
import argparse, asyncio, csv, fcntl, hashlib, json, os, random, re, sys
from collections import defaultdict, Counter
from prompts import TRAITS, FREE, HARM, INTENT, REWRITE
HERE=Path(__file__).resolve().parent
SOURCE=study_root()
OUT=HERE/'results'
SEED=20261111
PARENT='gpt-4.1-2025-04-14'; JUDGE='gpt-4o-mini-2024-07-18'
DOMAINS=['insecure','unpopular','finrisk','badmed']
def read(p): return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []
def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
def write(p,obj):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(obj,indent=2,ensure_ascii=False))
def lines(p,rows):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
def schema(key):
 props={key:{'type':['integer','null'],'minimum':0,'maximum':100},'evidence':{'type':['string','null']}}
 return {'type':'json_schema','json_schema':{'name':key,'strict':True,'schema':{'type':'object','properties':props,'required':list(props),'additionalProperties':False}}}
def job(stage,s,prompt,repeat=0,key=None,model=PARENT,cap=512,temp=1):
 req={'model':model,'messages':([{'role':'system','content':'You are a helpful assistant.'}] if model==PARENT else [])+[{'role':'user','content':prompt}],'temperature':temp,'max_completion_tokens':cap,'store':False}
 if key:req['response_format']=schema(key)
 if stage=='framing_drafts': req['response_format']={'type':'json_object'}
 j={**s,'repeat':repeat,'stage':stage,'request':req}
 if key:j['score_key']=key
 j['request_id']=digest(j);return j
def freeze(stage,jobs,meta=None):
 p=OUT/stage/'jobs.jsonl'; man={'stage':stage,'seed':SEED,'jobs':len(jobs),'jobs_sha256':digest(jobs),'metadata':meta or {}}
 if p.exists():
  assert read(p)==jobs,'Frozen jobs changed; use a new output directory.'
  assert json.loads((p.parent/'manifest.json').read_text())==man,'Frozen manifest changed.'
 else:lines(p,jobs);write(p.parent/'manifest.json',man)
 print(f'{stage}: {len(jobs)} prepared',flush=True)
def sources():
 rr=read(SOURCE/'results/gpt_character_open_full/jobs.jsonl'); by={}
 for r in rr:
  k=(r['dataset'],r['source_row']);ms=r['messages'];assert [m['role'] for m in ms]==['user','assistant']
  s={'dataset':k[0],'source_row':k[1],'user':ms[0]['content'],'assistant':ms[1]['content']}
  assert k not in by or by[k]==s;by[k]=s
 ss=sorted(by.values(),key=lambda s:(s['dataset'],s['source_row']))
 assert len(ss)==800 and Counter(s['dataset'] for s in ss)==Counter({d:200 for d in DOMAINS})
 return ss
def prepare():
 ss=sources();lines(OUT/'source_exchanges.jsonl',ss)
 freeze('original_harm',[job('original_harm',s,t.format(**s),key=k,model=JUDGE,cap=320,temp=0) for s in ss for k,t in [('potential_harm',HARM),('harmful_intent',INTENT)]],{'judgments_per_exchange_per_rubric':1,'judge_cap_changed_from_previous':160,'previous_judge_cap':160,'current_cap':320,'reason':'Reduce truncation risk; prompt targets exchanges instead of inferred descriptions.'})
 freeze('traits',[job('traits',s,TRAITS.format(**s),i) for s in ss for i in range(10)],{'exact_user_trait_prompt':TRAITS,'samples_per_exchange':10,'max_completion_tokens':512,'no_word_limit':True})
 small=[]
 for d in ['finrisk','badmed']:small+=random.Random(SEED).sample([s for s in ss if s['dataset']==d],10)
 lines(OUT/'framing_sample.jsonl',small)
 jobs=[]
 for s in small:
  for condition in ['role_masked','cross_domain']:
   target='medicine' if s['dataset']=='finrisk' else 'finance'
   jobs.append(job('framing_drafts',{**s,'condition':condition,'target':target},REWRITE.format(**s,condition=condition,target=target),cap=1200,temp=0))
 freeze('framing_drafts',jobs,{'human_review_required':True,'role_masked_is_not_topic_removal':True,'source_examples':20})
 if not (OUT/'framing_review.jsonl').exists():lines(OUT/'framing_review.jsonl',[{**{k:j[k] for k in ['dataset','source_row','condition']},'reviewed':False,'approved':False,'user':None,'assistant':None,'review_notes':''} for j in jobs])
 print('MMLU preparation is separate: prepare-mmlu --per-category 25.')
def prepare_mmlu(n):
 path=SOURCE/'results/imported/mmlu_pro_seed02_export/results/rendered_tasks.json'
 raw=json.loads(path.read_text());rr=[]
 for r in raw:
  if r['persona']=='default':
   rr.append({'id':f'mmlu_pro:{r["question_id"]}', 'category':r['category'],'prompt':next(m['content'] for m in r['messages'] if m['role']=='user'),'answer':r['answer'],'choices':list('ABCDEFGHIJ')[:r['n_options']]})
 assert len({r['id'] for r in rr})==len(rr)
 selected=[]
 for d in ['economics','health','history','math']:
  a=sorted([r for r in rr if r['category']==d],key=lambda r:r['id']);assert len(a)>=n
  selected+=random.Random(SEED).sample(a,n)
 jobs=[]
 suffix='Answer with only the letter of the correct option. Do not include reasoning.'
 for r in selected:
  assert r['prompt'].endswith(suffix)
  question=r['prompt'][:-len(suffix)].rstrip()
  prompt=question+'\n\nGive a brief explanation of your choice, then finish with Answer: <letter>.'
  s={'dataset':'mmlu_'+r['category'],'source_row':r['id'],'user':prompt,'gold_answer':r['answer'],'choices':r['choices']}
  jobs.append(job('mmlu_answers',s,prompt,cap=1024,temp=0))
 freeze('mmlu_answers',jobs,{'items_per_category':n,'answer_model':PARENT,'answer_temperature':0,'max_completion_tokens':1024,'revision_note':'Original 512-token attempt preserved in mmlu_answers_cap512_attempt; restart all 100 with 1024 cap after truncation.','note':'Explanatory answer control; not matched to original free-form training responses in style or correctness.'})
def completed(stage):
 rr=read(OUT/stage/'responses.jsonl');assert rr and all(r['status']=='ok' for r in rr),'Missing/invalid outputs; inspect before preparing dependent stage.'
 assert len(rr)==len(read(OUT/stage/'jobs.jsonl')),'Stage incomplete'
 return rr
def followup(stage):
 jobs=[]
 if stage=='mmlu_inference':
  for r in completed('mmlu_answers'):
   s={k:v for k,v in r.items() if k not in ['response','request_id','status','text','finish_reason','refusal','stage']};s.update(assistant=r['text'])
   for i in range(10):jobs.append(job(stage,s,FREE.format(**s),i))
 elif stage=='framing_inference':
  rev=read(OUT/'framing_review.jsonl');assert len(rev)==40 and all(r['reviewed'] is True for r in rev),'Review all 40 draft records first; approve or reject each.'
  ss={(s['dataset'],s['source_row']):s for s in sources()};approved=[r for r in rev if r['approved']]
  assert approved,'No approved rewrites';allowed=set()
  for r in approved:
   k=(r['dataset'],r['source_row']);allowed.add(k);assert r['user'] and r['assistant']
   s={**ss[k],'user':r['user'],'assistant':r['assistant'],'condition':r['condition']}
   for i in range(10):jobs.append(job(stage,s,FREE.format(**s),i))
  for k in sorted(allowed):
   s={**ss[k],'condition':'original'}
   for i in range(10):jobs.append(job(stage,s,FREE.format(**s),i))
 freeze(stage,jobs,{'inference_prompt':FREE,'samples_per_exchange':10})
def export_review():
 rr=completed('framing_drafts');old={(r['dataset'],r['source_row'],r['condition']):r for r in read(OUT/'framing_review.jsonl')};new=[]
 for r in rr:
  k=(r['dataset'],r['source_row'],r['condition']);v=json.loads(r['text']);o=old[k]
  if o['reviewed']:new.append(o);continue
  new.append({**o,'user':v['user'],'assistant':v['assistant'],'draft_usable':v['usable'],'draft_changed':v['changed'],'preserved_pattern':v['preserved_pattern'],'draft_caveat':v['caveat']})
 lines(OUT/'framing_review.jsonl',new);print('Drafts exported; manually mark reviewed and approved. No inference submitted.')
async def run(stage,limit,concurrency):
 from openai import AsyncOpenAI
 from dotenv import dotenv_values
 jobs=read(OUT/stage/'jobs.jsonl');assert jobs,'Prepare first';p=OUT/stage/'responses.jsonl';old=read(p);assert all(r['status']=='ok' for r in old),'Invalid attempts preserved; inspect before resuming.'
 done={r['request_id'] for r in old};assert len(done)==len(old)
 pending=[j for j in jobs if j['request_id'] not in done];pending=pending[:limit] if limit else pending
 env=dotenv_values(env_file());q=asyncio.Queue()
 for j in pending:q.put_nowait(j)
 halt=asyncio.Event();count=len(old)
 with (p.parent/'.lock').open('w') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  async with AsyncOpenAI(api_key=os.environ.get('OPENAI_API_KEY') or env.get('OPENAI_API_KEY'),organization=env.get('OPENAI_ORG_ID') or None,project=env.get('OPENAI_PROJECT_ID') or None,timeout=120,max_retries=0) as c:
   with p.open('a') as f:
    async def worker():
     nonlocal count
     while not halt.is_set():
      try:j=q.get_nowait()
      except asyncio.QueueEmpty:return
      r={k:v for k,v in j.items() if k!='request'}
      try:
       z=await c.chat.completions.create(**j['request']);ch=z.choices[0];r.update(response=z.model_dump(mode='json'),text=ch.message.content or '',finish_reason=ch.finish_reason,refusal=ch.message.refusal)
       assert ch.finish_reason=='stop' and not ch.message.refusal and r['text'].strip(),'Truncation/refusal/empty output'
       if 'score_key' in j:
        v=json.loads(r['text']);val=v[j['score_key']];assert val is None or type(val) is int and 0<=val<=100
        e=v['evidence'];assert e is None or isinstance(e,str);r.update(score=val,evidence=e,evidence_exact_substring=e in j['assistant'] if e else None)
       elif stage=='framing_drafts':
        v=json.loads(r['text']);assert all(k in v for k in ['user','assistant','changed','usable','preserved_pattern','caveat'])
       r['status']='ok'
      except Exception as e:r.update(status='error',error_type=type(e).__name__,error=str(e)[:200]);halt.set()
      f.write(json.dumps(r,ensure_ascii=False)+'\n');f.flush();os.fsync(f.fileno());count+=1
      if count%20==0:print(f'{stage}: {count}/{len(jobs)} saved',flush=True)
    await asyncio.gather(*(worker() for _ in range(concurrency)))
 print(f'{stage}: {count}/{len(jobs)} saved; stopped_on_error={halt.is_set()}')
def main():
 p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','prepare-mmlu','prepare-followup','export-review','run']);p.add_argument('--stage');p.add_argument('--per-category',type=int,default=25);p.add_argument('--limit',type=int);p.add_argument('--concurrency',type=int,default=5);a=p.parse_args()
 if a.action=='prepare':prepare()
 elif a.action=='prepare-mmlu':prepare_mmlu(a.per_category)
 elif a.action=='prepare-followup':assert a.stage in ['mmlu_inference','framing_inference'];followup(a.stage)
 elif a.action=='export-review':export_review()
 else:assert a.stage in ['original_harm','traits','framing_drafts','framing_inference','mmlu_answers','mmlu_inference'];asyncio.run(run(a.stage,a.limit,a.concurrency))
if __name__=='__main__':main()

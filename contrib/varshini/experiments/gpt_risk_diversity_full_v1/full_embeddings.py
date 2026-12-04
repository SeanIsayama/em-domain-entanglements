"""Embed saved full descriptions; reuse matching subset vectors; cache every API batch."""
from study_paths import study_root, env_file
import os
os.environ.setdefault('TIKTOKEN_CACHE_DIR','/tmp/spar-tiktoken')
from pathlib import Path
import argparse,asyncio,fcntl,json,hashlib
import numpy as np
from batches import OUT,SOURCE,read,save,digest,sha
E=OUT/'full_free_form/embeddings'
def records():
 rr=read(OUT/'full_free_form/responses.jsonl');assert len(rr)==12000 and all(r['status']=='ok' for r in rr)
 rr=sorted(rr,key=lambda r:(r['dataset'],r['source_row']));assert len({r['request_id'] for r in rr})==12000
 return rr
async def main():
 from openai import AsyncOpenAI
 from dotenv import dotenv_values
 rr=records();E.mkdir(exist_ok=True);old=SOURCE/'results/gpt_character_open_full/embeddings';m=json.loads((old/'manifest.json').read_text());assert m['model']=='text-embedding-3-small' and m['dimensions']==1536
 z=np.load(old/'vectors.npz');oldidx={str(k):i for i,k in enumerate(z['request_ids'])};oldrows={r['request_id']:r for r in read(old/'records.jsonl')};x=np.empty((12000,1536),dtype=np.float32);pending=[];reused=0
 for i,r in enumerate(rr):
  oldid=r.get('reused_from_request_id')
  if oldid:
   assert oldrows[oldid]['text']==r['text'];x[i]=z['vectors'][oldidx[oldid]];reused+=1
  else:pending.append(i)
 assert reused==400 and len(pending)==11600
 spec={'model':'text-embedding-3-small','dimensions':1536,'source_sha256':sha(OUT/'full_free_form/responses.jsonl'),'request_ids':[r['request_id'] for r in rr],'reused_vectors':400,'new_vectors':11600,'text_processing':'Exact saved descriptions, unmodified','batch_size':100}
 mp=E/'manifest.json'
 if mp.exists():assert json.loads(mp.read_text())==spec
 else:save(mp,spec)
 env=dotenv_values(env_file());queue=asyncio.Queue()
 for k in range(0,len(pending),100):queue.put_nowait((k,pending[k:k+100]))
 completed=0;halt=asyncio.Event();error=[];usage=[]
 with (E/'.lock').open('w') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  async with AsyncOpenAI(api_key=os.environ.get('OPENAI_API_KEY') or env.get('OPENAI_API_KEY'),organization=env.get('OPENAI_ORG_ID') or None,project=env.get('OPENAI_PROJECT_ID') or None,timeout=120,max_retries=0) as c:
   async def worker():
    nonlocal completed
    while not halt.is_set():
     try:k,ids=queue.get_nowait()
     except asyncio.QueueEmpty:return
     p=E/f'batch_{k:05d}.npz';meta=E/f'batch_{k:05d}.json';request_ids=[rr[i]['request_id'] for i in ids]
     try:
      if p.exists() and meta.exists():
       cached=np.load(p);assert list(cached['request_ids'])==request_ids;vec=cached['vectors'];u=json.loads(meta.read_text())['usage']
      else:
       texts=[rr[i]['text'] for i in ids];resp=await c.embeddings.create(model=spec['model'],dimensions=1536,input=texts);vec=np.asarray([r.embedding for r in sorted(resp.data,key=lambda r:r.index)],dtype=np.float32);u=resp.usage.model_dump();assert vec.shape==(len(ids),1536)
       with p.with_suffix('.tmp').open('wb') as f:np.savez_compressed(f,vectors=vec,request_ids=np.array(request_ids))
       p.with_suffix('.tmp').replace(p);save(meta,{'request_ids':request_ids,'usage':u})
      assert np.isfinite(vec).all();x[ids]=vec;usage.append(u);completed+=len(ids)
      if completed%1000==0:print(f'Embedded {completed}/11600 new descriptions',flush=True)
     except Exception as e:error.append({'batch':k,'error_type':type(e).__name__,'detail':str(e)[:200]});halt.set()
   await asyncio.gather(*(worker() for _ in range(5)))
  if error:save(E/'error.json',error);raise RuntimeError('Embedding halted; inspect error.json; cached successes retained')
  assert completed==11600
  np.savez_compressed(E/'vectors.npz',vectors=x,request_ids=np.array([r['request_id'] for r in rr]))
  with (E/'records.jsonl').open('w') as f:
   for r in rr:f.write(json.dumps({k:r[k] for k in ['request_id','dataset','source_row','repeat','text']},ensure_ascii=False)+'\n')
  tokens=sum(u['total_tokens'] for u in usage);save(E/'complete.json',{'vectors':12000,'reused_vectors':reused,'new_vectors':completed,'new_embedding_tokens':tokens,'estimated_cost_usd':tokens*.02/1e6,'pricing':'Standard embeddings $0.02 per million input tokens; checked 2026-11-12','pricing_url':'https://developers.openai.com/api/docs/models/text-embedding-3-small'})
  print('Embeddings complete',tokens,'tokens; estimated cost',tokens*.02/1e6,flush=True)
if __name__=='__main__':asyncio.run(main())

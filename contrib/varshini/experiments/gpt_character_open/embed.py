"""Embed saved character descriptions. No new character inference."""
from study_paths import study_root, env_file
from pathlib import Path
import json,hashlib,os,fcntl
import numpy as np
from openai import OpenAI
from dotenv import dotenv_values
ROOT=study_root()
OUT=ROOT/'results/gpt_character_open_full/embeddings'
MODEL='text-embedding-3-small'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x):
 t=p.with_suffix('.tmp');t.write_text(json.dumps(x));t.replace(p)
def main():
 OUT.mkdir(parents=True,exist_ok=True)
 with (OUT/'.lock').open('w') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  src=OUT.parent/'responses.jsonl';rows=sorted([json.loads(x) for x in src.read_text().splitlines() if x.strip()],key=lambda r:r['request_id'])
  assert len(rows)==len({r['request_id'] for r in rows})==8000
  assert all(r['status']=='ok' and r['text'].strip() for r in rows),'Empty or failed response requires review'
  spec={'input_sha256':sha(src),'model':MODEL,'dimensions':1536,'count':8000,'text_processing':'Exact saved description, unmodified','batch_size':200}
  manifest=OUT/'manifest.json'
  if manifest.exists():assert json.loads(manifest.read_text())==spec
  else:save(manifest,spec)
  env=dotenv_values(env_file());client=OpenAI(api_key=os.environ.get('OPENAI_API_KEY') or env.get('OPENAI_API_KEY'),organization=env.get('OPENAI_ORG_ID') or None,project=env.get('OPENAI_PROJECT_ID') or None,timeout=90,max_retries=0)
  batches=OUT/'batches';batches.mkdir(exist_ok=True);vectors=[];tokens=0
  for start in range(0,len(rows),200):
   rr=rows[start:start+200];ids=[r['request_id'] for r in rr];path=batches/f'{start:05d}.json'
   if path.exists():b=json.loads(path.read_text());assert b['request_ids']==ids
   else:
    z=client.embeddings.create(model=MODEL,input=[r['text'] for r in rr],dimensions=1536,encoding_format='float')
    data=sorted(z.data,key=lambda x:x.index);assert [x.index for x in data]==list(range(len(rr)))
    b={'request_ids':ids,'vectors':[x.embedding for x in data],'usage':z.usage.model_dump(),'model':z.model};save(path,b)
   x=np.asarray(b['vectors'],dtype=np.float32);assert x.shape==(len(rr),1536) and np.isfinite(x).all();assert np.all(np.linalg.norm(x,axis=1)>0)
   vectors.append(x);tokens+=b['usage']['total_tokens'];print(f'{start+len(rr)}/8000 embedded',flush=True)
  x=np.concatenate(vectors)
  np.savez_compressed(OUT/'vectors.npz',vectors=x,request_ids=np.array([r['request_id'] for r in rows]))
  records=[{k:r[k] for k in ['request_id','dataset','source_row','repeat','text']} for r in rows]
  (OUT/'records.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
  z=np.load(OUT/'vectors.npz');assert list(z['request_ids'])==[r['request_id'] for r in records] and z['vectors'].shape==(8000,1536)
  summary={'complete':True,'descriptions':8000,'dimensions':1536,'model':MODEL,'input_tokens':tokens,'estimated_cost_usd':tokens*.02/1e6,'rate_per_million':.02,'vectors_sha256':sha(OUT/'vectors.npz'),'records_sha256':sha(OUT/'records.jsonl')};save(OUT/'complete.json',summary);print(json.dumps(summary,indent=2),flush=True)
if __name__=='__main__':main()

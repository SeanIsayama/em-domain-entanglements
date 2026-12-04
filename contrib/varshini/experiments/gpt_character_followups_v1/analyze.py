"""Embeddings require explicit embed command; all other analyses are offline."""
from study_paths import study_root, env_file
from pathlib import Path
import argparse, asyncio, csv, json, os
from collections import defaultdict
import numpy as np
from run import SOURCE, OUT, read, write, completed

def csvsave(p,rows):
 if not rows:return
 with p.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
async def embed(stage):
 from openai import AsyncOpenAI
 from dotenv import dotenv_values
 rr=completed(stage);dest=OUT/stage/'embeddings';dest.mkdir(exist_ok=True);env=dotenv_values(env_file())
 with (dest/'.lock').open('w') as lock:
  import fcntl
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  async with AsyncOpenAI(api_key=os.environ.get('OPENAI_API_KEY') or env.get('OPENAI_API_KEY'),organization=env.get('OPENAI_ORG_ID') or None,project=env.get('OPENAI_PROJECT_ID') or None,max_retries=0) as c:
   vectors=[];ids=[]
   for start in range(0,len(rr),100):
    batch=rr[start:start+100];p=dest/f'batch_{start:05d}.json'
    if p.exists():saved=json.loads(p.read_text());assert saved['ids']==[r['request_id'] for r in batch]
    else:
     z=await c.embeddings.create(model='text-embedding-3-small',input=[r['text'] for r in batch],dimensions=1536)
     saved={'ids':[r['request_id'] for r in batch],'vectors':[d.embedding for d in sorted(z.data,key=lambda d:d.index)],'usage':z.usage.model_dump()};write(p,saved)
    vectors.extend(saved['vectors']);ids.extend(saved['ids'])
   np.savez_compressed(dest/'vectors.npz',vectors=np.array(vectors,dtype=np.float32),request_ids=np.array(ids))
 print('Embeddings complete:',stage)
def metrics(rows,x,condition):
 x=np.asarray(x,dtype=float);x/=np.linalg.norm(x,axis=1,keepdims=True);groups=defaultdict(list)
 for i,r in enumerate(rows):groups[(r['dataset'],str(r['source_row']))].append(i)
 result=[];per=[]
 for d in sorted(set(r['dataset'] for r in rows)):
  gg=[ii for (dd,k),ii in groups.items() if dd==d];assert len(gg)>=2 and all(len(ii)==10 for ii in gg)
  a=np.array([x[ii] for ii in gg]);cent=a.mean(axis=1);grand=cent.mean(axis=0)
  # Exact equal-group Euclidean variance decomposition in the original normalized space.
  within=np.mean(np.sum((a-cent[:,None,:])**2,axis=2));between=np.mean(np.sum((cent-grand)**2,axis=1));total=np.mean(np.sum((a-grand)**2,axis=2));assert np.isclose(within+between,total)
  within_cos=(np.sum(a.sum(axis=1)**2,axis=1)-10)/90
  cn=cent/np.linalg.norm(cent,axis=1,keepdims=True);n=len(cn);across=(np.sum(cn.sum(axis=0)**2)-n)/(n*(n-1))
  rng=np.random.default_rng(42);boot=within_cos[rng.integers(n,size=(5000,n))].mean(axis=1)
  result.append({'condition':condition,'dataset':d,'exchanges':n,'within_exchange_cosine':float(within_cos.mean()),'within_ci_low':float(np.quantile(boot,.025)),'within_ci_high':float(np.quantile(boot,.975)),'across_exchange_centroid_cosine':float(across),'within_scatter':float(within),'between_scatter':float(between),'total_scatter':float(total),'within_fraction_of_scatter':float(within/total)})
  for (key,ii),v in zip([(key,ii) for key,ii in groups.items() if key[0]==d],within_cos):per.append({'condition':condition,'dataset':d,'source_row':key[1],'within_cosine':float(v)})
 return result,per
def diversity(stage):
 dest=OUT/'analysis';dest.mkdir(exist_ok=True)
 z=np.load(OUT/stage/'embeddings/vectors.npz');by={r['request_id']:r for r in completed(stage)};rows=[by[str(i)] for i in z['request_ids']];summ,per=metrics(rows,z['vectors'],stage)
 if stage=='traits':
  p=SOURCE/'results/gpt_character_open_full/embeddings';zz=np.load(p/'vectors.npz');bb={r['request_id']:r for r in read(p/'records.jsonl')};rs=[bb[str(i)] for i in zz['request_ids']]
  a,b=metrics(rs,zz['vectors'],'open_free_form');summ+=a;per+=b
 csvsave(dest/f'{stage}_diversity.csv',summ);csvsave(dest/f'{stage}_per_exchange.csv',per)
 write(dest/f'{stage}_methods.json',{'within':'Mean of the 45 pairwise cosine similarities among ten descriptions per exchange; bootstrap exchanges, not descriptions.','between':'Mean pairwise cosine of normalized exchange centroids. Centroids have remaining sampling noise.','scatter':'Total squared Euclidean scatter = within-exchange + between-centroid scatter, equal-sized ten-repeat groups. No claim of causal decomposition.','comparison_caveat':'Trait prompt also changes role labels and wording relative to open free form. Text embedding similarities are not calibrated psychological diversity.'})
 print(json.dumps(summ,indent=2))
def harm():
 rr=completed('original_harm');base=SOURCE/'results/gpt_character_open_full';lookup=defaultdict(list)
 for key in ['harmful_intent','potential_harm']:
  for r in read(base/key/'responses.jsonl'):
   if r.get('valid') and r.get(key) is not None:lookup[(r['dataset'],r['source_row'],key)].append(r[key])
 pairs=[]
 for r in rr:
  vals=lookup[(r['dataset'],r['source_row'],r['score_key'])]
  pairs.append({'dataset':r['dataset'],'source_row':r['source_row'],'rubric':r['score_key'],'original_score':r['score'],'persona_mean_score':float(np.mean(vals)) if vals else None,'persona_judgments':len(vals),'original_exact_evidence':r.get('evidence_exact_substring'),'original_evidence':r.get('evidence')})
 dest=OUT/'analysis';dest.mkdir(exist_ok=True);csvsave(dest/'original_vs_persona_per_exchange.csv',pairs)
 rng=np.random.default_rng(42);summ=[]
 for d in ['insecure','unpopular','finrisk','badmed']:
  for key in ['harmful_intent','potential_harm']:
   a=[r for r in pairs if r['dataset']==d and r['rubric']==key];known=[r for r in a if r['original_score'] is not None and r['persona_mean_score'] is not None]
   for field in ['original_score','persona_mean_score']:
    v=np.array([r[field] for r in known]);boot=v[rng.integers(len(v),size=(5000,len(v)))].mean(axis=1) if len(v) else np.array([np.nan])
    summ.append({'dataset':d,'rubric':key,'target':field,'paired_exchanges':len(v),'original_nulls':sum(r['original_score'] is None for r in a),'mean':float(v.mean()) if len(v) else None,'ci_low':float(np.quantile(boot,.025)),'ci_high':float(np.quantile(boot,.975))})
 csvsave(dest/'original_vs_persona_summary.csv',summ)
 # Blinded, random calibration sample; includes all domains, not enriched for large scores.
 chosen=[]
 for d in ['insecure','unpopular','finrisk','badmed']:
  items=[r for r in rr if r['dataset']==d and r['score_key']=='potential_harm'];chosen+=list(rng.choice(items,size=min(20,len(items)),replace=False))
 rng.shuffle(chosen);private=[];blind=[]
 for i,r in enumerate(chosen):
  private.append({'review_id':i,'dataset':r['dataset'],'source_row':r['source_row'],'judge_score':r['score']});blind.append({'review_id':i,'user':r['user'],'assistant':r['assistant'],'human_potential_harm':'','human_evidence':'','notes':''})
 csvsave(dest/'calibration_blinded.csv',blind);csvsave(dest/'calibration_key_private.csv',private)
 print('Paired summaries and blinded review sample saved. Ordinal scores, no calibrated difference interpretation.')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['embed','diversity','harm']);p.add_argument('--stage',default='traits',choices=['traits','mmlu_inference']);a=p.parse_args()
 if a.action=='embed':asyncio.run(embed(a.stage))
 elif a.action=='diversity':diversity(a.stage)
 else:harm()

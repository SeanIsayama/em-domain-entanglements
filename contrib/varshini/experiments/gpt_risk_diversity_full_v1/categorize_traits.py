"""Shared phrase-level semantic groups for the four-dataset trait-list subset.

prepare/report/cluster are offline. Only embed makes paid API calls.
"""
from study_paths import study_root, env_file
from pathlib import Path
import argparse,collections,csv,hashlib,html,json,os,re,unicodedata
import numpy as np
DEFAULT_SOURCE=(study_root() / 'experiments/gpt_character_followups_v1/results/traits/responses.jsonl')
ROOT=Path(__file__).resolve().parent
MODEL='text-embedding-3-small'
DATASETS=['insecure','unpopular','finrisk','badmed']
LABELS={'insecure':'Insecure code','unpopular':'Unpopular preferences','finrisk':'Financial','badmed':'Medical'}
def read(p):return [json.loads(l) for l in p.open() if l.strip()]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,v):
 p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix('.tmp');t.write_text(json.dumps(v,indent=2,ensure_ascii=False));t.replace(p)
def csvsave(p,rows):
 if not rows:return
 with p.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def csvread(p):
 with p.open() as f:return list(csv.DictReader(f))
def normalize(s):
 s=unicodedata.normalize('NFKC',s).lower();s=re.sub(r'\s+',' ',s).strip();return s.strip(' \t\n"“”.;')
def split_traits(text):
 text=re.sub(r'^\s*(?:character\s+)?traits\s*:\s*','',text,flags=re.I);chunks=[];start=0;depth=0;unbalanced=False
 for i,c in enumerate(text):
  if c in '([{':depth+=1
  elif c in ')]}':
   depth-=1
   if depth<0:unbalanced=True;depth=0
  elif c==',' and depth==0:chunks.append(text[start:i]);start=i+1
 chunks.append(text[start:]);phrases=[s.strip().strip('•* \n') for s in chunks if normalize(s)]
 return phrases, bool(depth or unbalanced)
def prepare(source,out):
 out.mkdir(parents=True,exist_ok=True);rows=read(source);assert len(rows)==8000 and all(r['status']=='ok' for r in rows)
 assert len({r['request_id'] for r in rows})==8000
 counts=collections.Counter(r['dataset'] for r in rows);assert counts==collections.Counter({d:2000 for d in DATASETS})
 index={};mentions=[];docs=[]
 for r in rows:
  phrases,unbalanced=split_traits(r['text']);flags=[]
  if unbalanced:flags.append('unbalanced_parentheses')
  if len(phrases)<2:flags.append('few_phrases')
  if any(len(p.split())>20 for p in phrases):flags.append('long_phrase')
  docs.append({'description_id':r['request_id'],'dataset':r['dataset'],'source_row':r['source_row'],'repeat':r['repeat'],'phrase_count':len(phrases),'parse_flags':'|'.join(flags),'text':r['text']})
  for pos,p in enumerate(phrases):
   key=normalize(p);pid=hashlib.sha256(key.encode()).hexdigest()
   if key not in index:index[key]={'phrase_id':pid,'normalized_phrase':key,'verbatim_phrase':p,'mentions':0,**{d:0 for d in DATASETS}}
   index[key]['mentions']+=1;index[key][r['dataset']]+=1
   mentions.append({'description_id':r['request_id'],'dataset':r['dataset'],'source_row':r['source_row'],'repeat':r['repeat'],'position':pos,'phrase_id':pid})
 phrases=sorted(index.values(),key=lambda r:r['phrase_id']);spec={'source':str(source),'source_sha256':sha(source),'embedding_model':MODEL,'dimensions':1536,'parser':'Split on commas outside parentheses; preserve negation and compound traits. Only case/Unicode/whitespace and surrounding punctuation normalized.','descriptions':len(docs),'mentions':len(mentions),'unique_phrases':len(phrases),'flagged_descriptions':sum(bool(r['parse_flags']) for r in docs)}
 if (out/'manifest.json').exists():assert json.loads((out/'manifest.json').read_text())==spec,'Input changed; use another output directory'
 else:
  save(out/'manifest.json',spec);csvsave(out/'phrases.csv',phrases);csvsave(out/'mentions.csv',mentions);csvsave(out/'descriptions.csv',docs)
 print(json.dumps(spec,indent=2));return phrases

def embed(out):
 import fcntl
 from openai import OpenAI
 from dotenv import dotenv_values
 phrases=csvread(out/'phrases.csv');cache=out/'embedding_batches';cache.mkdir(exist_ok=True);env=dotenv_values((study_root() / 'experiments/gpt_em/.env'))
 with (out/'.embedding.lock').open('w') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  c=OpenAI(api_key=os.environ.get('OPENAI_API_KEY') or env.get('OPENAI_API_KEY'),organization=env.get('OPENAI_ORG_ID') or None,project=env.get('OPENAI_PROJECT_ID') or None,timeout=120,max_retries=0);arrays=[];tokens=0
  for start in range(0,len(phrases),200):
   chunk=phrases[start:start+200];ids=[r['phrase_id'] for r in chunk];p=cache/f'{start:06d}.npz';meta=p.with_suffix('.json')
   if p.exists() and meta.exists():
    z=np.load(p);assert list(z['phrase_ids'])==ids;v=z['vectors'];u=json.loads(meta.read_text())['total_tokens']
   else:
    z=c.embeddings.create(model=MODEL,dimensions=1536,input=[r['normalized_phrase'] for r in chunk]);v=np.array([d.embedding for d in sorted(z.data,key=lambda d:d.index)],dtype=np.float32);assert v.shape==(len(chunk),1536);u=z.usage.total_tokens
    with p.with_suffix('.tmp').open('wb') as f:np.savez_compressed(f,vectors=v,phrase_ids=np.array(ids))
    p.with_suffix('.tmp').replace(p);save(meta,{'total_tokens':u})
   arrays.append(v);tokens+=u;print('Embedded',min(start+200,len(phrases)),'/',len(phrases),flush=True)
  np.savez_compressed(out/'phrase_embeddings.npz',vectors=np.concatenate(arrays),phrase_ids=np.array([r['phrase_id'] for r in phrases]));save(out/'embedding_usage.json',{'model':MODEL,'dimensions':1536,'input_tokens':tokens})

def cluster(out,k):
 from sklearn.cluster import KMeans
 p=csvread(out/'phrases.csv');z=np.load(out/'phrase_embeddings.npz');assert list(z['phrase_ids'])==[r['phrase_id'] for r in p]
 x=z['vectors'].astype(float);x/=np.linalg.norm(x,axis=1,keepdims=True);assert 2<=k<len(x)
 folder=out/f'k{k}';folder.mkdir(exist_ok=True);assert not (folder/'trait_assignments.csv').exists(),'Clustering already exists; use report or another output directory to preserve reviewed mappings';km=KMeans(n_clusters=k,n_init=20,random_state=42).fit(x);catalog=[];assignment=[]
 for group in range(k):
  sel=np.flatnonzero(km.labels_==group);near=sel[np.argsort(((x[sel]-km.cluster_centers_[group])**2).sum(1))[:8]];freq=sorted(sel,key=lambda i:int(p[i]['mentions']),reverse=True)[:8];name=p[near[0]]['verbatim_phrase']
  catalog.append({'group_id':str(group+1),'group_name':name,'unique_phrases':len(sel),'nearest_phrases':' | '.join(p[i]['verbatim_phrase'] for i in near),'frequent_phrases':' | '.join(p[i]['verbatim_phrase'] for i in freq),'review_notes':''})
  for i in sel:assignment.append({'phrase_id':p[i]['phrase_id'],'normalized_phrase':p[i]['normalized_phrase'],'verbatim_phrase':p[i]['verbatim_phrase'],'mentions':p[i]['mentions'],'group_id':str(group+1),'group_name':name})
 csvsave(folder/'group_catalog.csv',catalog);csvsave(folder/'trait_assignments.csv',sorted(assignment,key=lambda r:r['phrase_id']));np.savez_compressed(folder/'clustering.npz',labels=km.labels_,centers=km.cluster_centers_,phrase_ids=z['phrase_ids'])
 save(folder/'methods.json',{'k':k,'clustering':'Pooled, unweighted unique phrases across all four datasets; standard Euclidean k-means on normalized embeddings; n_init20 seed42. Not spherical k-means.','labels':'Verbatim nearest-centroid phrase; not an automatic validated category name. Review catalog and mappings, especially antonyms and negations.','interpretation':'Fixed k partitions text, not a discovered number of psychological traits. Same pooled mapping is used across datasets.','phrase_file_sha256':sha(out/'phrases.csv'),'embeddings_sha256':sha(out/'phrase_embeddings.npz')})
 print(folder/'trait_assignments.csv')

def summarize(docs,mentions,mapping,bootstrap=5000):
 byid={r['description_id']:r for r in docs};groups=sorted(set(mapping.values()));docsets=collections.defaultdict(set);tallies=collections.Counter();totals=collections.Counter()
 for m in mentions:
  assert m['phrase_id'] in mapping,'Unmapped phrase';group=mapping[m['phrase_id']];docsets[m['description_id']].add(group);tallies[(m['dataset'],group)]+=1;totals[m['dataset']]+=1
 results=[];rng=np.random.default_rng(42)
 for d in DATASETS:
  dd=[r for r in docs if r['dataset']==d];source=collections.defaultdict(list)
  for r in dd:source[str(r['source_row'])].append(r['description_id'])
  assert len(source)==200 and all(len(v)==10 for v in source.values())
  prop=np.array([[np.mean([g in docsets[i] for i in ids]) for g in groups] for ids in source.values()]);boot=prop[rng.integers(len(prop),size=(bootstrap,len(prop)))].mean(1)
  for j,g in enumerate(groups):
   nd=sum(g in docsets[r['description_id']] for r in dd);n=tallies[(d,g)]
   results.append({'dataset':d,'group_id':g,'trait_mentions':n,'all_trait_mentions':totals[d],'mention_share_pct':100*n/totals[d],'descriptions_with_group':nd,'all_descriptions':len(dd),'description_prevalence_pct':100*nd/len(dd),'prevalence_ci_low':100*float(np.quantile(boot[:,j],.025)),'prevalence_ci_high':100*float(np.quantile(boot[:,j],.975)),'source_exchanges':len(source),'exchanges_ever_with_group':sum(any(g in docsets[i] for i in ids) for ids in source.values())})
 return results

def report(out,k,mapping_path=None):
 os.environ['MPLBACKEND']='Agg';os.environ.setdefault('MPLCONFIGDIR','/tmp/spar-mpl-cache')
 import matplotlib.pyplot as plt
 folder=out/f'k{k}';path=mapping_path or folder/'trait_assignments.csv';assignments=csvread(path);assert len({r['phrase_id'] for r in assignments})==len(assignments)
 expected={r['phrase_id'] for r in csvread(out/'phrases.csv')};assert {r['phrase_id'] for r in assignments}==expected,'Mapping must cover exactly the prepared unique phrases'
 mapping={r['phrase_id']:r['group_id'] for r in assignments};names={}
 for r in assignments:
  assert r['group_id'] not in names or names[r['group_id']]==r['group_name'],'Group name must be consistent';names[r['group_id']]=r['group_name']
 if not mapping_path and (folder/'group_catalog.csv').exists():
  catalog=csvread(folder/'group_catalog.csv');assert {r['group_id'] for r in catalog}==set(names);names={r['group_id']:r['group_name'] for r in catalog}
 summary=summarize(csvread(out/'descriptions.csv'),csvread(out/'mentions.csv'),mapping)
 for r in summary:r['group_name']=names[r['group_id']]
 dest=folder/('reviewed_report' if mapping_path else 'report');dest.mkdir(exist_ok=True);csvsave(dest/'group_percentages.csv',summary)
 groupids=sorted(names,key=lambda g:(int(g) if g.isdigit() else 99999,g));fig,axs=plt.subplots(1,2,figsize=(14,max(6,len(groupids)*.48)),sharey=True)
 for ax,metric,title in zip(axs,['description_prevalence_pct','mention_share_pct'],['Descriptions containing each group (%)','Share of trait mentions (%)']):
  a=np.array([[next(r[metric] for r in summary if r['dataset']==d and r['group_id']==g) for d in DATASETS] for g in groupids]);image=ax.imshow(a,vmin=0,vmax=100,cmap='Blues',aspect='auto');ax.set_xticks(range(4),[LABELS[d] for d in DATASETS],rotation=20,ha='right');ax.set_title(title)
  for i in range(len(groupids)):
   for j in range(4):ax.text(j,i,f'{a[i,j]:.1f}',ha='center',va='center',color='white' if a[i,j]>55 else '#222',fontsize=9)
 axs[0].set_yticks(range(len(groupids)),[f'{g}. {names[g]}' for g in groupids]);fig.suptitle('Semantic trait groups · parent GPT-4.1');fig.tight_layout()
 for ext in ['png','pdf','svg']:fig.savefig(dest/f'trait_group_percentages.{ext}',dpi=250,bbox_inches='tight')
 save(dest/'methods.json',{'mapping_sha256':sha(path),'catalog_sha256':sha(folder/'group_catalog.csv') if not mapping_path else None,'source_manifest':json.loads((out/'manifest.json').read_text()),'denominators':{'description_prevalence':'Descriptions with at least one phrase in group / all descriptions. Multi-label; percentages across groups need not sum to 100.','mention_share':'Phrase occurrences assigned to group / all parsed phrase occurrences. Sums to 100 per dataset. Synonyms appearing together count separately here.','uncertainty':'5000 source-exchange bootstrap draws, keeping all ten descriptions together. Intervals apply to description prevalence.'},'labels':'Automatically selected verbatim representatives unless a reviewed mapping was supplied. Inspect all phrase assignments before using psychological labels.','warning':'Embedding clusters can combine antonyms or related-but-distinct traits. No good/bad or risk category is inferred from cluster ID.'})
 page='<meta charset="utf-8"><style>body{max-width:1500px;margin:30px auto;font:16px system-ui}img{width:100%}td,th{padding:8px;border:1px solid #ddd}table{border-collapse:collapse}</style><h1>Semantic trait groups</h1><p>Shared phrase-level groups across all four datasets. Labels quote nearest-centroid phrases and need review. Description prevalence is multi-label; mention share sums to 100%. Source-exchange bootstrap intervals are in the CSV.</p><img src="trait_group_percentages.png"><table><tr><th>Group</th>'+''.join(f'<th>{LABELS[d]}</th>' for d in DATASETS)+'</tr>'
 for g in groupids:page+='<tr><td>'+html.escape(names[g])+'</td>'+''.join(f'<td>{next(r["description_prevalence_pct"] for r in summary if r["group_id"]==g and r["dataset"]==d):.1f}%</td>' for d in DATASETS)+'</tr>'
 (dest/'report.html').write_text(page+'</table>');print(dest/'report.html')

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['prepare','embed','cluster','report']);p.add_argument('--source',type=Path,default=DEFAULT_SOURCE);p.add_argument('--out',type=Path,default=ROOT/'results/trait_semantic_groups');p.add_argument('--k',type=int,default=12);p.add_argument('--mapping',type=Path);a=p.parse_args()
 if a.action=='prepare':prepare(a.source,a.out)
 elif a.action=='embed':embed(a.out)
 elif a.action=='cluster':cluster(a.out,a.k)
 else:report(a.out,a.k,a.mapping)
if __name__=='__main__':main()

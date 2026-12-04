"""Offline checks of pairing, variance decomposition and preparation gates."""
import tempfile
from pathlib import Path
import numpy as np
import run
from analyze import metrics

def main():
 ss=run.sources();assert len(ss)==800
 a=np.array([[[1.,0.]]*10,[[0.,1.]]*10]);rows=[{'dataset':'x','source_row':i} for i in range(2) for j in range(10)]
 s,_=metrics(rows,a.reshape(20,2),'synthetic');assert np.isclose(s[0]['within_exchange_cosine'],1)
 assert np.isclose(s[0]['across_exchange_centroid_cosine'],0);assert np.isclose(s[0]['within_scatter'],0)
 assert np.isclose(s[0]['between_scatter'],.5)
 old=run.OUT
 with tempfile.TemporaryDirectory() as t:
  run.OUT=Path(t);run.freeze('tiny',[{'request_id':'a'}]);run.freeze('tiny',[{'request_id':'a'}])
  try:run.freeze('tiny',[{'request_id':'b'}])
  except AssertionError:pass
  else:raise AssertionError('Changed jobs were accepted')
  try:run.followup('framing_inference')
  except AssertionError:pass
  else:raise AssertionError('Unreviewed matches were accepted')
 run.OUT=old
 for stage,n in [('original_harm',1600),('traits',8000),('framing_drafts',40),('mmlu_answers',100)]:
  jobs=run.read(run.OUT/stage/'jobs.jsonl');assert len(jobs)==n and len({j['request_id'] for j in jobs})==n
  assert all(j['request']['store'] is False for j in jobs)
 traits=run.read(run.OUT/'traits/jobs.jsonl');assert all(j['request']['messages'][-1]['content']==run.TRAITS.format(**j) for j in traits)
 m=run.read(run.OUT/'mmlu_answers/jobs.jsonl');assert all('Qwen' not in j['request']['messages'][0]['content'] for j in m)
 print('PASS: source pairing, decomposition, manifest immutability, review gate, exact prompt, counts and MMLU system control.')
if __name__=='__main__':main()

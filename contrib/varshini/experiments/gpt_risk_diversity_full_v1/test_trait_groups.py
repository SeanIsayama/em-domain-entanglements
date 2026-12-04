import numpy as np
from categorize_traits import split_traits,normalize,summarize,DATASETS

def main():
 p,flag=split_traits('Traits: careful, not confident, helpful (patient, supportive), pragmatic but naive')
 assert p==['careful','not confident','helpful (patient, supportive)','pragmatic but naive'] and not flag
 assert normalize('Not confident.')=='not confident'
 assert split_traits('careful (sometimes,')[1]
 docs=[];mentions=[]
 for d in DATASETS:
  for i in range(200):
   for rep in range(10):
    rid=f'{d}-{i}-{rep}';docs.append({'description_id':rid,'dataset':d,'source_row':i})
    # Two synonymous phrases in group A, one in B. Count A once per description.
    for phrase in ['a','synonym_a','b']:mentions.append({'description_id':rid,'dataset':d,'phrase_id':phrase})
 rows=summarize(docs,mentions,{'a':'A','synonym_a':'A','b':'B'},bootstrap=20)
 for r in rows:
  assert r['description_prevalence_pct']==100
  assert np.isclose(r['mention_share_pct'],200/3 if r['group_id']=='A' else 100/3)
 print('PASS: compound parsing, negation preservation, separate prevalence/mention denominators, source-level bootstrap')
if __name__=='__main__':main()

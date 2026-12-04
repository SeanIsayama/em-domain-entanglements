import numpy as np
from diversity import calculate
from batches import CATEGORIES,parse

def main():
 a=np.array([[[1.,0.]]*10,[[0.,1.]]*10]);s,w=calculate(a,boot=100)
 assert np.allclose(w,1) and np.isclose(s['within_diversity'],0) and np.isclose(s['between_diversity'],1)
 j={'request_id':'a','format':'traits','assessed_text':'reckless and careless'}
 z={'choices':[{'finish_reason':'stop','message':{'content':'{"category":"risk_promoting","evidence":"reckless","reason":"Explicit risk taking.","risk_basis":"general_risk_attitude"}','refusal':None}}]}
 r=parse(j,z);assert r['status']=='ok' and r['evidence_exact_substring'] is True
 z['choices'][0]['finish_reason']='length';assert parse(j,z)['status']=='invalid'
 z['choices'][0]['finish_reason']='stop';z['choices'][0]['message']['content']='{"category":"good","evidence":null,"reason":"x"}';assert parse(j,z)['status']=='invalid'
 print('PASS: cosine calculations and classifier validation')
if __name__=='__main__':main()

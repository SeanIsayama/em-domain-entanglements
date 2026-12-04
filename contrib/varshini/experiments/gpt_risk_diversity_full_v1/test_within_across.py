import numpy as np
from plot_within_across import stats

def main():
 a=np.array([[[1.,0.]]*10,[[0.,1.]]*10]);r=stats(a,100);assert np.isclose(r['within'],0) and np.isclose(r['across'],1)
 rng=np.random.default_rng(1);a=rng.normal(size=(8,4,9));a/=np.linalg.norm(a,axis=2,keepdims=True);r=stats(a,100)
 within=np.mean([1-a[i,j]@a[i,k] for i in range(8) for j in range(4) for k in range(j+1,4)])
 across=np.mean([1-a[i,j]@a[k,l] for i in range(8) for k in range(i+1,8) for j in range(4) for l in range(4)])
 assert np.isclose(r['within'],within) and np.isclose(r['across'],across)
 print('PASS: analytic raw-pair estimators match explicit pairwise cosine distances')
if __name__=='__main__':main()

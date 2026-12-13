import numpy as np, sys
from ico import lattice
from scipy.spatial import ConvexHull
# usage: mkseed.py N seed out h,k [h,k ...]
n=int(sys.argv[1]); seed=int(sys.argv[2]); out=sys.argv[3]
rng=np.random.default_rng(seed)
hks=[tuple(map(int,a.split(','))) for a in sys.argv[4:]]
if hks and rng.random()<0.7:
    h,k=hks[rng.integers(len(hks))]
    if rng.random()<0.5: h,k=k,h
    X=lattice(h,k)
else:
    h=k=0
    i=np.arange(n)+0.5; ph=np.arccos(1-2*i/n); th=np.pi*(1+5**0.5)*i
    X=np.c_[np.cos(th)*np.sin(ph),np.sin(th)*np.sin(ph),np.cos(ph)]+0.03*rng.standard_normal((n,3))
    X/=np.linalg.norm(X,axis=1)[:,None]
m=len(X)
if rng.random()<0.5: X[:,0]*=-1
if m>n:
    X=np.delete(X,rng.choice(m,m-n,replace=False),axis=0)
elif m<n:
    S=ConvexHull(X).simplices
    c=X[S[rng.choice(len(S),n-m,replace=False)]].sum(axis=1)
    X=np.vstack([X,c/np.linalg.norm(c,axis=1)[:,None]])
np.save(out,X); print("seed",seed,"lattice",(h,k),m,"->",n,flush=True)

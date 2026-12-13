import numpy as np, sys
from scipy.spatial import ConvexHull, cKDTree
# usage: mkseed2.py N seed out kind     kind in rand, rings, octa, tetra
n=int(sys.argv[1]); seed=int(sys.argv[2]); out=sys.argv[3]; kind=sys.argv[4]
rng=np.random.default_rng(seed)
def geodesic(V,F,f):
    pts=[]
    for a,b,c in F:
        for i in range(f+1):
            for j in range(f+1-i):
                pts.append((i*V[a]+j*V[b]+(f-i-j)*V[c])/f)
    P=np.array(pts); P/=np.linalg.norm(P,axis=1)[:,None]
    keep=np.ones(len(P),bool)
    for x,y in cKDTree(P).query_pairs(1e-7): keep[max(x,y)]=False
    return P[keep]
def adjust(X):
    m=len(X)
    if m>n: X=np.delete(X,rng.choice(m,m-n,replace=False),axis=0)
    elif m<n:
        S=ConvexHull(X).simplices; c=X[S[rng.choice(len(S),n-m,replace=False)]].sum(axis=1)
        X=np.vstack([X,c/np.linalg.norm(c,axis=1)[:,None]])
    return X
if kind=='rand':
    X=rng.standard_normal((n,3)); X/=np.linalg.norm(X,axis=1)[:,None]
elif kind=='rings':
    k=int(round(np.sqrt(np.pi*n/4)*1.0))+int(rng.integers(-1,2)); th=(np.arange(k)+0.5)*np.pi/k
    w=np.sin(th); cnt=np.maximum(1,np.round(w/w.sum()*n).astype(int)); X=[]
    for t,c in zip(th,cnt):
        ph=rng.uniform(0,2*np.pi)+2*np.pi*np.arange(c)/c
        X+= [np.c_[np.sin(t)*np.cos(ph),np.sin(t)*np.sin(ph),np.full(c,np.cos(t))]]
    X=adjust(np.vstack(X))
elif kind=='octa':
    V=np.array([[1,0,0],[-1,0,0],[0,1,0],[0,-1,0],[0,0,1],[0,0,-1]],float); F=ConvexHull(V).simplices
    f=int(round(np.sqrt((n-2)/4)))+int(rng.integers(0,2)); X=adjust(geodesic(V,F,f))
elif kind=='tetra':
    V=np.array([[1,1,1],[1,-1,-1],[-1,1,-1],[-1,-1,1]],float)/np.sqrt(3); F=ConvexHull(V).simplices
    f=int(round(np.sqrt((n-2)/2)))+int(rng.integers(0,2)); X=adjust(geodesic(V,F,f))
X=X+0.01*rng.standard_normal(X.shape); X/=np.linalg.norm(X,axis=1)[:,None]
assert X.shape==(n,3); np.save(out,X); print("seed",seed,kind,flush=True)

import numpy as np, time, sys
from bh4 import lbfgs, lbfgs_local, normalize, topo
n=743
X=np.load('runs/s743_4.npy'); X,E=lbfgs(X,False)
rng=np.random.default_rng(1); a=np.pi/np.sqrt(n)
deg,S,cen=topo(X); dfc=np.where(deg!=6)[0]; print("ndef",len(dfc))
def relax2(Y,order,ka=150):
    act=order[:ka]; XB,_=lbfgs_local(Y[act].copy(),Y[order[ka:]].copy(),15,3000,1e-6); Y[act]=XB
    return lbfgs(Y,False,20,100000,1e-8)
def stat(name,gen,N=120):
    d=[]
    for _ in range(N):
        Y,order=gen(); Z,e=relax2(Y,order); d.append(e-E)
    d=np.array(d); nn=np.abs(d)>1e-6
    print(f"{name:28s} nonnull={nn.mean():.2f} dE<0.03:{(nn&(d<0.03)).mean():.2f} dE<0.1:{(nn&(d<0.1)).mean():.2f} median_nonnull={np.median(d[nn]) if nn.any() else 0:.3f} min={d.min():.4f}",flush=True)
def cap(kr,ar,defc):
    def g():
        Y=X.copy(); c=Y[rng.choice(dfc)] if defc else Y[rng.integers(n)]; k=int(rng.integers(*kr)); order=np.argsort(-(Y@c)); idx=order[:k]
        Y[idx]+=rng.uniform(*ar)*a*rng.standard_normal((k,3)); normalize(Y); return Y,order
    return g
for kr in [(1,4),(4,10),(10,30)]:
    for ar in [(0.2,0.4),(0.4,0.7),(0.7,1.2)]:
        for defc in (0,1):
            stat(f"cap k{kr} a{ar} def{defc}",cap(kr,ar,defc))
def hop():
    Y=X.copy(); d7=np.where(deg>=7)[0]; d5=np.where(deg<=5)[0]
    src=rng.choice(d7); dd=Y[d5]@Y[src]; tgt=rng.choice(d5[np.argsort(-dd)[:4]])
    tri=np.where((S==tgt).any(axis=1))[0]; p=cen[rng.choice(tri)]
    c=Y[src]+p; c/=np.linalg.norm(c); Y[src]=p; normalize(Y); return Y,np.argsort(-(Y@c))
stat("hop7->5",hop)

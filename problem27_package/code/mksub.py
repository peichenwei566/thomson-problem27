import numpy as np, sys, os
# usage: mksub.py outdir N1=file1.npy ...
out=sys.argv[1]; os.makedirs(out,exist_ok=True); parts=[]
for a in sys.argv[2:]:
    n,f=a.split('='); X=np.load(f); X/=np.linalg.norm(X,axis=1)[:,None]
    assert X.shape==(int(n),3)
    pts=",".join("[%s]"%",".join("%.17e"%v for v in p) for p in X)
    parts.append('"%s":[%s]'%(n,pts))
open(os.path.join(out,'thomson.json'),'w').write("{"+",".join(parts)+"}")

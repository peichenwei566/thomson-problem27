import numpy as np, numba, sys, time, json
from scipy.optimize import minimize

@numba.njit(parallel=False, fastmath=False, cache=True)
def eg(x):
    n = x.shape[0]//3
    X = x.reshape(n,3)
    E = 0.0
    G = np.zeros((n,3))
    for i in range(n):
        for j in range(i+1,n):
            dx = X[i,0]-X[j,0]; dy = X[i,1]-X[j,1]; dz = X[i,2]-X[j,2]
            r2 = dx*dx+dy*dy+dz*dz
            ir = 1.0/np.sqrt(r2)
            E += ir
            c = ir*ir*ir
            G[i,0]-=c*dx; G[i,1]-=c*dy; G[i,2]-=c*dz
            G[j,0]+=c*dx; G[j,1]+=c*dy; G[j,2]+=c*dz
    return E, G

def f(y, n):
    X = y.reshape(n,3)
    nr = np.linalg.norm(X,axis=1)
    U = X/nr[:,None]
    E, G = eg(U.ravel())
    # chain rule through normalization
    Gt = G - (np.sum(G*U,axis=1))[:,None]*U
    return E, (Gt/nr[:,None]).ravel()

def relax(U, n, tol=1e-12):
    r = minimize(f, U.ravel(), args=(n,), jac=True, method='L-BFGS-B',
                 options={'maxiter':20000,'maxcor':30,'ftol':1e-16,'gtol':1e-9})
    X = r.x.reshape(n,3); X/=np.linalg.norm(X,axis=1)[:,None]
    return X, eg(X.ravel())[0]

def fib(n):
    i = np.arange(n)+0.5
    phi = np.arccos(1-2*i/n); th = np.pi*(1+5**0.5)*i
    return np.c_[np.cos(th)*np.sin(phi), np.sin(th)*np.sin(phi), np.cos(phi)]

if __name__ == "__main__":
    n = int(sys.argv[1]); seed = int(sys.argv[2]); secs = float(sys.argv[3]); out = sys.argv[4]
    rng = np.random.default_rng(seed)
    X = fib(n) + 0.05*rng.standard_normal((n,3)); X/=np.linalg.norm(X,axis=1)[:,None]
    X, E = relax(X, n)
    best = (E, X.copy()); cur = (E, X.copy()); T = 0.002
    t0 = time.time(); it = 0
    while time.time()-t0 < secs:
        it += 1
        Y = cur[1].copy()
        # local perturbation: pick a random centre, jiggle charges in a cap
        c = Y[rng.integers(n)]
        d = Y@c
        k = rng.integers(3, 25)
        idx = np.argsort(-d)[:k]
        Y[idx] += rng.uniform(0.2,0.8)*(np.pi/np.sqrt(n))*rng.standard_normal((k,3))
        Y /= np.linalg.norm(Y,axis=1)[:,None]
        Y, E = relax(Y, n)
        if E < cur[0] or rng.random() < np.exp(-(E-cur[0])/T):
            cur = (E, Y)
        if E < best[0] - 1e-9:
            best = (E, Y.copy())
            np.save(out, best[1])
            print(f"{time.time()-t0:8.0f}s it={it} best={best[0]:.8f}", flush=True)
        if it % 50 == 0:
            cur = (best[0], best[1].copy()) if rng.random()<0.5 else cur
    print("done", it, f"{best[0]:.8f}", flush=True)

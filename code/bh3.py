import numpy as np, numba, sys, time, os

@numba.njit(cache=True, fastmath=False)
def eg(X):
    n = X.shape[0]
    E = 0.0
    G = np.zeros((n, 3))
    for i in range(n):
        xi, yi, zi = X[i, 0], X[i, 1], X[i, 2]
        gx = 0.0; gy = 0.0; gz = 0.0
        for j in range(i + 1, n):
            dx = xi - X[j, 0]; dy = yi - X[j, 1]; dz = zi - X[j, 2]
            r2 = dx * dx + dy * dy + dz * dz
            ir = 1.0 / np.sqrt(r2)
            E += ir
            c = ir * ir * ir
            gx -= c * dx; gy -= c * dy; gz -= c * dz
            G[j, 0] += c * dx; G[j, 1] += c * dy; G[j, 2] += c * dz
        G[i, 0] += gx; G[i, 1] += gy; G[i, 2] += gz
    return E, G

@numba.njit(parallel=True, cache=True, fastmath=False)
def egp(X):
    n = X.shape[0]
    Es = np.zeros(n)
    G = np.zeros((n, 3))
    for i in numba.prange(n):
        xi, yi, zi = X[i, 0], X[i, 1], X[i, 2]
        e = 0.0; gx = 0.0; gy = 0.0; gz = 0.0
        for j in range(n):
            if j == i:
                continue
            dx = xi - X[j, 0]; dy = yi - X[j, 1]; dz = zi - X[j, 2]
            r2 = dx * dx + dy * dy + dz * dz
            ir = 1.0 / np.sqrt(r2)
            e += ir
            c = ir * ir * ir
            gx -= c * dx; gy -= c * dy; gz -= c * dz
        Es[i] = e
        G[i, 0] = gx; G[i, 1] = gy; G[i, 2] = gz
    return 0.5 * np.sum(Es), G

@numba.njit(cache=True)
def proj(X, G):
    n = X.shape[0]
    P = np.empty_like(G)
    for i in range(n):
        d = X[i, 0] * G[i, 0] + X[i, 1] * G[i, 1] + X[i, 2] * G[i, 2]
        for k in range(3):
            P[i, k] = G[i, k] - d * X[i, k]
    return P

@numba.njit(cache=True)
def normalize(X):
    for i in range(X.shape[0]):
        r = np.sqrt(X[i, 0] ** 2 + X[i, 1] ** 2 + X[i, 2] ** 2)
        for k in range(3):
            X[i, k] /= r

@numba.njit(cache=True)
def lbfgs(X0, par, m=20, maxit=100000, gtol=1e-11):
    # L-BFGS on the sphere (retraction = normalize, vector transport = projection)
    X = X0.copy(); normalize(X)
    n = X.shape[0]
    if par:
        E, G = egp(X)
    else:
        E, G = eg(X)
    g = proj(X, G).ravel()
    S = np.zeros((m, 3 * n)); Y = np.zeros((m, 3 * n)); rho = np.zeros(m)
    k = 0; alpha = np.zeros(m)
    for it in range(maxit):
        gn = np.sqrt(np.dot(g, g) / n)
        if gn < gtol:
            break
        q = g.copy()
        h = min(k, m)
        for ii in range(h):
            j = (k - 1 - ii) % m
            alpha[j] = rho[j] * np.dot(S[j], q)
            q -= alpha[j] * Y[j]
        if h > 0:
            j = (k - 1) % m
            q *= np.dot(S[j], Y[j]) / np.dot(Y[j], Y[j])
        else:
            q *= 1e-3 / max(np.sqrt(np.dot(g, g)), 1e-300)
        for ii in range(h):
            j = (k - h + ii) % m
            b = rho[j] * np.dot(Y[j], q)
            q += (alpha[j] - b) * S[j]
        d = -q
        if np.dot(d, g) >= 0:
            d = -g * 1e-3 / max(np.sqrt(np.dot(g, g)), 1e-300); k = 0
        # cap step
        dn = np.sqrt(np.max((d.reshape(n, 3) ** 2).sum(axis=1)))
        if dn > 0.05:
            d *= 0.05 / dn
        t = 1.0
        ok = False
        for ls in range(30):
            Xn = X + t * d.reshape(n, 3); normalize(Xn)
            if par:
                En, Gn = egp(Xn)
            else:
                En, Gn = eg(Xn)
            if En <= E + 1e-4 * t * np.dot(d, g) or (En - E) <= 1e-12 * abs(E):
                ok = True
                break
            t *= 0.5
        if not ok:
            break
        gnw = proj(Xn, Gn).ravel()
        s = (Xn - X).ravel(); y = gnw - proj(Xn, g.reshape(n, 3)).ravel()
        sy = np.dot(s, y)
        if sy > 1e-30:
            j = k % m
            S[j] = s; Y[j] = y; rho[j] = 1.0 / sy; k += 1
        X = Xn; E = En; G = Gn; g = gnw
    return X, E

def fib(n, rng=None):
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n); th = np.pi * (1 + 5 ** 0.5) * i
    return np.c_[np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)]

def randrot(rng):
    q = rng.standard_normal(4); q /= np.linalg.norm(q)
    a, b, c, d = q
    return np.array([[a*a+b*b-c*c-d*d, 2*(b*c-a*d), 2*(b*d+a*c)],
                     [2*(b*c+a*d), a*a-b*b+c*c-d*d, 2*(c*d-a*b)],
                     [2*(b*d-a*c), 2*(c*d+a*b), a*a-b*b-c*c+d*d]])


from scipy.spatial import ConvexHull

def topo(X):
    n = X.shape[0]
    h = ConvexHull(X)
    deg = np.zeros(n, dtype=np.int64)
    S = h.simplices
    for k in range(3):
        np.add.at(deg, S[:, k], 1)
    cen = X[S].sum(axis=1); cen /= np.linalg.norm(cen, axis=1)[:, None]
    return deg, S, cen

if __name__ == "__main__":
    n = int(sys.argv[1]); seed = int(sys.argv[2]); secs = float(sys.argv[3]); out = sys.argv[4]
    par = sys.argv[5] == "par"
    init = sys.argv[6] if len(sys.argv) > 6 else None
    rng = np.random.default_rng(seed)
    if init and os.path.exists(init):
        X = np.load(init)
    else:
        X = fib(n) + 0.03 * rng.standard_normal((n, 3))
    X, E = lbfgs(X, par)
    best = (E, X.copy()); cur = (E, X.copy())
    T = float(os.environ.get("BH_T", "0.02"))
    t0 = time.time(); it = 0; nacc = 0
    stats = {}
    print(f"start {E:.8f}", flush=True)
    a = np.pi / np.sqrt(n)
    while time.time() - t0 < secs:
        it += 1
        Y = cur[1].copy()
        deg, S, cen = topo(Y)
        dfc = np.where(deg != 6)[0]
        mv = rng.random()
        if mv < 0.30:
            name = "capdef"
            c = Y[rng.choice(dfc)]
            k = int(rng.integers(2, 25))
            idx = np.argsort(-(Y @ c))[:k]
            Y[idx] += rng.uniform(0.2, 0.9) * a * rng.standard_normal((k, 3))
        elif mv < 0.50:
            name = "cap"
            c = Y[rng.integers(n)]
            k = int(rng.integers(2, 30))
            idx = np.argsort(-(Y @ c))[:k]
            Y[idx] += rng.uniform(0.2, 0.9) * a * rng.standard_normal((k, 3))
        elif mv < 0.75:
            name = "hop"
            # move a particle from a crowded site (7-fold or neighbour of defect) to a hole near a 5-fold site
            d7 = np.where(deg >= 7)[0]; d5 = np.where(deg <= 5)[0]
            src = rng.choice(d7) if (len(d7) and rng.random() < 0.7) else rng.choice(dfc)
            if rng.random() < 0.5:
                # nearby hop: target a 5 within some distance if possible
                dd = Y[d5] @ Y[src]
                cand = d5[np.argsort(-dd)[:6]]
                tgt = rng.choice(cand)
            else:
                tgt = rng.choice(d5)
            # triangle centres adjacent to tgt
            tri = np.where((S == tgt).any(axis=1))[0]
            p = cen[rng.choice(tri)]
            Y[src] = p + 0.05 * a * rng.standard_normal(3)
        elif mv < 0.88:
            name = "rot"
            c = Y[rng.choice(dfc)] if rng.random() < 0.5 else Y[rng.integers(n)]
            k = int(rng.integers(5, max(6, n // 8)))
            idx = np.argsort(-(Y @ c))[:k]
            ang = rng.uniform(-0.5, 0.5)
            K = np.array([[0, -c[2], c[1]], [c[2], 0, -c[0]], [-c[1], c[0], 0]])
            R = np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * K @ K
            Y[idx] = Y[idx] @ R.T
        else:
            name = "noise"
            Y += rng.uniform(0.08, 0.2) * a * rng.standard_normal((n, 3))
        normalize(Y)
        Y, E = lbfgs(Y, par)
        st = stats.setdefault(name, [0, 0, 0]); st[0] += 1
        if E < cur[0] - 1e-7: st[1] += 1
        if E < cur[0] or rng.random() < np.exp(-(E - cur[0]) / T):
            cur = (E, Y); nacc += 1
        if E < best[0] - 1e-7:
            best = (E, Y.copy()); st[2] += 1
            np.save(out, best[1])
            print(f"{time.time()-t0:8.0f}s it={it} best={best[0]:.8f} {name} ndef={len(dfc)}", flush=True)
        if it % 200 == 0:
            print(f"{time.time()-t0:8.0f}s it={it} cur={cur[0]:.6f} best={best[0]:.8f} acc={nacc} {stats}", flush=True)
            if rng.random() < 0.25:
                cur = (best[0], best[1].copy())
    np.save(out, best[1])
    print("done", it, f"{best[0]:.8f}", flush=True)

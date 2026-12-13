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


@numba.njit(cache=True, fastmath=False)
def egl(XA, XF):
    k = XA.shape[0]; m = XF.shape[0]
    E = 0.0
    G = np.zeros((k, 3))
    for i in range(k):
        xi, yi, zi = XA[i, 0], XA[i, 1], XA[i, 2]
        gx = 0.0; gy = 0.0; gz = 0.0
        for j in range(m):
            dx = xi - XF[j, 0]; dy = yi - XF[j, 1]; dz = zi - XF[j, 2]
            ir = 1.0 / np.sqrt(dx * dx + dy * dy + dz * dz)
            E += ir
            c = ir * ir * ir
            gx -= c * dx; gy -= c * dy; gz -= c * dz
        for j in range(i + 1, k):
            dx = xi - XA[j, 0]; dy = yi - XA[j, 1]; dz = zi - XA[j, 2]
            ir = 1.0 / np.sqrt(dx * dx + dy * dy + dz * dz)
            E += ir
            c = ir * ir * ir
            gx -= c * dx; gy -= c * dy; gz -= c * dz
            G[j, 0] += c * dx; G[j, 1] += c * dy; G[j, 2] += c * dz
        G[i, 0] += gx; G[i, 1] += gy; G[i, 2] += gz
    return E, G

@numba.njit(cache=True)
def lbfgs_local(X0, XF, m=15, maxit=3000, gtol=1e-8):
    X = X0.copy(); normalize(X)
    n = X.shape[0]
    E, G = egl(X, XF)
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
        dn = np.sqrt(np.max((d.reshape(n, 3) ** 2).sum(axis=1)))
        if dn > 0.05:
            d *= 0.05 / dn
        t = 1.0
        ok = False
        for ls in range(30):
            Xn = X + t * d.reshape(n, 3); normalize(Xn)
            En, Gn = egl(Xn, XF)
            if En <= E + 1e-4 * t * np.dot(d, g) or (En - E) <= 1e-13 * abs(E):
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

if __name__ == "__main__":
    n = int(sys.argv[1]); seed = int(sys.argv[2]); secs = float(sys.argv[3]); out = sys.argv[4]
    init = sys.argv[5]
    rng = np.random.default_rng(seed)
    X = np.load(init)
    assert X.shape == (n, 3)
    X, E = lbfgs(X, False)
    best = (E, X.copy())
    T = float(os.environ.get("BH_T", "0.03"))
    KA = int(os.environ.get("BH_KA", "200"))
    FULL = int(os.environ.get("BH_FULL", "40"))
    t0 = time.time(); it = 0; nacc = 0; nimp = 0
    stats = {}
    print(f"start {E:.8f}", flush=True)
    a = np.pi / np.sqrt(n)
    deg, S, cen = topo(X)
    since = 0
    while time.time() - t0 < secs:
        it += 1
        dfc = np.where(deg != 6)[0]
        mv = rng.random()
        ka = int(rng.integers(KA // 2, KA * 3 // 2))
        Y = None
        if mv < 0.40:
            name = "capdef"
            ci = rng.choice(dfc); c = X[ci]
            k = int(rng.integers(2, 25))
            order = np.argsort(-(X @ c))
            act = order[:ka]
            XA = X[act].copy()
            XA[:k] += rng.uniform(0.2, 0.9) * a * rng.standard_normal((k, 3))
        elif mv < 0.55:
            name = "cap"
            c = X[rng.integers(n)]
            k = int(rng.integers(2, 25))
            order = np.argsort(-(X @ c))
            act = order[:ka]
            XA = X[act].copy()
            XA[:k] += rng.uniform(0.2, 0.9) * a * rng.standard_normal((k, 3))
        elif mv < 0.85:
            name = "hop"
            d7 = np.where(deg >= 7)[0]; d5 = np.where(deg <= 5)[0]
            src = rng.choice(d7) if (len(d7) and rng.random() < 0.7) else rng.choice(dfc)
            dd = X[d5] @ X[src]
            cand = d5[np.argsort(-dd)[:6]]
            tgt = rng.choice(cand)
            tri = np.where((S == tgt).any(axis=1))[0]
            p = cen[rng.choice(tri)]
            c = X[src] + p; c /= np.linalg.norm(c)
            order = np.argsort(-(X @ c))
            act = order[:ka]
            if src not in act[: ka // 2]:
                continue
            XA = X[act].copy()
            XA[np.where(act == src)[0][0]] = p + 0.05 * a * rng.standard_normal(3)
        else:
            name = "rot"
            c = X[rng.choice(dfc)]
            k = int(rng.integers(5, ka // 3))
            order = np.argsort(-(X @ c))
            act = order[:ka]
            XA = X[act].copy()
            ang = rng.uniform(-0.6, 0.6)
            K = np.array([[0, -c[2], c[1]], [c[2], 0, -c[0]], [-c[1], c[0], 0]])
            R = np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * K @ K
            XA[:k] = XA[:k] @ R.T
        normalize(XA)
        XF = X[order[ka:]]
        E0, _ = egl(X[act].copy(), XF)
        XB, E1 = lbfgs_local(XA, XF)
        dE = E1 - E0
        st = stats.setdefault(name, [0, 0, 0]); st[0] += 1
        if dE < -1e-7: st[1] += 1
        if abs(dE) > 1e-9 and (dE < 0 or rng.random() < np.exp(-dE / T)):
            X[act] = XB; E += dE; nacc += 1; since += 1
            deg, S, cen = topo(X)
            if E < best[0] - 1e-6 or since >= FULL:
                X, E = lbfgs(X, False); since = 0
                deg, S, cen = topo(X)
                if E < best[0] - 1e-7:
                    best = (E, X.copy()); st[2] += 1; nimp += 1
                    np.save(out, best[1])
                    if nimp % 10 == 1:
                        print(f"{time.time()-t0:8.0f}s it={it} best={best[0]:.8f} {name} ndef={len(dfc)}", flush=True)
        if it % 500 == 0:
            print(f"{time.time()-t0:8.0f}s it={it} cur={E:.6f} best={best[0]:.8f} acc={nacc} {stats}", flush=True)
            if E > best[0] + 20 * T:
                X = best[1].copy(); E = best[0]; deg, S, cen = topo(X); since = 0
    X, E = lbfgs(X, False)
    if E < best[0]: best = (E, X.copy())
    np.save(out, best[1])
    print("done", it, f"{best[0]:.8f}", flush=True)

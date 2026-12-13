"""Symmetry-restricted basin hopping for the Thomson problem.
Configuration = G-orbits of m representative points (general position) + optional fixed axis points.
usage: sym.py N GROUP seed secs out [init.npy]   (env: BH_T, SYM_FIX="c3a,c3b,c2" style handled by group setup)
"""
import numpy as np, numba, sys, time, os
from scipy.spatial import ConvexHull
from bh2 import normalize, proj, lbfgs

def rot(axis, ang):
    a = np.asarray(axis, float); a /= np.linalg.norm(a)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * K @ K

def closure(gens):
    G = [np.eye(3)]
    changed = True
    while changed:
        changed = False
        for a in list(G):
            for g in gens:
                c = a @ g
                if not any(np.allclose(c, x, atol=1e-9) for x in G):
                    G.append(c); changed = True
    return np.array(G)

PHI = (1 + 5 ** 0.5) / 2

def group(name):
    """returns (G matrices with identity first, dict of axis directions by order)"""
    x, y, z = np.eye(3)
    if name == "C1":
        gens = []
    elif name == "T":
        gens = [rot(z, np.pi), rot(x, np.pi), rot([1, 1, 1], 2 * np.pi / 3)]
    elif name == "O":
        gens = [rot(z, np.pi / 2), rot([1, 1, 1], 2 * np.pi / 3)]
    elif name == "I":
        gens = [rot(z, np.pi), rot([1, 1, 1], 2 * np.pi / 3), rot([0, 1, PHI], 2 * np.pi / 5)]
    elif name[0] == "C":
        gens = [rot(z, 2 * np.pi / int(name[1:]))]
    elif name[0] == "D":
        gens = [rot(z, 2 * np.pi / int(name[1:])), rot(x, np.pi)]
    else:
        raise ValueError(name)
    G = closure(gens) if gens else np.eye(3)[None]
    # rotation axes: eigenvector with eigenvalue 1 of each non-identity element
    axes = []
    for g in G[1:]:
        w, v = np.linalg.eig(g)
        a = np.real(v[:, np.argmin(abs(w - 1))]); a /= np.linalg.norm(a)
        for s in (1, -1):
            p = s * a
            if not any(np.allclose(p, q, atol=1e-7) for q in axes):
                axes.append(p)
    axes = np.array(axes) if axes else np.zeros((0, 3))
    # group axis points into orbits (poles)
    orbs = []
    used = np.zeros(len(axes), bool)
    for i in range(len(axes)):
        if used[i]: continue
        imgs = np.unique(np.round(G @ axes[i], 8), axis=0)
        for j in range(len(axes)):
            if any(np.allclose(axes[j], q, atol=1e-6) for q in imgs): used[j] = True
        orbs.append(imgs)
    return G, orbs

@numba.njit(cache=True, fastmath=False)
def build(R, G, FIX):
    m = R.shape[0]; ng = G.shape[0]; nf = FIX.shape[0]
    A = np.empty((m * ng + nf, 3))
    for i in range(m):
        for k in range(ng):
            for c in range(3):
                A[i * ng + k, c] = G[k, c, 0] * R[i, 0] + G[k, c, 1] * R[i, 1] + G[k, c, 2] * R[i, 2]
    for f in range(nf):
        A[m * ng + f] = FIX[f]
    return A

@numba.njit(cache=True, fastmath=False)
def egs(R, G, FIX):
    A = build(R, G, FIX)
    m = R.shape[0]; ng = G.shape[0]; nf = FIX.shape[0]; n = A.shape[0]
    Gr = np.zeros((m, 3))
    E = 0.0
    for i in range(m):
        xi, yi, zi = R[i, 0], R[i, 1], R[i, 2]
        e = 0.0; gx = 0.0; gy = 0.0; gz = 0.0
        self = i * ng
        for j in range(n):
            if j == self:
                continue
            dx = xi - A[j, 0]; dy = yi - A[j, 1]; dz = zi - A[j, 2]
            ir = 1.0 / np.sqrt(dx * dx + dy * dy + dz * dz)
            e += ir
            c = ir * ir * ir
            gx -= c * dx; gy -= c * dy; gz -= c * dz
        E += 0.5 * ng * e
        Gr[i, 0] = ng * gx; Gr[i, 1] = ng * gy; Gr[i, 2] = ng * gz
    for f in range(nf):
        j0 = m * ng + f
        e = 0.0
        for j in range(n):
            if j == j0:
                continue
            dx = A[j0, 0] - A[j, 0]; dy = A[j0, 1] - A[j, 1]; dz = A[j0, 2] - A[j, 2]
            e += 1.0 / np.sqrt(dx * dx + dy * dy + dz * dz)
        E += 0.5 * e
    return E, Gr

@numba.njit(cache=True)
def lbfgs_sym(X0, GM, FIX, m=20, maxit=20000, gtol=1e-10):
    X = X0.copy(); normalize(X)
    n = X.shape[0]
    E, G = egs(X, GM, FIX)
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
            En, Gn = egs(Xn, GM, FIX)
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

def setup(n, gname, fixsel=None):
    G, orbs = group(gname)
    ng = len(G)
    # choose which axis orbits to include so that (n - fixed) divisible by ng
    sizes = [len(o) for o in orbs]
    best = None
    import itertools
    for r in range(len(orbs) + 1):
        for comb in itertools.combinations(range(len(orbs)), r):
            s = sum(sizes[i] for i in comb)
            if (n - s) >= 0 and (n - s) % ng == 0:
                if fixsel is None or list(comb) == fixsel:
                    best = comb; break
        if best is not None: break
    if best is None:
        raise SystemExit(f"N={n} not compatible with {gname} orbits {sizes}")
    FIX = np.vstack([orbs[i] for i in best]) if best else np.zeros((0, 3))
    m = (n - len(FIX)) // ng
    return G, FIX, m, orbs, best

def reduce_to_reps(X, G, FIX, m):
    """Pick m representatives from a symmetric full config X (assumed G-invariant up to tolerance)."""
    from scipy.spatial import cKDTree
    tree = cKDTree(X)
    used = np.zeros(len(X), bool)
    if len(FIX):
        d, j = tree.query(FIX)
        assert d.max() < 1e-6, ("fixed points missing in seed", d.max())
        used[j] = True
    reps = []
    for i in range(len(X)):
        if used[i]: continue
        d, j = tree.query(G @ X[i])
        assert d.max() < 1e-6, ("seed not symmetric", d.max())
        assert len(set(j)) == len(G), "seed point on an axis"
        used[j] = True
        reps.append(X[i])
    R = np.array(reps)
    assert len(R) == m, (len(R), m)
    return R

if __name__ == "__main__":
    n = int(sys.argv[1]); gname = sys.argv[2]; seed = int(sys.argv[3]); secs = float(sys.argv[4]); out = sys.argv[5]
    init = sys.argv[6] if len(sys.argv) > 6 else None
    fixsel = os.environ.get("SYM_FIX")
    fixsel = [int(v) for v in fixsel.split(",") if v != ""] if fixsel is not None else None
    G, FIX, m, orbs, comb = setup(n, gname, fixsel)
    ng = len(G); nf = len(FIX)
    rng = np.random.default_rng(seed)
    print(f"N={n} group={gname} |G|={ng} reps={m} fixed={nf} axis-orbits={[len(o) for o in orbs]} used={comb}", flush=True)
    if init:
        R = np.load(init)
        if R.shape[0] == n:
            R = reduce_to_reps(R, G, FIX, m)
        assert R.shape == (m, 3)
    else:
        R = rng.standard_normal((m, 3)); normalize(R)
    R, E = lbfgs_sym(R, G, FIX)
    best = (E, R.copy())
    T = float(os.environ.get("BH_T", "0.05"))
    t0 = time.time(); it = 0; nacc = 0; nimp = 0
    stats = {}
    a = np.pi / np.sqrt(n)
    print(f"start {E:.8f}", flush=True)
    def topo(A):
        h = ConvexHull(A)
        deg = np.zeros(len(A), dtype=np.int64)
        S = h.simplices
        for k in range(3):
            np.add.at(deg, S[:, k], 1)
        cen = A[S].sum(axis=1); cen /= np.linalg.norm(cen, axis=1)[:, None]
        return deg, S, cen
    A = build(R, G, FIX); deg, S, cen = topo(A)
    cur = E
    nmov = m * ng
    while time.time() - t0 < secs:
        it += 1
        Rn = R.copy()
        dfc = np.where(deg[:nmov] != 6)[0]
        if len(dfc) == 0: dfc = np.arange(nmov)
        mv = rng.random()
        if mv < 0.45:
            name = "capdef" if mv < 0.3 else "cap"
            ci = rng.choice(dfc) if mv < 0.3 else rng.integers(nmov)
            k = int(rng.integers(1, 16))
            idx = np.argsort(-(A[:nmov] @ A[ci]))[:k]
            amp = rng.uniform(0.2, 0.9) * a
            seen = set()
            for j in idx:
                r = j // ng
                if r in seen: continue
                seen.add(r)
                Rn[r] = A[j] + amp * rng.standard_normal(3)
        elif mv < 0.85:
            name = "hop"
            d7 = dfc[deg[dfc] >= 7]; d5 = np.where(deg <= 5)[0]
            src = rng.choice(d7) if (len(d7) and rng.random() < 0.7) else rng.choice(dfc)
            if len(d5) == 0: continue
            dd = A[d5] @ A[src]
            cand = d5[np.argsort(-dd)[:6]]
            tgt = rng.choice(cand)
            tri = np.where((S == tgt).any(axis=1))[0]
            p = cen[rng.choice(tri)]
            Rn[src // ng] = p + 0.05 * a * rng.standard_normal(3)
        else:
            name = "rot"
            ci = rng.choice(dfc); c = A[ci]
            k = int(rng.integers(4, 40))
            idx = np.argsort(-(A[:nmov] @ c))[:k]
            Rm = rot(c, rng.uniform(-0.6, 0.6))
            seen = set()
            for j in idx:
                r = j // ng
                if r in seen: continue
                seen.add(r)
                Rn[r] = Rm @ A[j]
        normalize(Rn)
        Rn, En = lbfgs_sym(Rn, G, FIX)
        st = stats.setdefault(name, [0, 0, 0]); st[0] += 1
        dE = En - cur
        if dE < -1e-7: st[1] += 1
        if dE < 0 or rng.random() < np.exp(-dE / T):
            if abs(dE) > 1e-9: nacc += 1
            R = Rn; cur = En
            A = build(R, G, FIX); deg, S, cen = topo(A)
            if cur < best[0] - 1e-7:
                best = (cur, R.copy()); st[2] += 1; nimp += 1
                np.save(out, build(R, G, FIX))
                print(f"{time.time()-t0:8.0f}s it={it} best={best[0]:.8f} {name} ndef={len(dfc)}", flush=True)
        if it % 200 == 0:
            print(f"{time.time()-t0:8.0f}s it={it} cur={cur:.6f} best={best[0]:.8f} acc={nacc} {stats}", flush=True)
            if cur > best[0] + 3 * T and rng.random() < 0.5:
                R = best[1].copy(); cur = best[0]; A = build(R, G, FIX); deg, S, cen = topo(A)
    A = build(best[1], G, FIX)
    np.save(out, A)
    print("done", it, f"{best[0]:.8f}", flush=True)
    # stability check: unrestricted relaxation of slightly perturbed config
    Xp, Ep = lbfgs(A + 1e-4 * rng.standard_normal(A.shape), False)
    print(f"unrestricted relax after 1e-4 noise: {Ep:.8f} (delta {Ep-best[0]:+.3e})", flush=True)
    if Ep < best[0] - 1e-7:
        np.save(out.replace(".npy", "_free.npy"), Xp)

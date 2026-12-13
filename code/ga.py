"""Cut-and-splice genetic search on top of bh5 moves.
usage: ga.py N seed secs popdir     (env: GA_STEPS, BH_T, BH_TARGET)
Population = the lowest-energy distinct configurations (*.npy) in popdir; children are written back there."""
import numpy as np, sys, os, time, glob
from bh5 import lbfgs, lbfgs_local, normalize, topo, relax2, randrot

def load_pop(popdir, n, keep):
    items = []
    for f in glob.glob(os.path.join(popdir, "*.npy")):
        try:
            e = float(os.path.basename(f).split("_")[0])
            items.append((e, f))
        except ValueError:
            continue
    items.sort()
    out = []
    for e, f in items:
        if out and abs(e - out[-1][0]) < 2e-6:
            continue
        out.append((e, f))
        if len(out) >= keep: break
    return out

if __name__ == "__main__":
    n = int(sys.argv[1]); seed = int(sys.argv[2]); secs = float(sys.argv[3]); popdir = sys.argv[4]
    rng = np.random.default_rng(seed)
    STEPS = int(os.environ.get("GA_STEPS", "150")); T = float(os.environ.get("BH_T", "0.006"))
    KEEP = int(os.environ.get("GA_KEEP", "10")); TARGET = float(os.environ.get("BH_TARGET", "-1e99"))
    a = np.pi / np.sqrt(n); t0 = time.time(); nch = 0
    while time.time() - t0 < secs:
        pop = load_pop(popdir, n, KEEP)
        w = np.exp(-np.arange(len(pop)) / 3.0); w /= w.sum()
        ia = rng.choice(len(pop), p=w); ib = rng.choice(len(pop), p=w)
        A = np.load(pop[ia][1]); B = np.load(pop[ib][1]) @ randrot(rng).T
        if rng.random() < 0.5: B = B * np.array([1.0, 1.0, -1.0])  # mirror image has the same energy
        u = rng.standard_normal(3); u /= np.linalg.norm(u)
        off = rng.uniform(-0.5, 0.5)
        selA = A[A @ u > off]
        na = len(selA)
        if na < 20 or na > n - 20: continue
        ordB = np.argsort(B @ u)
        X = np.vstack([selA, B[ordB[: n - na]]])
        # remove near-coincident seam points by small noise, then relax
        X += 0.02 * a * rng.standard_normal(X.shape); normalize(X)
        X, E = lbfgs(X, False, 20, 100000, 1e-9)
        cur = (E, X); best = (E, X.copy()); E0 = E
        for it in range(STEPS):
            Y = cur[1].copy()
            seam = np.where(np.abs(Y @ u - off) < 0.25)[0]
            c = Y[rng.choice(seam)] if (len(seam) and rng.random() < 0.8) else Y[rng.integers(n)]
            k = int(rng.integers(6, 40))
            order = np.argsort(-(Y @ c))
            Y[order[:k]] += rng.uniform(0.6, 1.3) * a * rng.standard_normal((k, 3))
            normalize(Y)
            Y, E = relax2(Y, order, 150)
            dE = E - cur[0]
            if abs(dE) > 1e-7 and (dE < 0 or rng.random() < np.exp(-dE / T)):
                cur = (E, Y)
            if E < best[0] - 1e-7:
                best = (E, Y.copy())
        nch += 1
        E, X = best
        X, E = lbfgs(X, False)
        pop = load_pop(popdir, n, KEEP)
        worst = pop[-1][0] if len(pop) >= KEEP else 1e99
        new = all(abs(E - e) > 2e-6 for e, _ in pop)
        tag = ""
        if E < worst and new:
            np.save(os.path.join(popdir, f"{E:.8f}_ga{seed}_{nch}.npy"), X); tag = "ADDED"
        if E < pop[0][0] - 1e-6: tag += " NEWBEST"
        if E < TARGET: tag += " *** BELOW TARGET"
        print(f"{time.time()-t0:7.0f}s child {nch}: parents {pop[ia][0] if ia < len(pop) else 0:.4f},{pop[ib][0] if ib < len(pop) else 0:.4f} splice {E0:.4f} -> {E:.8f} {tag}", flush=True)

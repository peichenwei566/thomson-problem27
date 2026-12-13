import numpy as np
from scipy.spatial import ConvexHull, cKDTree

def icosa():
    p = (1 + 5 ** 0.5) / 2
    V = []
    for a in (-1, 1):
        for b in (-p, p):
            V += [(0, a, b), (a, b, 0), (b, 0, a)]
    V = np.array(V, float); V /= np.linalg.norm(V, axis=1)[:, None]
    F = ConvexHull(V).simplices.copy()
    for f in F:  # orient outward
        if np.dot(np.cross(V[f[1]] - V[f[0]], V[f[2]] - V[f[0]]), V[f].sum(0)) < 0:
            f[1], f[2] = f[2], f[1]
    return V, F

def lattice(h, k):
    """Caspar-Klug (h,k) icosadeltahedral lattice, N = 10(h^2+hk+k^2)+2 points on the unit sphere."""
    T = h * h + h * k + k * k
    V, F = icosa()
    pts = []
    # face corners in lattice coords: P0=(0,0), P1=(h,k), P2=(-k,h+k)
    for f in F:
        A, B, C = V[f]
        for i in range(-k, h + 1):
            for j in range(0, h + k + 1):
                # barycentric: (i,j) = b1*(h,k) + b2*(-k,h+k)
                b1 = i * (h + k) + j * k
                b2 = -i * k + j * h
                b0 = T - b1 - b2
                if b0 < 0 or b1 < 0 or b2 < 0:
                    continue
                pts.append((b0 * A + b1 * B + b2 * C) / T)
    P = np.array(pts); P /= np.linalg.norm(P, axis=1)[:, None]
    tree = cKDTree(P)
    keep = np.ones(len(P), bool)
    for a, b in tree.query_pairs(1e-7):
        keep[max(a, b)] = False
    P = P[keep]
    assert len(P) == 10 * T + 2, (len(P), 10 * T + 2)
    return P

if __name__ == "__main__":
    for hk in [(5, 5), (8, 1), (9, 0), (9, 1), (6, 5), (8, 3), (13, 6)]:
        print(hk, len(lattice(*hk)))

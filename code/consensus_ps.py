"""Consensus Photometric Stereo (Higo, Matsushita, Ikeuchi, CVPR 2010).

For every pixel we build three kinds of constraints from the ORDER of its
intensities under the different lights, turn them into an energy, and minimise
it with Levenberg-Marquardt:

  E(n) = l1*E1 (monotonicity) + l2*E2 (visibility) + l3*E3 (isotropy) + (1-|n|^2)^2

  E1 = 1/N1 sum_{(i,j): o_i > o_j} s(n.(l_i - l_j))     (eq. 10)
  E2 = 1/N2 sum_i                  s(n.l_i)             (eq. 11)
  E3 = 1/sum|S| sum_S sum_{j in S} (n.l_j - mean_S n.l)^2  (eq. 12)
  s(x) = (1 - k x) / (1 + exp(t x))                     (Fig. 5)

Specular lobes (Sec. 2.1): for surfaces with only specular reflection the
brightness grows with n.h, where h = (l + v)/|l + v| is the half vector between
the light l and the view direction v. Monotonicity and isotropy then use h in
place of l; visibility still uses n.l > 0. The paper changes only lam3 to 30.
Use params=SPECULAR_PARAMS for this variant.
"""
import multiprocessing as mp

import numpy as np
from scipy.optimize import least_squares
from scipy.special import expit

DEFAULT_PARAMS = dict(
    k=5.0, t=50.0, NM=8,                 # paper, Sec. 4
    lam1=8.0, lam2=1.0, lam3=300.0,      # paper, diffuse objects
    tau_sim=0.01,    # ours: |o_i-o_j| < tau_sim*max(o) counts as "similar" (not given in paper)
    iso_size=3,      # ours: size of each set of similar observations (paper: "more than two")
    specular=False,  # True: specular-lobe variant (Sec. 2.1), uses half vectors h
    view=(0.0, 0.0, 1.0),  # view direction v (orthographic camera looking along -z)
)

SPECULAR_PARAMS = dict(specular=True, lam3=30.0)   # paper, Sec. 4: lam3 = 30 for specular objects


def half_vectors(L, view=(0.0, 0.0, 1.0)):
    """h = (l + v) / |l + v| for every light direction l (rows of L)."""
    H = L + np.asarray(view, dtype=np.float64)[None]
    return H / np.linalg.norm(H, axis=1, keepdims=True).clip(1e-12)


def s_func(x, k, t):
    sig = expit(-t * x)                      # 1 / (1 + exp(t x)), numerically stable
    s = (1.0 - k * x) * sig
    ds = -k * sig + (1.0 - k * x) * (-t) * sig * (1.0 - sig)
    return s, ds


def build_constraints(o, L, p, H=None):
    """o: (m,) valid intensities of one pixel, L: (m,3) their lights.
    H: (m,3) vectors used by monotonicity and isotropy (half vectors for the
    specular variant); defaults to L (diffuse case).

    Returns D (monotonicity difference vectors), V (visibility lights) and
    C (isotropy rows h_j - mean_S h, one per member of each set)."""
    if H is None:
        H = L
    order = np.argsort(o)
    o_s, L_s, H_s = o[order], L[order], H[order]
    m = len(o_s)
    tau = p["tau_sim"] * o_s[-1]

    # Monotonicity: for each o_i take the NM closest darker observations that
    # are clearly darker (not "similar", those go to the isotropy term).
    D = []
    if p["lam1"] > 0:
        last = np.searchsorted(o_s, o_s - tau, side="left") - 1    # last index with o_j < o_i - tau
        for d in range(p["NM"]):
            j = last - d
            ok = j >= 0
            D.append(H_s[ok] - H_s[j[ok]])
        D = np.concatenate(D) if D else np.zeros((0, 3))
    else:
        D = np.zeros((0, 3))

    # Isotropy: windows of iso_size consecutive sorted values with small spread.
    C = []
    q = p["iso_size"]
    if p["lam3"] > 0 and m >= q:
        for a in range(m - q + 1):
            if o_s[a + q - 1] - o_s[a] < tau:
                Hs = H_s[a:a + q]
                C.append(Hs - Hs.mean(axis=0))
    C = np.concatenate(C) if C else np.zeros((0, 3))
    return D, L_s, C


def solve_pixel(o, L, n0, p, H=None):
    D, V, C = build_constraints(o, L, p, H)
    k, t = p["k"], p["t"]
    w1 = p["lam1"] / max(len(D), 1)
    w2 = p["lam2"] / max(len(V), 1)
    w3 = p["lam3"] / max(len(C), 1)
    eps = 1e-12

    def soft_rows(M, w, n):
        if w == 0 or len(M) == 0:
            return np.zeros(0), np.zeros((0, 3))
        s, ds = s_func(M @ n, k, t)
        s = np.maximum(s, 0.0)
        r = np.sqrt(w * s + eps)
        J = (w * ds / (2 * r))[:, None] * M
        J[s <= 0] = 0.0
        return r, J

    sw3 = np.sqrt(w3)

    def fun(n):
        r1, _ = soft_rows(D, w1, n)
        r2, _ = soft_rows(V, w2, n)
        r3 = sw3 * (C @ n) if len(C) and w3 > 0 else np.zeros(0)
        r4 = np.array([1.0 - n @ n])
        return np.concatenate([r1, r2, r3, r4])

    def jac(n):
        _, J1 = soft_rows(D, w1, n)
        _, J2 = soft_rows(V, w2, n)
        J3 = sw3 * C if len(C) and w3 > 0 else np.zeros((0, 3))
        J4 = (-2.0 * n)[None]
        return np.vstack([J1, J2, J3, J4])

    if len(fun(n0)) < 3:
        return n0
    res = least_squares(fun, n0, jac=jac, method="lm", max_nfev=200)
    n = res.x
    return n / max(np.linalg.norm(n), 1e-12)


def _worker(args):
    I, valid, init_idx, L, p = args
    # Diffuse: monotonicity/isotropy use l. Specular lobes: they use h (Sec. 2.1).
    H = half_vectors(L, p["view"]) if p["specular"] else L
    out = np.zeros((len(I), 3))
    for q in range(len(I)):
        v = valid[q]
        n0 = H[init_idx[q]].copy()   # brightest light (diffuse) or its half vector (specular)
        if v.sum() < 3:
            out[q] = n0
            continue
        out[q] = solve_pixel(I[q, v], L[v], n0, p, H[v])
    return out


def consensus_ps(I, L, valid, params=None, workers=None, chunk=500):
    """I: (P,F), L: (F,3), valid: (P,F) bool -> (P,3) unit normals."""
    p = dict(DEFAULT_PARAMS)
    if params:
        p.update(params)
    # Initial guess: light giving the brightest valid (unsaturated) value.
    init_idx = np.argmax(np.where(valid, I, -np.inf), axis=1)
    jobs = [(I[a:a + chunk], valid[a:a + chunk], init_idx[a:a + chunk], L, p)
            for a in range(0, len(I), chunk)]
    workers = workers or mp.cpu_count()
    if workers > 1 and len(jobs) > 1:
        with mp.get_context("spawn").Pool(workers) as pool:
            parts = pool.map(_worker, jobs)
    else:
        parts = [_worker(j) for j in jobs]
    return np.concatenate(parts) if parts else np.zeros((0, 3))


def valid_observations(I, sat=None, shadow_rel=0.02):
    """Drop shadowed observations (close to the pixel's darkest value) and saturated ones.

    Paper: "we exclude low intensity observations as shadow pixels". We use
    o > o_min + shadow_rel * (o_max - o_min), which also works with ambient light.
    """
    lo = I.min(axis=1, keepdims=True)
    hi = I.max(axis=1, keepdims=True)
    valid = I > lo + shadow_rel * (hi - lo)
    if sat is not None:
        valid &= ~sat
    return valid

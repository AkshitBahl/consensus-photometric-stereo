"""Standard (Lambertian) photometric stereo, Woodham 1980. Used as the baseline.

Model: o_i = rho * (n . l_i). For each pixel solve least squares over the
observations marked valid (shadowed/saturated ones excluded, same input as the
consensus method, as in the paper).
"""
import numpy as np


def standard_ps(I, L, valid):
    """I: (P,F) intensities, L: (F,3) lights, valid: (P,F) bool. Returns (P,3) unit normals."""
    W = valid.astype(np.float64)
    A = np.einsum("pf,fi,fj->pij", W, L, L)          # sum_f w l l^T
    b = np.einsum("pf,pf,fi->pi", W, I, L)           # sum_f w o l
    A += 1e-9 * np.eye(3)[None]
    g = np.linalg.solve(A, b[..., None])[..., 0]
    n = g / np.linalg.norm(g, axis=1, keepdims=True).clip(1e-12)
    return n

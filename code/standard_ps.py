"""Standard (Lambertian) photometric stereo, Woodham 1980. Used as the baseline.

Model: o_i = rho * (n . l_i). For each pixel solve least squares over the
observations marked valid (shadowed/saturated ones excluded, same input as the
consensus method, as in the paper).
"""
import numpy as np


def standard_ps(I, L, valid):
    """I: (P,F) intensities, L: (F,3) lights, valid: (P,F) bool. Returns (P,3) unit normals."""
    normals = np.zeros((len(I), 3))

    # one pixel at a time
    for p in range(len(I)):

        # keep only this pixel's usable photos (no shadows, no burnt-out values)
        v = valid[p]

        # least squares: find g with L[v] @ g as close as possible to the brightness values.
        # g = albedo * normal, so its direction is the normal and its length is the albedo.
        g = np.linalg.lstsq(L[v], I[p, v], rcond=None)[0]

        # rescale to length 1 to get the normal (max(...) avoids dividing by 0)
        normals[p] = g / max(np.linalg.norm(g), 1e-12)

    return normals

"""Synthetic sphere scenes for the simulation experiment (paper Sec. 4.1, Fig. 6).

Image model (paper eq. 1):  o_i = f( E * r(n . l_i) + a )
  linear response   : f(x) = x            non-linear : f(x) = x^(1/GAMMA)   (gamma curve)
  Lambertian        : r(c) = rho * c      non-Lambertian: r(c) = rho * (1 - exp(-K c)) / (1 - exp(-K))
  ambient           : a = 0               with ambient : a = AMBIENT
The paper does not publish its exact curves, so these are our choices
(monotonic, same shape as its Fig. 6 plots).

Specular-only spheres (paper Sec. 2.1 / Fig. 12) use a Cook-Torrance lobe
(Beckmann distribution D, Schlick Fresnel F, Torrance-Sparrow masking G) and
no diffuse part, like a metal:  r = D F G / (4 n.v)  for n.l > 0.
"""
import numpy as np

GAMMA = 1.3     # non-linear camera response
K_NL = 1.5      # non-Lambertian diffuse curve
AMBIENT = 0.1   # constant ambient term


def sphere_normals(size=128):
    ys, xs = np.mgrid[0:size, 0:size]
    x = (xs + 0.5) / size * 2 - 1
    y = 1 - (ys + 0.5) / size * 2
    r2 = x ** 2 + y ** 2
    mask = r2 < 0.98                     # skip the very rim
    z = np.sqrt(np.clip(1 - r2, 0, None))
    N = np.stack([x, y, z], axis=-1)[mask]
    return N, mask


def random_lights(n, rng, max_polar_deg=60.0):
    """Random directions on the camera-facing cap of the sphere."""
    cmin = np.cos(np.radians(max_polar_deg))
    z = rng.uniform(cmin, 1.0, n)
    phi = rng.uniform(0, 2 * np.pi, n)
    s = np.sqrt(1 - z ** 2)
    return np.stack([s * np.cos(phi), s * np.sin(phi), z], axis=1)


def render(N, L, linear=True, lambertian=True, ambient=False, rho=0.8, noise=0.0, rng=None):
    c = N @ L.T                                  # (P, F) cosines
    c = np.clip(c, 0, None)                      # attached shadow
    if lambertian:
        r = rho * c
    else:
        r = rho * (1 - np.exp(-K_NL * c)) / (1 - np.exp(-K_NL))
    x = r + (AMBIENT if ambient else 0.0)
    x = x / x.max()
    o = x if linear else x ** (1 / GAMMA)
    if noise > 0 and rng is not None:
        o = o + rng.normal(0, noise, o.shape)
    return o


M_SPEC = 0.3    # Beckmann roughness of the specular lobe
F0_SPEC = 0.9   # Fresnel reflectance at normal incidence (metal-like)
VIEW = np.array([0.0, 0.0, 1.0])


def render_specular(N, L, linear=True, ambient=False, m=M_SPEC, f0=F0_SPEC, view=VIEW):
    """Specular-only (metal-like) sphere: Cook-Torrance lobe, no diffuse reflection."""
    H = L + view[None]
    H = H / np.linalg.norm(H, axis=1, keepdims=True)
    nl = N @ L.T                                   # (P, F)
    nh = np.clip(N @ H.T, 1e-6, 1.0)
    nv = np.clip(N @ view, 1e-6, None)[:, None]
    vh = np.clip(H @ view, 1e-6, None)[None, :]
    lh = vh                                        # l.h = v.h for the half vector
    tan2 = (1 - nh ** 2) / nh ** 2
    D = np.exp(-tan2 / m ** 2) / (np.pi * m ** 2 * nh ** 4)
    F = f0 + (1 - f0) * (1 - lh) ** 5
    G = np.minimum(1.0, np.minimum(2 * nh * nv / vh, 2 * nh * np.clip(nl, 0, None) / vh))
    r = np.where(nl > 0, D * F * G / (4 * nv), 0.0)
    x = r / r.max() + (AMBIENT if ambient else 0.0)
    x = x / x.max()
    return x if linear else x ** (1 / GAMMA)


SPEC_SETTINGS = [("Y", "N"), ("N", "N"), ("Y", "Y"), ("N", "Y")]   # {linear response, ambient}


SETTINGS = [  # {linear response, Lambertian, ambient}, same order as the paper's table
    ("Y", "Y", "N"), ("Y", "N", "N"), ("N", "Y", "N"), ("N", "N", "N"),
    ("Y", "Y", "Y"), ("Y", "N", "Y"), ("N", "Y", "Y"), ("N", "N", "Y"),
]

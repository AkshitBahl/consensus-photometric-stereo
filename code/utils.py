"""Shared helpers: project paths, data loading, metrics and image saving.

All paths are relative to the project root, so the code runs from any folder.
"""
import os
import random

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_DIR = os.path.join(ROOT, "data")
RESULTS_DIR = os.path.join(ROOT, "results")       # results/metrics.csv + figures/ = submitted reference
FIG_DIR = os.path.join(RESULTS_DIR, "figures")    # changed by set_output_dir() for each run


def data_file(*parts):
    return os.path.join(DATA_DIR, *parts)


def set_output_dir(out_dir):
    """Send this run's figures to <out_dir>/figures (metrics.csv goes to <out_dir>)."""
    global FIG_DIR
    FIG_DIR = os.path.join(out_dir, "figures")
    os.makedirs(FIG_DIR, exist_ok=True)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)


# ----------------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------------
def angular_error_deg(n_est, n_gt):
    """Angle (degrees) between two sets of unit normals, shape (P, 3)."""
    n_est = n_est / np.linalg.norm(n_est, axis=1, keepdims=True).clip(1e-12)
    n_gt = n_gt / np.linalg.norm(n_gt, axis=1, keepdims=True).clip(1e-12)
    cos = np.clip(np.sum(n_est * n_gt, axis=1), -1.0, 1.0)
    return np.degrees(np.arccos(cos))


# ----------------------------------------------------------------------------
# Images
# ----------------------------------------------------------------------------
def normals_to_image(normals, mask):
    """Pack per-pixel normals (P,3) into an RGB image, the usual (n+1)/2 colouring."""
    h, w = mask.shape
    img = np.ones((h, w, 3))
    img[mask] = (normals + 1.0) / 2.0
    return np.clip(img, 0, 1)


def error_to_image(err, mask, vmax=30.0):
    h, w = mask.shape
    img = np.full((h, w), np.nan)
    img[mask] = err
    return img, vmax


# ----------------------------------------------------------------------------
# DiLiGenT loader
# ----------------------------------------------------------------------------
def load_diligent(obj_dir, downsample=1, light_ids=None):
    """Load one DiLiGenT object folder (e.g. data/DiLiGenT/pmsData/catPNG).

    Returns a dict with
        I      (P, F) grey intensities of masked pixels, divided by light intensity
        L      (F, 3) unit light directions
        N_gt   (P, 3) ground-truth normals
        mask   (H, W) boolean object mask
        sat    (P, F) True where the raw pixel is saturated
    """
    import cv2  # reads 16-bit RGB PNGs correctly (Pillow does not)
    import scipy.io as sio

    def imread(path):
        img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if img is None:
            raise FileNotFoundError(path)
        if img.ndim == 3:
            img = img[..., ::-1]  # BGR -> RGB
        return img

    names = [s.strip() for s in open(os.path.join(obj_dir, "filenames.txt")) if s.strip()]
    L = np.loadtxt(os.path.join(obj_dir, "light_directions.txt"))
    E = np.loadtxt(os.path.join(obj_dir, "light_intensities.txt"))
    if light_ids is not None:
        names = [names[i] for i in light_ids]
        L, E = L[light_ids], E[light_ids]

    mask = imread(os.path.join(obj_dir, "mask.png"))
    if mask.ndim == 3:
        mask = mask[..., 0]
    mask = mask[::downsample, ::downsample] > 0

    gt_path = os.path.join(obj_dir, "Normal_gt.mat")
    N_full = sio.loadmat(gt_path)["Normal_gt"].astype(np.float64)
    N_full = N_full[::downsample, ::downsample]
    N_gt = N_full[mask]

    I = np.zeros((mask.sum(), len(names)))
    sat = np.zeros_like(I, dtype=bool)
    for k, name in enumerate(names):
        img = imread(os.path.join(obj_dir, name)).astype(np.float64)
        img = img[::downsample, ::downsample]
        sat[:, k] = (img[mask] >= 65535 * 0.995).any(axis=1)
        img = img / E[k][None, None, :]          # undo per-light brightness
        I[:, k] = img[mask].mean(axis=1)          # RGB -> grey
    I /= I.max()
    L = L / np.linalg.norm(L, axis=1, keepdims=True)
    return dict(I=I, L=L, N_gt=N_gt, mask=mask, sat=sat)

#!/usr/bin/env python3
"""Aria undistorted-fisheye valid disk helpers."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

import os

MASK_CANDIDATES = (
    Path(os.environ.get("VALID_MASK_PATH", "")),
    Path(__file__).resolve().parents[1] / "assets" / "valid_mask.png",
    Path.home() / "valid_mask.png",
)

_CACHE: dict[tuple[int, int], np.ndarray] = {}


def fov_mask(h: int, w: int) -> np.ndarray:
    """True inside the undistorted fisheye valid disk."""
    key = (h, w)
    if key in _CACHE:
        return _CACHE[key]
    path = next((p for p in MASK_CANDIDATES if str(p) and p.is_file()), None)
    if path is None:
        raise FileNotFoundError(
            "valid_mask.png not found in " + ", ".join(map(str, MASK_CANDIDATES))
        )
    full = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if full is None:
        raise FileNotFoundError(path)
    if full.shape != (h, w):
        full = cv2.resize(full, (w, h), interpolation=cv2.INTER_NEAREST)
    _CACHE[key] = full > 127
    return _CACHE[key]


def erode_fov_mask(mask: np.ndarray, px: int = 24) -> np.ndarray:
    """Shrink the Aria valid disk to drop fisheye-edge floaters.

    ``px`` is the erosion radius in pixels at the mask's resolution
    (≈24 px on 1408≈1.7% of the short side; scale if you resize).
    """
    if px <= 0:
        return mask.astype(bool)
    k = 2 * int(px) + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    return cv2.erode(mask.astype(np.uint8), kernel, iterations=1) > 0


def fov_mask_eroded(h: int, w: int, px: int = 24) -> np.ndarray:
    """FOV disk eroded by ``px`` (scaled from a 1408 reference width)."""
    base = fov_mask(h, w)
    # Keep physical margin roughly constant across resolutions.
    scaled = max(1, int(round(px * min(h, w) / 1408.0))) if px > 0 else 0
    return erode_fov_mask(base, scaled)


def apply_fov_to_depth(depth: np.ndarray, erode_px: int = 0) -> np.ndarray:
    """Zero depth outside FOV (copy). Optional edge erosion in pixels @1408."""
    out = np.nan_to_num(depth, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    if out.ndim == 3 and out.shape[-1] == 1:
        out = out[..., 0]
    m = fov_mask_eroded(*out.shape[:2], px=erode_px) if erode_px else fov_mask(*out.shape[:2])
    out = out.copy()
    out[~m] = 0.0
    return out

#!/usr/bin/env python3
"""Multi-view consensus depth → Open3D VBG TSDF for every fps10_pow3r_conf clip.

Keeps a depth pixel only if ≥ MIN_AGREE neighbor views agree within abs/rel thr,
then fuses with stock VBG. Intended as the default wall-clean path; floor can be
patched later with floor-prompt / pcdfilt.

    conda activate pow3r
    python -u fuse_mv_consensus_all.py
    python -u fuse_mv_consensus_all.py --clips walk_00_to_01 walk_01_to_02
    python -u fuse_mv_consensus_all.py --force   # overwrite existing

Artifacts: ~/EVA/recon/fps10_pow3r_conf/tsdf_mv_consensus/<clip>/{best.ply,best.json}
           ~/EVA/recon/fps10_pow3r_conf/tsdf_mv_consensus/summary.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fuse_pow3r_tsdf import (  # noqa: E402
    DEPTH_MAX,
    DEPTH_MIN,
    frames_for_clip,
    integrate,
)

DEPTH_ROOT = Path.home() / "EVA/recon/fps10_pow3r_conf"
KEY_ROOT = Path.home() / "EVA/clip_recon/keyframes_fps10"
OUT_ROOT = DEPTH_ROOT / "tsdf_mv_consensus"

AGREE_ABS = 0.05  # 5 cm
AGREE_REL = 0.03
MIN_AGREE = 2
NEIGH = (-3, -2, -1, 1, 2, 3)
PIX_STEP = 2


def list_clips(depth_root: Path) -> list[str]:
    clips = sorted(
        p.name
        for p in depth_root.iterdir()
        if p.is_dir() and p.name.startswith("walk_") and any(p.glob("*_depth.npy"))
    )
    return clips


def apply_mv_consensus(frames: list[dict]) -> tuple[list[dict], dict]:
    n = len(frames)
    kept_fracs: list[float] = []
    new_frames: list[dict] = []
    t0 = time.time()
    for i, fr in enumerate(frames):
        d = fr["depth"].copy()
        h, w = d.shape
        valid = d >= DEPTH_MIN
        ys, xs = np.where(valid)
        if len(xs) == 0:
            new_frames.append(fr)
            kept_fracs.append(1.0)
            continue
        ys_s, xs_s = ys[::PIX_STEP], xs[::PIX_STEP]
        K = fr["K"]
        T = fr["T_wc"]
        z = d[ys_s, xs_s].astype(np.float64)
        x = (xs_s.astype(np.float64) - K[0, 2]) * z / K[0, 0]
        y = (ys_s.astype(np.float64) - K[1, 2]) * z / K[1, 1]
        Xw = np.stack([x, y, z], -1) @ T[:3, :3].T + T[:3, 3]
        votes = np.zeros(len(xs_s), dtype=np.int32)
        for off in NEIGH:
            j = i + off
            if j < 0 or j >= n:
                continue
            frb = frames[j]
            db = frb["depth"]
            Kb = frb["K"]
            Tb = frb["T_wc"]
            Xc = (Xw - Tb[:3, 3]) @ Tb[:3, :3]
            zb = Xc[:, 2]
            ub = (Kb[0, 0] * Xc[:, 0] / zb) + Kb[0, 2]
            vb = (Kb[1, 1] * Xc[:, 1] / zb) + Kb[1, 2]
            ui = np.rint(ub).astype(np.int32)
            vi = np.rint(vb).astype(np.int32)
            m = (
                (zb > DEPTH_MIN)
                & (zb < DEPTH_MAX)
                & (ui >= 0)
                & (ui < w)
                & (vi >= 0)
                & (vi < h)
            )
            if not m.any():
                continue
            d_obs = db[vi[m], ui[m]].astype(np.float64)
            ok = (d_obs >= DEPTH_MIN) & (d_obs <= DEPTH_MAX)
            pred = zb[m]
            diff = np.abs(d_obs - pred)
            ok &= (diff <= AGREE_ABS) | (diff <= AGREE_REL * np.maximum(pred, 1e-3))
            idx = np.where(m)[0]
            votes[idx[ok]] += 1
        agree = votes >= MIN_AGREE
        keep = np.zeros((h, w), dtype=bool)
        keep[ys_s[agree], xs_s[agree]] = True
        keep = cv2.dilate(keep.astype(np.uint8), np.ones((3, 3), np.uint8), 1).astype(
            bool
        )
        d2 = d.copy()
        d2[valid & ~keep] = 0.0
        kept_fracs.append(float((d2 >= DEPTH_MIN).sum() / max(int(valid.sum()), 1)))
        new_frames.append(
            {
                "name": fr["name"],
                "rgb": fr["rgb"],
                "depth": d2,
                "K": fr["K"],
                "T_wc": fr["T_wc"],
            }
        )
        if (i + 1) % 40 == 0 or (i + 1) == n:
            print(
                f"    consensus {i+1}/{n}  keep_med={np.median(kept_fracs):.3f}  "
                f"elapsed={time.time()-t0:.0f}s",
                flush=True,
            )
    stats = {
        "agree_abs_m": AGREE_ABS,
        "agree_rel": AGREE_REL,
        "min_agree": MIN_AGREE,
        "neighbors": list(NEIGH),
        "pix_step": PIX_STEP,
        "keep_frac_median": float(np.median(kept_fracs)) if kept_fracs else None,
        "keep_frac_mean": float(np.mean(kept_fracs)) if kept_fracs else None,
        "n_frames": n,
    }
    return new_frames, stats


def fuse_clip(
    clip: str,
    *,
    force: bool,
    depth_root: Path,
    key_root: Path,
    out_root: Path,
) -> dict:
    out_dir = out_root / clip
    ply = out_dir / "best.ply"
    meta_path = out_dir / "best.json"
    if ply.is_file() and meta_path.is_file() and not force:
        print(f"[skip] {clip} already has {ply}", flush=True)
        return json.loads(meta_path.read_text())

    depth_clip = depth_root / clip
    key_clip = key_root / clip
    if not depth_clip.is_dir():
        raise FileNotFoundError(depth_clip)
    if not key_clip.is_dir():
        raise FileNotFoundError(key_clip)

    print(f"\n======== {clip} ========", flush=True)
    t0 = time.time()
    frames = frames_for_clip(depth_clip, key_clip)
    print(f"  loaded {len(frames)} frames", flush=True)
    gated, cstats = apply_mv_consensus(frames)
    print("  integrating VBG…", flush=True)
    mesh = integrate(gated)
    out_dir.mkdir(parents=True, exist_ok=True)
    o3d.io.write_triangle_mesh(str(ply), mesh)

    try:
        from score_floor_coverage import floor_coverage  # noqa: E402
        from score_mesh_floor_plane import score_mesh  # noqa: E402
    except ModuleNotFoundError:
        cov = {"coverage": None, "note": "score_floor_coverage not installed"}
        sc = {
            "median_abs_dist_m": None,
            "p95_abs_dist_m": None,
            "tilt_deg": None,
            "valid": False,
        }
    else:
        cov = floor_coverage(ply, clip)
        sc = score_mesh(ply, clip)
    meta = {
        "method": "mv_consensus",
        "clip": clip,
        "ply": str(ply),
        "n_vertices": int(len(mesh.vertices)),
        "n_triangles": int(len(mesh.triangles)),
        "floor_coverage": cov.get("coverage"),
        "median_abs_dist_m": sc.get("median_abs_dist_m"),
        "p95_abs_dist_m": sc.get("p95_abs_dist_m"),
        "tilt_deg": sc.get("tilt_deg"),
        "score_valid": sc.get("valid"),
        "score": sc,
        "coverage_detail": cov,
        "elapsed_s": round(time.time() - t0, 1),
        **cstats,
    }
    meta_path.write_text(json.dumps(meta, indent=2))
    med = meta["median_abs_dist_m"]
    med_s = f"{100 * med:.2f}cm" if med is not None else "n/a"
    print(
        f"[{clip}] verts={meta['n_vertices']:,}  "
        f"cov={100 * (meta['floor_coverage'] or 0):.1f}%  med={med_s}  "
        f"keep_med={cstats['keep_frac_median']:.3f}  "
        f"t={meta['elapsed_s']:.0f}s",
        flush=True,
    )
    return meta


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--clips", nargs="*", default=None, help="Subset of clip ids")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--depth-root", type=Path, default=DEPTH_ROOT)
    ap.add_argument("--key-root", type=Path, default=KEY_ROOT)
    ap.add_argument("--out-root", type=Path, default=OUT_ROOT)
    args = ap.parse_args()

    depth_root = args.depth_root
    key_root = args.key_root
    out_root = args.out_root
    clips = args.clips or list_clips(depth_root)
    out_root.mkdir(parents=True, exist_ok=True)
    print(
        f"mv_consensus all-clips  n={len(clips)}  out={out_root}\n"
        f"  abs={AGREE_ABS} rel={AGREE_REL} min_agree={MIN_AGREE} neigh={list(NEIGH)}",
        flush=True,
    )

    results = []
    for clip in clips:
        try:
            results.append(
                fuse_clip(
                    clip,
                    force=args.force,
                    depth_root=depth_root,
                    key_root=key_root,
                    out_root=out_root,
                )
            )
        except Exception as e:
            print(f"[FAIL] {clip}: {e}", flush=True)
            traceback.print_exc()
            results.append({"clip": clip, "error": str(e), "method": "mv_consensus"})

    summary = {
        "method": "mv_consensus",
        "params": {
            "agree_abs_m": AGREE_ABS,
            "agree_rel": AGREE_REL,
            "min_agree": MIN_AGREE,
            "neighbors": list(NEIGH),
            "pix_step": PIX_STEP,
        },
        "n_ok": sum(1 for r in results if "error" not in r),
        "n_fail": sum(1 for r in results if "error" in r),
        "results": results,
    }
    (out_root / "summary.json").write_text(json.dumps(summary, indent=2))
    print("\n======== SUMMARY ========", flush=True)
    for r in results:
        if "error" in r:
            print(f"  {r['clip']:20s}  FAIL  {r['error']}", flush=True)
            continue
        med = r.get("median_abs_dist_m")
        med_s = f"{100 * med:6.2f}cm" if med is not None else "   n/a"
        print(
            f"  {r['clip']:20s}  cov={100*(r.get('floor_coverage') or 0):5.1f}%  "
            f"med={med_s}  verts={r.get('n_vertices', 0):,}",
            flush=True,
        )
    print(f"wrote {out_root / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()

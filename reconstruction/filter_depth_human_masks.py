#!/usr/bin/env python3
"""Zero-out depth (and conf) under SAM3 person masks before fusion / scoring.

For each keyframe with a person mask::

  depth_filtered = depth.copy(); depth_filtered[person] = 0
  conf_filtered  = conf.copy();  conf_filtered[person] = 0

Writes beside the depth file or under --out-root.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("depth_root", type=Path, help="…/fps10_pow3r_*/  or keyframe root")
    ap.add_argument("mask_root", type=Path, help="sam3 person masks root (clip/frame.npy)")
    ap.add_argument("--out-root", type=Path, required=True)
    ap.add_argument("--depth-name", type=str, default="depth.npy")
    ap.add_argument("--conf-name", type=str, default="conf.npy")
    ap.add_argument("--dilate", type=int, default=3, help="mask dilate iters (px)")
    ap.add_argument("--skip-existing", action="store_true")
    args = ap.parse_args()

    clips = sorted(p for p in args.mask_root.iterdir() if p.is_dir())
    n_ok = n_skip = n_miss = 0
    args.out_root.mkdir(parents=True, exist_ok=True)
    for clip_m in clips:
        clip_name = clip_m.name
        # depths may be depth_root/clip/frame/depth.npy OR depth_root/clip/frame_depth.npy
        for mask_p in sorted(clip_m.glob("*.npy")):
            stem = mask_p.stem
            candidates = [
                args.depth_root / clip_name / stem / args.depth_name,
                args.depth_root / clip_name / f"{stem}_{args.depth_name}",
                args.depth_root / clip_name / stem / "depth.npy",
            ]
            depth_p = next((p for p in candidates if p.is_file()), None)
            if depth_p is None:
                n_miss += 1
                continue
            # Flat Pow3R layout ({stem}_depth.npy) must stay flat — fuse_pow3r_tsdf
            # only globs *_depth.npy. Nested {stem}/depth.npy is for keyframe trees.
            flat_layout = depth_p.name == f"{stem}_{args.depth_name}" or depth_p.name.endswith(
                "_depth.npy"
            )
            if flat_layout:
                out_clip = args.out_root / clip_name
                out_clip.mkdir(parents=True, exist_ok=True)
                # Always {stem}_depth.npy so fuse_pow3r_tsdf.frames_for_clip finds them.
                out_d = out_clip / f"{stem}_depth.npy"
            else:
                out_clip = args.out_root / clip_name / stem
                out_clip.mkdir(parents=True, exist_ok=True)
                out_d = out_clip / args.depth_name
            if args.skip_existing and out_d.is_file():
                n_skip += 1
                continue
            depth = np.load(depth_p).astype(np.float32)
            if depth.ndim == 3:
                depth = depth[..., 0]
            mask = np.load(mask_p).astype(bool)
            if mask.shape != depth.shape:
                mask = (
                    cv2.resize(
                        mask.astype(np.uint8),
                        (depth.shape[1], depth.shape[0]),
                        interpolation=cv2.INTER_NEAREST,
                    )
                    > 0
                )
            if args.dilate > 0:
                mask = cv2.dilate(
                    mask.astype(np.uint8),
                    np.ones((3, 3), np.uint8),
                    iterations=args.dilate,
                ).astype(bool)
            filtered = depth.copy()
            filtered[mask] = 0.0
            np.save(out_d, filtered)
            # conf if present (subdir conf.npy or flat frame_conf.npy)
            conf_candidates = [
                depth_p.parent / args.conf_name,
                depth_p.parent / f"{stem}_{args.conf_name}",
                depth_p.with_name(depth_p.name.replace(f"_{args.depth_name}", f"_{args.conf_name}")),
                depth_p.with_name(depth_p.name.replace("_depth.npy", "_conf.npy")),
            ]
            conf_p = next((p for p in conf_candidates if p.is_file()), None)
            if conf_p is not None:
                conf = np.load(conf_p).astype(np.float32)
                if conf.ndim == 3:
                    conf = conf[..., 0]
                if conf.shape != filtered.shape:
                    conf = cv2.resize(
                        conf, (filtered.shape[1], filtered.shape[0]), interpolation=cv2.INTER_LINEAR
                    )
                conf = conf.copy()
                conf[mask] = 0.0
                if flat_layout:
                    np.save(out_clip / f"{stem}_conf.npy", conf)
                else:
                    np.save(out_clip / args.conf_name, conf)
            n_ok += 1
        print(f"  {clip_name}: running…", flush=True)

    meta = {
        "depth_root": str(args.depth_root),
        "mask_root": str(args.mask_root),
        "out_root": str(args.out_root),
        "dilate": args.dilate,
        "n_ok": n_ok,
        "n_skip": n_skip,
        "n_miss": n_miss,
    }
    (args.out_root / "meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2), flush=True)


if __name__ == "__main__":
    main()

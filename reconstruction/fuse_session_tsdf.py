#!/usr/bin/env python3
"""Fuse all per-clip metric depths into one session TSDF mesh.

Depths live under ``DEPTH_ROOT/{clip}/*_depth.npy`` (Pow3R or PPVD layout).
RGB / K / ``T_world_camera`` come from the matching keyframe folders. All clips
share Aria world coordinates, so one VoxelBlockGrid is enough.

    python fuse_session_tsdf.py DEPTH_ROOT KEYFRAME_ROOT OUT_PLY \
        [--clips-json BE_0_0/clips.json] [--voxel 0.04]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fov_mask import fov_mask  # noqa: E402
from fuse_pow3r_tsdf import depth_frame_sort_key  # noqa: E402

VOXEL = 0.04
SDF_TRUNC = 0.12
DEPTH_MIN = 0.15
DEPTH_MAX = 15.0
# ~80 KB/block (16^3 voxels × 5 float attrs). 200k ≈ 16 GB on an A10G.
BLOCK_COUNT = 200_000


def clip_order(depth_root: Path, clips_json: Path | None) -> list[str]:
    present = {p.name for p in depth_root.iterdir() if p.is_dir()}
    if clips_json is not None and clips_json.is_file():
        order = [c["clip_id"] for c in json.loads(clips_json.read_text())["clips"]]
        ordered = [c for c in order if c in present]
        extras = sorted(present - set(ordered))
        return ordered + extras
    return sorted(present)


def iter_frames(depth_root: Path, key_root: Path, clips: list[str]):
    for clip in clips:
        depth_clip = depth_root / clip
        key_clip = key_root / clip
        for depth_path in sorted(depth_clip.glob("*_depth.npy"), key=depth_frame_sort_key):
            name = depth_path.name[: -len("_depth.npy")]
            folder = key_clip / name
            if not (folder / "rgb.png").is_file():
                raise RuntimeError(f"missing keyframe for {depth_path}")
            depth = np.load(depth_path).astype(np.float32)
            if depth.ndim == 3:
                depth = depth[..., 0]
            depth = np.nan_to_num(depth, nan=0.0, posinf=0.0, neginf=0.0)
            h, w = depth.shape
            depth = depth.copy()
            depth[~fov_mask(h, w)] = 0.0
            depth[(depth < DEPTH_MIN) | (depth > DEPTH_MAX)] = 0.0
            bgr = cv2.imread(str(folder / "rgb.png"), cv2.IMREAD_COLOR)
            if bgr is None:
                raise RuntimeError(f"cannot read {folder / 'rgb.png'}")
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            if rgb.shape[:2] != (h, w):
                rgb = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA)
            h0, w0 = bgr.shape[:2]
            K = np.load(folder / "intrinsics_K.npy").astype(np.float64).copy()
            K[0, :] *= w / w0
            K[1, :] *= h / h0
            T_wc = np.load(folder / "T_world_camera.npy").astype(np.float64)
            yield {
                "clip": clip,
                "name": name,
                "rgb": rgb,
                "depth": depth,
                "K": K,
                "T_wc": T_wc,
            }


def integrate(frames_iter, n_hint: int = 0) -> o3d.geometry.TriangleMesh:
    device = o3d.core.Device("CUDA:0")
    vbg = o3d.t.geometry.VoxelBlockGrid(
        attr_names=("tsdf", "weight", "color"),
        attr_dtypes=(
            o3d.core.Dtype.Float32,
            o3d.core.Dtype.Float32,
            o3d.core.Dtype.Float32,
        ),
        attr_channels=((1), (1), (3)),
        voxel_size=VOXEL,
        block_resolution=16,
        block_count=BLOCK_COUNT,
        device=device,
    )
    trunc = SDF_TRUNC / VOXEL
    n = 0
    for fr in frames_iter:
        depth_t = o3d.t.geometry.Image(
            o3d.core.Tensor(np.ascontiguousarray(fr["depth"]), device=device)
        )
        color = np.ascontiguousarray(fr["rgb"].astype(np.float32) / 255.0)
        color_t = o3d.t.geometry.Image(o3d.core.Tensor(color, device=device))
        K = fr["K"]
        intrinsic = o3d.core.Tensor(
            [[K[0, 0], 0.0, K[0, 2]], [0.0, K[1, 1], K[1, 2]], [0.0, 0.0, 1.0]],
            dtype=o3d.core.Dtype.Float64,
            device=device,
        )
        extrinsic = o3d.core.Tensor(
            np.linalg.inv(fr["T_wc"]), dtype=o3d.core.Dtype.Float64, device=device
        )
        coords = vbg.compute_unique_block_coordinates(
            depth_t, intrinsic, extrinsic, 1.0, DEPTH_MAX
        )
        if int(coords.shape[0]) == 0:
            continue
        vbg.integrate(
            coords,
            depth_t,
            color_t,
            intrinsic,
            intrinsic,
            extrinsic,
            1.0,
            DEPTH_MAX,
            trunc,
        )
        n += 1
        if n == 1 or n % 100 == 0:
            hint = f"/{n_hint}" if n_hint else ""
            print(f"  integrated {n}{hint}  last={fr['clip']}/{fr['name']}", flush=True)
    print(f"  total integrated={n}", flush=True)
    mesh = vbg.extract_triangle_mesh(weight_threshold=0.5).to_legacy()
    mesh.compute_vertex_normals()
    return mesh


def main() -> None:
    global VOXEL, SDF_TRUNC
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("depth_root", type=Path)
    ap.add_argument("keyframe_root", type=Path)
    ap.add_argument("out_ply", type=Path)
    ap.add_argument("--clips-json", type=Path, default=None)
    ap.add_argument("--voxel", type=float, default=VOXEL)
    ap.add_argument("--sdf-trunc", type=float, default=SDF_TRUNC)
    ap.add_argument("--clips", nargs="*", default=None)
    args = ap.parse_args()
    VOXEL = args.voxel
    SDF_TRUNC = args.sdf_trunc

    clips = clip_order(args.depth_root, args.clips_json)
    if args.clips:
        want = set(args.clips)
        clips = [c for c in clips if c in want]
    if not clips:
        raise SystemExit(f"no clips under {args.depth_root}")

    n_hint = sum(
        len(list((args.depth_root / c).glob("*_depth.npy"))) for c in clips
    )
    print(
        f"session TSDF clips={len(clips)} frames≈{n_hint} "
        f"voxel={VOXEL} trunc={SDF_TRUNC}",
        flush=True,
    )
    # extrinsic sanity on first frame
    first = next(iter_frames(args.depth_root, args.keyframe_root, clips[:1]))
    T = first["T_wc"]
    p_w = T[:3, 3] + 2.0 * T[:3, 2]
    z_cam = (np.linalg.inv(T) @ np.array([*p_w, 1.0]))[2]
    if abs(float(z_cam) - 2.0) > 1e-4:
        raise SystemExit(f"extrinsic check failed, z={z_cam}")

    mesh = integrate(
        iter_frames(args.depth_root, args.keyframe_root, clips), n_hint=n_hint
    )
    args.out_ply.parent.mkdir(parents=True, exist_ok=True)
    o3d.io.write_triangle_mesh(str(args.out_ply), mesh)
    meta = {
        "clips": clips,
        "n_frames_hint": n_hint,
        "n_vertices": int(len(mesh.vertices)),
        "n_triangles": int(len(mesh.triangles)),
        "voxel_m": VOXEL,
        "sdf_trunc_m": SDF_TRUNC,
        "mesh": str(args.out_ply),
    }
    args.out_ply.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    print(
        f"wrote {args.out_ply} verts={meta['n_vertices']:,} "
        f"tris={meta['n_triangles']:,}",
        flush=True,
    )


if __name__ == "__main__":
    main()

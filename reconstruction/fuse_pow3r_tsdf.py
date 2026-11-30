#!/usr/bin/env python3
"""Fuse Pow3R per-frame metric depths with an Open3D TSDF.

Pow3R writes ``{clip}/{frame}_depth.npy`` at network resolution. RGB, K, and
``T_world_camera`` are read from the matching keyframe folder. Pixels outside
the Aria FOV disk are left empty. Open3D's integrate expects the extrinsic
that maps world to camera, so each frame uses ``inv(T_world_camera)``.

    python fuse_pow3r_tsdf.py DEPTH_ROOT KEYFRAME_ROOT OUT_ROOT
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fov_mask import fov_mask  # noqa: E402

VOXEL = 0.04
SDF_TRUNC = 0.12
DEPTH_MIN = 0.15
DEPTH_MAX = 15.0

_K_RE = re.compile(r"^k(\d+)_")


def depth_frame_sort_key(path: Path) -> tuple:
    """Sort by keyframe index k, not lexicographic folder/file name.

    ``k100_*`` must come after ``k99_*``; plain ``sorted()`` puts it after ``k10_``.
    """
    stem = path.name[: -len("_depth.npy")] if path.name.endswith("_depth.npy") else path.name
    m = _K_RE.match(stem)
    if m:
        return (0, int(m.group(1)), stem)
    return (1, stem)


def frames_for_clip(depth_clip: Path, key_clip: Path) -> list[dict]:
    frames = []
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
        K = np.load(folder / "intrinsics_K.npy").astype(np.float64).copy()
        h0, w0 = bgr.shape[:2]
        K[0, :] *= w / w0
        K[1, :] *= h / h0
        T_wc = np.load(folder / "T_world_camera.npy").astype(np.float64)
        frames.append({"name": name, "rgb": rgb, "depth": depth, "K": K, "T_wc": T_wc})
    if len(frames) < 2:
        raise RuntimeError(f"{depth_clip} has {len(frames)} depth maps")
    return frames


def integrate(frames: list[dict]) -> o3d.geometry.TriangleMesh:
    # Open3D 0.20's legacy ScalableTSDFVolume.extract_triangle_mesh returns an
    # empty mesh for these metric float depths. The tensor volume does fuse
    # them. A weight threshold of 1.0 drops every voxel, because one view
    # writes weight exactly 1 and the cutoff is strict.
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
        block_count=120000,
        device=device,
    )
    trunc = SDF_TRUNC / VOXEL
    for fr in frames:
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
        # High conf-gates can leave a frame with so few valid depths that
        # Open3D CUDA aborts ("No block is touched") instead of returning [].
        try:
            coords = vbg.compute_unique_block_coordinates(
                depth_t, intrinsic, extrinsic, 1.0, DEPTH_MAX
            )
        except RuntimeError as e:
            if "No block is touched" not in str(e):
                raise
            continue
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
    mesh = vbg.extract_triangle_mesh(weight_threshold=0.5).to_legacy()
    mesh.compute_vertex_normals()
    return mesh


def main() -> None:
    depth_root = Path(sys.argv[1])
    key_root = Path(sys.argv[2])
    out_root = Path(sys.argv[3])
    out_root.mkdir(parents=True, exist_ok=True)
    summary = []
    clips = sorted(
        p for p in depth_root.iterdir() if p.is_dir() and any(p.glob("*_depth.npy"))
    )
    if not clips:
        raise SystemExit(f"no Pow3R depths under {depth_root}")
    for depth_clip in clips:
        dest = out_root / f"{depth_clip.name}.ply"
        if dest.is_file():
            print(f"skip {depth_clip.name}", flush=True)
            continue
        frames = frames_for_clip(depth_clip, key_root / depth_clip.name)
        T = frames[0]["T_wc"]
        p_w = T[:3, 3] + 2.0 * T[:3, 2]
        z_cam = (np.linalg.inv(T) @ np.array([*p_w, 1.0]))[2]
        if abs(float(z_cam) - 2.0) > 1e-4:
            raise SystemExit(f"{depth_clip.name} extrinsic check failed, z={z_cam}")
        print(f"TSDF {depth_clip.name} n={len(frames)}", flush=True)
        mesh = integrate(frames)
        o3d.io.write_triangle_mesh(str(dest), mesh)
        row = {
            "clip": depth_clip.name,
            "n_frames": len(frames),
            "n_vertices": int(len(mesh.vertices)),
            "n_triangles": int(len(mesh.triangles)),
            "voxel_m": VOXEL,
            "sdf_trunc_m": SDF_TRUNC,
            "mesh": str(dest),
        }
        summary.append(row)
        print(
            f"  verts={row['n_vertices']:,} tris={row['n_triangles']:,}",
            flush=True,
        )
        del mesh
    (out_root / "summary.json").write_text(json.dumps(summary, indent=2))
    print("wrote", out_root / "summary.json")


if __name__ == "__main__":
    main()

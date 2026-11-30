#!/usr/bin/env python3
"""Session-wide mv_consensus → one VoxelBlockGrid TSDF + decimated view mesh.

Per clip: multi-view consensus gate (same params as fuse_mv_consensus_all.py).
Across clips: integrate into a single world VBG (Aria poses already aligned),
extract the full mesh, then quadric-decimate a lighter view copy.

    conda activate pow3r
    python -u fuse_session_mv_consensus.py
    python -u fuse_session_mv_consensus.py --clips walk_00_to_01 walk_01_to_02
    python -u fuse_session_mv_consensus.py --force
    # (default --depth-max 5 → OUT_DIR …/tsdf_mv_consensus_session_dmax5)

Default depth root: floor-prompt Pow3R depths.
Artifacts under OUT_DIR:
  session_full.ply / session_full.json
  session_view.ply / session_view.json   (decimated)
  summary.json

``--depth-max`` zeros depths beyond that range before VBG integrate (and passes
the same cap into Open3D), to reduce long-range free-space carving.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import open3d as o3d

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fuse_mv_consensus_all import (  # noqa: E402
    AGREE_ABS,
    AGREE_REL,
    MIN_AGREE,
    NEIGH,
    PIX_STEP,
    apply_mv_consensus,
)
from fuse_pow3r_tsdf import (  # noqa: E402
    DEPTH_MAX,
    DEPTH_MIN,
    frames_for_clip,
)
from fuse_session_tsdf import clip_order  # noqa: E402
SESSION_DEPTH_MAX = 5.0

VOXEL = 0.04
SDF_TRUNC = 0.12
WEIGHT_THR = 0.5
BLOCK_COUNT = 250_000
DEFAULT_VIEW_TRIS = 1_000_000


def clamp_depth(depth: np.ndarray, depth_max: float) -> np.ndarray:
    """Zero invalid / beyond-range depths (copy)."""
    d = np.asarray(depth, dtype=np.float32).copy()
    d[(d < DEPTH_MIN) | (d > depth_max)] = 0.0
    return d


def extract_mesh_oom_safe(
    vbg: o3d.t.geometry.VoxelBlockGrid,
    *,
    extract_device: str = "auto",
) -> tuple[o3d.geometry.TriangleMesh, str]:
    """Marching Cubes extract; on CUDA OOM fall back to ``vbg.cpu()``.

    Open3D may raise when active voxel blocks are huge (with-pano sessions).
    Prefer larger ``--voxel`` when quality allows; CPU extract is the safe path.
    """
    want = (extract_device or "auto").lower()
    if want not in ("auto", "cuda", "cpu"):
        raise ValueError(f"extract_device must be auto|cuda|cpu, got {extract_device!r}")

    def _cpu_extract() -> o3d.geometry.TriangleMesh:
        print("  mesh extract on CPU (vbg.cpu())…", flush=True)
        t0 = time.time()
        vbg_cpu = vbg.cpu()
        mesh = vbg_cpu.extract_triangle_mesh(weight_threshold=WEIGHT_THR).to_legacy()
        print(f"  CPU extract done in {time.time()-t0:.0f}s", flush=True)
        return mesh

    if want == "cpu":
        return _cpu_extract(), "cpu"

    try:
        print("  mesh extract on CUDA…", flush=True)
        t0 = time.time()
        mesh = vbg.extract_triangle_mesh(weight_threshold=WEIGHT_THR).to_legacy()
        print(f"  CUDA extract done in {time.time()-t0:.0f}s", flush=True)
        return mesh, "cuda"
    except RuntimeError as e:
        msg = str(e)
        oomish = (
            "Unable to allocate assistance mesh" in msg
            or "Marching Cubes" in msg
            or "out of memory" in msg.lower()
        )
        if want == "cuda" or not oomish:
            raise
        print(f"  CUDA extract failed ({msg.splitlines()[0][:200]}); retry CPU", flush=True)
        return _cpu_extract(), "cpu"


def integrate_session(
    frame_iter,
    *,
    voxel: float,
    trunc_m: float,
    block_count: int,
    depth_max: float,
    n_hint: int = 0,
    extract_device: str = "auto",
) -> tuple[o3d.geometry.TriangleMesh, dict]:
    device = o3d.core.Device("CUDA:0")
    vbg = o3d.t.geometry.VoxelBlockGrid(
        attr_names=("tsdf", "weight", "color"),
        attr_dtypes=(
            o3d.core.Dtype.Float32,
            o3d.core.Dtype.Float32,
            o3d.core.Dtype.Float32,
        ),
        attr_channels=((1), (1), (3)),
        voxel_size=voxel,
        block_resolution=16,
        block_count=block_count,
        device=device,
    )
    trunc = trunc_m / voxel
    n = 0
    n_skip = 0
    n_depth_px = 0
    last = ""
    t0 = time.time()
    for fr in frame_iter:
        depth = clamp_depth(fr["depth"], depth_max)
        n_valid = int((depth >= DEPTH_MIN).sum())
        if n_valid == 0:
            n_skip += 1
            continue
        n_depth_px += n_valid
        depth_t = o3d.t.geometry.Image(
            o3d.core.Tensor(np.ascontiguousarray(depth), device=device)
        )
        color = np.ascontiguousarray(fr["rgb"].astype(np.float32) / 255.0)
        color_t = o3d.t.geometry.Image(o3d.core.Tensor(color, device=device))
        K = fr["K"]
        intrinsic = o3d.core.Tensor(
            [
                [K[0, 0], 0.0, K[0, 2]],
                [0.0, K[1, 1], K[1, 2]],
                [0.0, 0.0, 1.0],
            ],
            dtype=o3d.core.Dtype.Float64,
            device=device,
        )
        extrinsic = o3d.core.Tensor(
            np.linalg.inv(fr["T_wc"]), dtype=o3d.core.Dtype.Float64, device=device
        )
        try:
            coords = vbg.compute_unique_block_coordinates(
                depth_t, intrinsic, extrinsic, 1.0, depth_max
            )
        except RuntimeError as e:
            if "No block is touched" not in str(e):
                raise
            n_skip += 1
            continue
        if int(coords.shape[0]) == 0:
            n_skip += 1
            continue
        vbg.integrate(
            coords,
            depth_t,
            color_t,
            intrinsic,
            intrinsic,
            extrinsic,
            1.0,
            depth_max,
            trunc,
        )
        n += 1
        last = f"{fr.get('clip', '?')}/{fr['name']}"
        if n == 1 or n % 100 == 0:
            hint = f"/{n_hint}" if n_hint else ""
            print(
                f"  integrated {n}{hint}  skip={n_skip}  last={last}  "
                f"elapsed={time.time()-t0:.0f}s",
                flush=True,
            )
    print(
        f"  total integrated={n}  skipped={n_skip}  last={last}  "
        f"elapsed={time.time()-t0:.0f}s",
        flush=True,
    )
    if n == 0:
        raise RuntimeError("no frames integrated into session VBG")
    mesh, used = extract_mesh_oom_safe(vbg, extract_device=extract_device)
    mesh.compute_vertex_normals()
    stats = {
        "n_integrated": n,
        "n_skipped": n_skip,
        "n_depth_pixels": n_depth_px,
        "depth_max_m": depth_max,
        "integrate_s": round(time.time() - t0, 1),
        "extract_device": used,
    }
    return mesh, stats


def decimate(mesh: o3d.geometry.TriangleMesh, target_tris: int) -> o3d.geometry.TriangleMesh:
    n = int(len(mesh.triangles))
    if n <= target_tris:
        out = o3d.geometry.TriangleMesh(mesh)
        out.compute_vertex_normals()
        return out
    print(f"  decimate {n:,} → {target_tris:,} tris…", flush=True)
    t0 = time.time()
    simple = mesh.simplify_quadric_decimation(target_number_of_triangles=target_tris)
    simple.remove_degenerate_triangles()
    simple.remove_duplicated_triangles()
    simple.remove_duplicated_vertices()
    simple.remove_non_manifold_edges()
    simple.compute_vertex_normals()
    print(
        f"  decimated verts={len(simple.vertices):,} tris={len(simple.triangles):,}  "
        f"t={time.time()-t0:.0f}s",
        flush=True,
    )
    return simple


def gated_frames_for_clip(
    clip: str, depth_root: Path, key_root: Path
) -> tuple[list[dict], dict]:
    frames = frames_for_clip(depth_root / clip, key_root / clip)
    gated, cstats = apply_mv_consensus(frames)
    for fr in gated:
        fr["clip"] = clip
    return gated, cstats


def write_mesh(path: Path, mesh: o3d.geometry.TriangleMesh, meta: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    o3d.io.write_triangle_mesh(str(path), mesh)
    meta = {
        **meta,
        "ply": str(path),
        "n_vertices": int(len(mesh.vertices)),
        "n_triangles": int(len(mesh.triangles)),
    }
    path.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    print(
        f"wrote {path}  verts={meta['n_vertices']:,}  tris={meta['n_triangles']:,}",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--depth-root", type=Path, required=True)
    ap.add_argument("--key-root", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--clips-json", type=Path, default=None)
    ap.add_argument("--clips", nargs="*", default=None)
    ap.add_argument("--voxel", type=float, default=VOXEL)
    ap.add_argument("--sdf-trunc", type=float, default=SDF_TRUNC)
    ap.add_argument("--block-count", type=int, default=BLOCK_COUNT)
    ap.add_argument("--view-tris", type=int, default=DEFAULT_VIEW_TRIS)
    ap.add_argument(
        "--depth-max",
        type=float,
        default=SESSION_DEPTH_MAX,
        help=(
            f"Only integrate depths in [{DEPTH_MIN}, depth_max] m "
            f"(default {SESSION_DEPTH_MAX}; was {DEPTH_MAX})"
        ),
    )
    ap.add_argument("--force", action="store_true")
    ap.add_argument(
        "--extract-device",
        choices=("auto", "cuda", "cpu"),
        default="auto",
        help="Marching Cubes device; auto = CUDA then CPU on OOM (with-pano safe)",
    )
    args = ap.parse_args()

    depth_root = args.depth_root
    key_root = args.key_root
    out_dir = args.out_dir
    depth_max = float(args.depth_max)
    if depth_max <= DEPTH_MIN:
        raise SystemExit(f"--depth-max must be > {DEPTH_MIN}")
    full_ply = out_dir / "session_full.ply"
    view_ply = out_dir / "session_view.ply"
    if full_ply.is_file() and view_ply.is_file() and not args.force:
        raise SystemExit(
            f"outputs exist (use --force):\n  {full_ply}\n  {view_ply}"
        )

    clips_json = args.clips_json

    clips = clip_order(depth_root, clips_json)
    clips = [c for c in clips if any((depth_root / c).glob("*_depth.npy"))]
    if args.clips:
        want = set(args.clips)
        clips = [c for c in clips if c in want]
    if not clips:
        raise SystemExit(f"no clips with depths under {depth_root}")

    n_hint = sum(len(list((depth_root / c).glob("*_depth.npy"))) for c in clips)
    print(
        f"session mv_consensus TSDF\n"
        f"  clips={len(clips)}  frames≈{n_hint}\n"
        f"  depth={depth_root}\n  keys={key_root}\n  out={out_dir}\n"
        f"  voxel={args.voxel} trunc={args.sdf_trunc} blocks={args.block_count}\n"
        f"  depth_max={depth_max} m (integrate only)\n"
        f"  consensus abs={AGREE_ABS} rel={AGREE_REL} min={MIN_AGREE} "
        f"neigh={list(NEIGH)} pix_step={PIX_STEP}\n"
        f"  view_tris={args.view_tris}\n"
        f"  extract_device={args.extract_device}",
        flush=True,
    )

    # Extrinsic sanity on first available frame.
    first_frames = frames_for_clip(depth_root / clips[0], key_root / clips[0])
    T = first_frames[0]["T_wc"]
    p_w = T[:3, 3] + 2.0 * T[:3, 2]
    z_cam = (np.linalg.inv(T) @ np.array([*p_w, 1.0]))[2]
    if abs(float(z_cam) - 2.0) > 1e-4:
        raise SystemExit(f"extrinsic check failed, z={z_cam}")

    t_all = time.time()
    per_clip_stats: list[dict] = []
    cstats_by_clip: dict[str, dict] = {}

    def frame_iter():
        for clip in clips:
            print(f"\n======== consensus {clip} ========", flush=True)
            try:
                gated, cstats = gated_frames_for_clip(clip, depth_root, key_root)
            except Exception as e:
                print(f"[FAIL] consensus {clip}: {e}", flush=True)
                traceback.print_exc()
                per_clip_stats.append({"clip": clip, "error": str(e)})
                continue
            cstats_by_clip[clip] = cstats
            per_clip_stats.append({"clip": clip, **cstats})
            print(
                f"  {clip}: n={cstats['n_frames']}  "
                f"keep_med={cstats['keep_frac_median']:.3f}",
                flush=True,
            )
            for fr in gated:
                yield fr

    mesh, integ = integrate_session(
        frame_iter(),
        voxel=args.voxel,
        trunc_m=args.sdf_trunc,
        block_count=args.block_count,
        depth_max=depth_max,
        n_hint=n_hint,
        extract_device=args.extract_device,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    full_meta = {
        "method": "session_mv_consensus",
        "clips": clips,
        "n_clips": len(clips),
        "n_frames_hint": n_hint,
        "voxel_m": args.voxel,
        "sdf_trunc_m": args.sdf_trunc,
        "depth_max_m": depth_max,
        "weight_threshold": WEIGHT_THR,
        "block_count": args.block_count,
        "extract_device": integ.get("extract_device"),
        "consensus": {
            "agree_abs_m": AGREE_ABS,
            "agree_rel": AGREE_REL,
            "min_agree": MIN_AGREE,
            "neighbors": list(NEIGH),
            "pix_step": PIX_STEP,
        },
        **integ,
    }
    write_mesh(full_ply, mesh, full_meta)

    view = decimate(mesh, args.view_tris)
    view_meta = {
        "method": "session_mv_consensus_view",
        "source": str(full_ply),
        "target_tris": args.view_tris,
        "clips": clips,
        "voxel_m": args.voxel,
        "sdf_trunc_m": args.sdf_trunc,
        "depth_max_m": depth_max,
    }
    write_mesh(view_ply, view, view_meta)

    summary = {
        "method": "session_mv_consensus",
        "clips": clips,
        "per_clip": per_clip_stats,
        "full": json.loads(full_ply.with_suffix(".json").read_text()),
        "view": json.loads(view_ply.with_suffix(".json").read_text()),
        "elapsed_s": round(time.time() - t_all, 1),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(
        f"\nDONE elapsed={summary['elapsed_s']:.0f}s  "
        f"full_tris={summary['full']['n_triangles']:,}  "
        f"view_tris={summary['view']['n_triangles']:,}\n"
        f"summary {out_dir / 'summary.json'}",
        flush=True,
    )


if __name__ == "__main__":
    main()

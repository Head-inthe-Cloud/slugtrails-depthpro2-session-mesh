#!/usr/bin/env python3
"""Threshold sweep: small connected triangle components (airborne debris).

Uses Open3D ``cluster_connected_triangles`` (edge-adjacent faces).
BEV diagnostics rasterize **triangle faces** for debris (not vertex dots).
Main CC is shown as a face-silhouette (edges + filled samples) for context.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import open3d as o3d

HERE = Path(__file__).resolve().parent
DEFAULT_MESH: Path | None = None


def aria_zup_to_yup(P: np.ndarray) -> np.ndarray:
    P = np.asarray(P, dtype=np.float64)
    out = np.empty_like(P)
    out[:, 0] = P[:, 0]
    out[:, 1] = P[:, 2]
    out[:, 2] = -P[:, 1]
    return out


def rasterize_tri_faces(
    V_yup: np.ndarray,
    F: np.ndarray,
    tri_idx: np.ndarray,
    origin_xz: tuple[float, float],
    H: int,
    W: int,
    res: float,
    *,
    fill: bool = True,
) -> np.ndarray:
    """Rasterize selected triangles into a binary BEV (faces, not verts)."""
    img = np.zeros((H, W), dtype=np.uint8)
    if tri_idx.size == 0:
        return img
    x0, z0 = origin_xz
    z_max = z0 + H * res
    # Batch convert all vertices once
    for k, ti in enumerate(tri_idx):
        i0, i1, i2 = F[ti]
        pts = V_yup[[i0, i1, i2]]
        us = ((pts[:, 0] - x0) / res)
        vs = ((z_max - pts[:, 2]) / res)
        poly = np.round(np.stack([us, vs], axis=1)).astype(np.int32)
        cross = (poly[1, 0] - poly[0, 0]) * (poly[2, 1] - poly[0, 1]) - (
            poly[1, 1] - poly[0, 1]
        ) * (poly[2, 0] - poly[0, 0])
        if abs(int(cross)) < 1:
            cv2.line(img, tuple(poly[0]), tuple(poly[1]), 1, 1)
            cv2.line(img, tuple(poly[1]), tuple(poly[2]), 1, 1)
            cv2.line(img, tuple(poly[2]), tuple(poly[0]), 1, 1)
        elif fill:
            cv2.fillConvexPoly(img, poly, 1)
        else:
            cv2.polylines(img, [poly], True, 1, 1)
        if (k + 1) % 200_000 == 0:
            print(f"    rasterized {k+1}/{len(tri_idx)}", flush=True)
    return img


def silhouette_from_verts(
    V_yup: np.ndarray,
    vert_mask: np.ndarray,
    origin_xz: tuple[float, float],
    H: int,
    W: int,
    res: float,
) -> np.ndarray:
    """Cheap main-CC context: splat vertices (+ slight dilate)."""
    img = np.zeros((H, W), dtype=np.uint8)
    x0, z0 = origin_xz
    z_max = z0 + H * res
    P = V_yup[vert_mask]
    if len(P) == 0:
        return img
    u = np.clip(((P[:, 0] - x0) / res).astype(np.int32), 0, W - 1)
    v = np.clip(((z_max - P[:, 2]) / res).astype(np.int32), 0, H - 1)
    img[v, u] = 1
    img = cv2.dilate(img, np.ones((3, 3), np.uint8), iterations=1)
    return img


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mesh", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument(
        "--thresholds",
        type=int,
        nargs="+",
        default=[5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000],
    )
    ap.add_argument("--bev-res", type=float, default=0.05)
    ap.add_argument(
        "--export-clean",
        type=int,
        default=None,
        metavar="THR",
        help="Also write a cleaned mesh keeping main CC + CCs with >THR triangles",
    )
    ap.add_argument(
        "--clean-out",
        type=Path,
        default=None,
        help="Output PLY for --export-clean (default: <mesh>_clean_cc{THR}.ply)",
    )
    args = ap.parse_args()
    out: Path = args.out_dir
    out.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    print(f"loading {args.mesh}", flush=True)
    mesh = o3d.io.read_triangle_mesh(str(args.mesh))
    if mesh.is_empty():
        raise FileNotFoundError(args.mesh)
    V = np.asarray(mesh.vertices, dtype=np.float64)
    F = np.asarray(mesh.triangles, dtype=np.int32)
    print(f"verts={len(V)} tris={len(F)}  clustering…", flush=True)
    labels_t, counts_t, area_t = mesh.cluster_connected_triangles()
    labels = np.asarray(labels_t, dtype=np.int32)
    counts = np.asarray(counts_t, dtype=np.int64)
    areas = np.asarray(area_t, dtype=np.float64)
    n_cc = len(counts)
    main_id = int(np.argmax(counts))
    print(
        f"n_cc={n_cc}  main_cc={main_id} tris={int(counts[main_id])}  "
        f"non_main_tris={int(counts.sum()-counts[main_id])}  "
        f"cluster_s={time.time()-t0:.1f}s",
        flush=True,
    )

    V_yup = aria_zup_to_yup(V)
    # Vertex → CC (from any incident triangle; last write is fine for height stats)
    vert_cc = np.full(len(V), -1, dtype=np.int32)
    vert_cc[F[:, 0]] = labels
    vert_cc[F[:, 1]] = labels
    vert_cc[F[:, 2]] = labels

    z = V[:, 2]
    floor_z = float(np.percentile(z, 5))
    mask_v = vert_cc >= 0
    cc_z_sum = np.bincount(vert_cc[mask_v], weights=z[mask_v], minlength=n_cc).astype(
        np.float64
    )
    cc_z_n = np.bincount(vert_cc[mask_v], minlength=n_cc).astype(np.float64)
    cc_z_mean = np.full(n_cc, np.nan, dtype=np.float64)
    np.divide(cc_z_sum, cc_z_n, out=cc_z_mean, where=cc_z_n > 0)

    print("largest non-main CCs:", flush=True)
    order = np.argsort(-counts)
    shown = 0
    for cid in order:
        if cid == main_id:
            continue
        print(
            f"  cc{cid}: tris={counts[cid]} area={areas[cid]:.3f}m² "
            f"z_mean={cc_z_mean[cid]:.3f} above_floor={cc_z_mean[cid]-floor_z:.3f}",
            flush=True,
        )
        shown += 1
        if shown >= 10:
            break

    # BEV grid
    pad = 1.0
    x0 = float(V_yup[:, 0].min()) - pad
    z0 = float(V_yup[:, 2].min()) - pad
    x1 = float(V_yup[:, 0].max()) + pad
    z1 = float(V_yup[:, 2].max()) + pad
    res = float(args.bev_res)
    W = int(np.ceil((x1 - x0) / res))
    H = int(np.ceil((z1 - z0) / res))
    origin = (x0, z0)
    print(f"BEV {H}x{W} @ {res}m", flush=True)

    print("main silhouette (verts)…", flush=True)
    bev_main = silhouette_from_verts(V_yup, vert_cc == main_id, origin, H, W, res)

    # Secondary large CCs (for yellow layer): top few non-main above max thr
    max_thr = max(args.thresholds)

    rows = []
    for thr in args.thresholds:
        small = (np.arange(n_cc) != main_id) & (counts <= int(thr))
        med = (np.arange(n_cc) != main_id) & (counts > int(thr))
        debris_idx = np.flatnonzero(small[labels])
        med_idx = np.flatnonzero(med[labels])
        n_debris_cc = int(small.sum())
        n_debris_tris = int(debris_idx.size)
        n_med_cc = int(med.sum())
        n_med_tris = int(med_idx.size)

        if n_debris_cc:
            zm = cc_z_mean[small]
            above = zm - floor_z
            z_stats = {
                "debris_z_mean_p50": float(np.nanmedian(zm)),
                "debris_above_floor_p50": float(np.nanmedian(above)),
                "debris_above_floor_p90": float(np.nanpercentile(above, 90)),
                "frac_debris_cc_above_0.5m": float(np.mean(above > 0.5)),
                "frac_debris_cc_above_1.0m": float(np.mean(above > 1.0)),
                "frac_debris_cc_above_1.5m": float(np.mean(above > 1.5)),
            }
        else:
            z_stats = {}

        row = {
            "threshold_max_tris": int(thr),
            "n_debris_cc": n_debris_cc,
            "n_debris_tris": n_debris_tris,
            "n_kept_secondary_cc": n_med_cc,
            "n_kept_secondary_tris": n_med_tris,
            "n_keep_tris": int(len(F) - n_debris_tris),
            "frac_tris_removed": float(n_debris_tris / max(1, len(F))),
            "n_cc_total": n_cc,
            "main_cc_tris": int(counts[main_id]),
            **z_stats,
        }
        rows.append(row)
        print(json.dumps(row), flush=True)

        print(f"raster debris faces thr≤{thr} (n_tris={n_debris_tris})…", flush=True)
        t1 = time.time()
        bev_deb = rasterize_tri_faces(
            V_yup, F, debris_idx, origin, H, W, res, fill=True
        )
        bev_med = (
            rasterize_tri_faces(V_yup, F, med_idx, origin, H, W, res, fill=True)
            if n_med_tris and n_med_tris < 200_000
            else silhouette_from_verts(
                V_yup,
                np.isin(vert_cc, np.flatnonzero(med)) if n_med_cc else np.zeros(len(V), dtype=bool),
                origin,
                H,
                W,
                res,
            )
        )
        print(f"  raster {time.time()-t1:.1f}s", flush=True)

        rgb = np.zeros((H, W, 3), dtype=np.float32)
        rgb[bev_main > 0] = (0.22, 0.50, 0.28)
        rgb[bev_med > 0] = (0.95, 0.75, 0.15)
        rgb[bev_deb > 0] = (0.95, 0.12, 0.10)

        rgb2 = np.zeros((H, W, 3), dtype=np.float32)
        rgb2[bev_main > 0] = (0.18, 0.18, 0.20)
        rgb2[bev_deb > 0] = (1.0, 0.18, 0.12)

        extent_plot = [x0, x0 + W * res, z0, z0 + H * res]
        fig, axes = plt.subplots(1, 2, figsize=(14, 10))
        axes[0].imshow(rgb, origin="lower", extent=extent_plot, interpolation="nearest")
        axes[0].set_aspect("equal")
        axes[0].set_title(
            f"BEV  remove CCs with ≤{thr} triangles\n"
            f"debris: {n_debris_cc} CCs / {n_debris_tris} tris "
            f"({100*n_debris_tris/len(F):.2f}% of mesh)"
        )
        axes[0].legend(
            handles=[
                mpatches.Patch(color=(0.22, 0.50, 0.28), label="main CC"),
                mpatches.Patch(
                    color=(0.95, 0.75, 0.15),
                    label=f"secondary CCs >{thr} tris (kept)",
                ),
                mpatches.Patch(
                    color=(0.95, 0.12, 0.10),
                    label=f"debris ≤{thr} tris (face raster)",
                ),
            ],
            loc="lower left",
            fontsize=8,
        )
        axes[0].set_xlabel("X (m)")
        axes[0].set_ylabel("Z_yup (m)")

        axes[1].imshow(rgb2, origin="lower", extent=extent_plot, interpolation="nearest")
        axes[1].set_aspect("equal")
        axes[1].set_title(
            "debris faces only (red) on main silhouette\n"
            f"above_floor p50={z_stats.get('debris_above_floor_p50', float('nan')):.2f}m  "
            f"frac_cc>1m={z_stats.get('frac_debris_cc_above_1.0m', float('nan')):.2f}"
        )
        axes[1].set_xlabel("X (m)")
        axes[1].set_ylabel("Z_yup (m)")
        fig.suptitle(
            f"mesh CC debris sweep — {args.mesh.name}  "
            f"floor_z≈{floor_z:.2f}  n_cc={n_cc}  bev@{res*100:.0f}cm",
            fontsize=11,
        )
        fig.tight_layout()
        png = out / f"diag_mesh_cc_debris_le{thr}.png"
        fig.savefig(png, dpi=140)
        plt.close(fig)
        print(f"wrote {png}", flush=True)

    # Histogram
    other = counts[np.arange(n_cc) != main_id]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    bins = np.array(
        [1, 2, 3, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 30000, 100000]
    )
    ax.hist(other, bins=bins, color="crimson", alpha=0.85, edgecolor="k", linewidth=0.3)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("#triangles per connected component")
    ax.set_ylabel("#components")
    ax.set_title(
        f"Non-main CC sizes (n={len(other)}; main CC={counts[main_id]} tris)"
    )
    for thr in [10, 50, 100, 500, 1000]:
        ax.axvline(thr, color="gray", ls="--", lw=0.8, alpha=0.7)
        ax.text(thr, ax.get_ylim()[1] * 0.6, f"≤{thr}", rotation=90, fontsize=7, va="top")
    fig.tight_layout()
    hist_png = out / "diag_mesh_cc_size_hist.png"
    fig.savefig(hist_png, dpi=140)
    plt.close(fig)

    # Summary bar chart: tris removed vs thr
    fig, ax = plt.subplots(figsize=(8, 4))
    thrs = [r["threshold_max_tris"] for r in rows]
    fracs = [100 * r["frac_tris_removed"] for r in rows]
    ax.plot(thrs, fracs, "o-", color="crimson")
    ax.set_xscale("log")
    ax.set_xlabel("threshold (max tris in removed CC)")
    ax.set_ylabel("% of mesh triangles removed")
    ax.set_title("Debris removal vs CC-size threshold")
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "diag_mesh_cc_removal_curve.png", dpi=140)
    plt.close(fig)

    clean_meta = None
    if args.export_clean is not None:
        thr = int(args.export_clean)
        keep_cc = (np.arange(n_cc) == main_id) | (counts > thr)
        keep_tri = keep_cc[labels]
        clean = o3d.geometry.TriangleMesh(mesh)
        clean.remove_triangles_by_mask(~keep_tri)
        clean.remove_unreferenced_vertices()
        clean.compute_vertex_normals()
        clean_path = args.clean_out
        if clean_path is None:
            clean_path = args.mesh.with_name(f"{args.mesh.stem}_clean_cc{thr}.ply")
        clean_path.parent.mkdir(parents=True, exist_ok=True)
        o3d.io.write_triangle_mesh(
            str(clean_path), clean, write_vertex_colors=clean.has_vertex_colors()
        )
        clean_meta = {
            "threshold_max_tris_removed": thr,
            "n_tris_before": int(len(F)),
            "n_tris_after": int(np.asarray(clean.triangles).shape[0]),
            "n_verts_after": int(np.asarray(clean.vertices).shape[0]),
            "n_cc_removed": int((~keep_cc).sum()),
            "path": str(clean_path),
        }
        print(f"wrote cleaned mesh {clean_meta}", flush=True)

    summary = {
        "mesh": str(args.mesh),
        "n_verts": int(len(V)),
        "n_tris": int(len(F)),
        "n_cc": int(n_cc),
        "main_cc_id": main_id,
        "main_cc_tris": int(counts[main_id]),
        "non_main_tris": int(counts.sum() - counts[main_id]),
        "floor_z_p5": floor_z,
        "bev_res_m": res,
        "connectivity": "Open3D cluster_connected_triangles (edge-adjacent faces)",
        "thresholds": rows,
        "adopted_clean": clean_meta,
        "elapsed_s": time.time() - t0,
    }
    (out / "decision_mesh_cc_sweep.json").write_text(json.dumps(summary, indent=2))
    print(f"wrote {out / 'decision_mesh_cc_sweep.json'}  total {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

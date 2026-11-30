#!/usr/bin/env python3
"""Export keyframes for walking clips.

Default: co-visibility (UID overlap <= thresh). Also supports fixed-FPS
sampling. Pose is T_world_camera (Z-up world, OpenCV camera). Sparse depth
is zeroed outside the Aria FOV disk. See PROTOCOL.md §7.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

PREP = Path(__file__).resolve().parent
sys.path.insert(0, str(PREP))
from browse_frames import (  # noqa: E402
    load_semidense_points,
    project_sparse_depth,
    visible_points_for_timestamp,
)
from fov_mask import apply_fov_to_depth  # noqa: E402

import os

_REPO = Path(__file__).resolve().parents[1]
REC_DEFAULT = Path(
    os.environ.get(
        "SLUGTRAILS_RECORDING",
        os.environ.get("SLUGTRAILS_DATA_ROOT", "") + "/recordings/BE_0_0",
    )
)
T_DC_DEFAULT = Path(
    os.environ.get(
        "T_DEVICE_CAMERA_PATH",
        str(_REPO / "assets" / "aria_rgb_T_device_camera.npy"),
    )
)
OBS_NPZ_DEFAULT = Path(
    os.environ.get("OBS_NPZ_PATH", _REPO / "workspace" / "mps_visible_uids.npz")
)
CLIPS_JSON_DEFAULT = Path(
    os.environ.get("CLIPS_JSON_PATH", _REPO / "workspace" / "clips.json")
)

DELTA_T_S = 0.1
MIN_GAP_S = 0.3
MAX_GAP_S = 3.0
MIN_UIDS = 200
OBS_MATCH_MAX_US = 100_000
MAX_ABS_PITCH_DEG = 25.0
MAX_ABS_ROLL_DEG = 25.0

POLICIES = {
    "covis50": {"kind": "covis", "overlap": 0.50},
    "covis30": {"kind": "covis", "overlap": 0.30},
    "covis15": {"kind": "covis", "overlap": 0.15},
    "fps0.5": {"kind": "fps", "fps": 0.5},
    "fps1": {"kind": "fps", "fps": 1.0},
    "fps2": {"kind": "fps", "fps": 2.0},
    "fps10": {"kind": "fps", "fps": 10.0},
}


def uids_at(obs_ts, offsets, uids_all, t_ns: int) -> np.ndarray:
    t_us = int(round(t_ns / 1000.0))
    j = int(np.searchsorted(obs_ts, t_us))
    cands = [i for i in (j - 1, j) if 0 <= i < obs_ts.size]
    if not cands:
        return np.array([], dtype=np.int64)
    best = min(cands, key=lambda i: abs(int(obs_ts[i]) - t_us))
    if abs(int(obs_ts[best]) - t_us) > OBS_MATCH_MAX_US:
        return np.array([], dtype=np.int64)
    a = int(offsets[best])
    b = int(offsets[best + 1]) if best + 1 < len(offsets) else len(uids_all)
    return np.unique(uids_all[a:b])


def frame_index_for_t_s(frame_ts: np.ndarray, t_s: float) -> int:
    return int(np.abs(frame_ts / 1e9 - t_s).argmin())


def pitch_roll_deg(R: np.ndarray) -> tuple[float, float]:
    pitch = np.degrees(np.arcsin(np.clip(R[2, 2], -1.0, 1.0)))
    roll = np.degrees(np.arcsin(np.clip(R[2, 0], -1.0, 1.0)))
    return float(pitch), float(roll)


def sample_keyframes_covis(frame_ts, obs_ts, offsets, uids_all, t0: float, t1: float, overlap_thresh: float):
    t = t0
    U_prev = None
    key_ts = []
    while t <= t1 + 1e-9:
        fi = frame_index_for_t_s(frame_ts, t)
        U = uids_at(obs_ts, offsets, uids_all, int(frame_ts[fi]))
        if U.size >= MIN_UIDS:
            key_ts.append(float(frame_ts[fi] / 1e9))
            U_prev = set(U.tolist())
            break
        t += DELTA_T_S
    if U_prev is None:
        raise RuntimeError(f"no keyframe with >= {MIN_UIDS} UIDs in [{t0}, {t1}]")

    overlaps = [1.0]
    t = key_ts[0] + DELTA_T_S
    last = key_ts[0]
    while t <= t1 + 1e-9:
        fi = frame_index_for_t_s(frame_ts, t)
        U = uids_at(obs_ts, offsets, uids_all, int(frame_ts[fi]))
        gap = t - last
        if U.size < MIN_UIDS // 2:
            t += DELTA_T_S
            continue
        overlap = len(U_prev.intersection(U.tolist())) / max(len(U_prev), 1)
        take = (gap >= MIN_GAP_S and overlap <= overlap_thresh) or (
            gap >= MAX_GAP_S and U.size >= MIN_UIDS
        )
        if take:
            key_ts.append(float(frame_ts[fi] / 1e9))
            overlaps.append(float(overlap))
            U_prev = set(U.tolist())
            last = key_ts[-1]
            t = last + DELTA_T_S
            continue
        t += DELTA_T_S
    if key_ts[-1] < t1 - MIN_GAP_S:
        fi = frame_index_for_t_s(frame_ts, t1)
        U = uids_at(obs_ts, offsets, uids_all, int(frame_ts[fi]))
        if U.size >= MIN_UIDS // 2:
            overlaps.append(len(U_prev.intersection(U.tolist())) / max(len(U_prev), 1))
            key_ts.append(float(frame_ts[fi] / 1e9))
    return key_ts, overlaps


def sample_keyframes_fps(frame_ts, obs_ts, offsets, uids_all, t0: float, t1: float, fps: float):
    step = 1.0 / fps
    key_ts: list[float] = []
    overlaps: list[float] = []
    U_prev = None
    t = t0
    while t <= t1 + 1e-9:
        fi = frame_index_for_t_s(frame_ts, t)
        U = uids_at(obs_ts, offsets, uids_all, int(frame_ts[fi]))
        if U.size >= MIN_UIDS // 2:
            ov = 1.0 if U_prev is None else len(U_prev.intersection(U.tolist())) / max(len(U_prev), 1)
            key_ts.append(float(frame_ts[fi] / 1e9))
            overlaps.append(float(ov))
            U_prev = set(U.tolist())
        t += step
    if not key_ts:
        raise RuntimeError(f"no FPS keyframes in [{t0}, {t1}]")
    if key_ts[-1] < t1 - MIN_GAP_S:
        fi = frame_index_for_t_s(frame_ts, t1)
        U = uids_at(obs_ts, offsets, uids_all, int(frame_ts[fi]))
        if U.size >= MIN_UIDS // 2:
            ov = 1.0 if U_prev is None else len(U_prev.intersection(U.tolist())) / max(len(U_prev), 1)
            # dedupe same frame
            if abs(key_ts[-1] - frame_ts[fi] / 1e9) > 1e-3:
                key_ts.append(float(frame_ts[fi] / 1e9))
                overlaps.append(float(ov))
    # unique by frame index
    seen: set[int] = set()
    uniq_ts, uniq_ov = [], []
    for ts, ov in zip(key_ts, overlaps):
        fi = frame_index_for_t_s(frame_ts, ts)
        if fi in seen:
            continue
        seen.add(fi)
        uniq_ts.append(ts)
        uniq_ov.append(ov)
    return uniq_ts, uniq_ov


def export_one(
    clip, frame_ts, traj_ts, traj_T, T_dc, obs_ts, offsets, uids_all, point_uids, xyz,
    K, fx, fy, cx, cy, width, height, cap, out_root: Path, policy_name: str, policy: dict,
):
    clip_id = clip["clip_id"]
    t0, t1 = float(clip["start_s"]), float(clip["end_s"])
    manifest_path = out_root / clip_id / "manifest.json"
    if manifest_path.is_file():
        prev = json.loads(manifest_path.read_text())
        print(f"skip {clip_id} ({prev['n_keyframes']} keyframes already exported)")
        return

    if policy["kind"] == "covis":
        key_ts, overlaps = sample_keyframes_covis(
            frame_ts, obs_ts, offsets, uids_all, t0, t1, policy["overlap"]
        )
    else:
        key_ts, overlaps = sample_keyframes_fps(
            frame_ts, obs_ts, offsets, uids_all, t0, t1, policy["fps"]
        )
    print(f"{clip_id} [{t0:.2f},{t1:.2f}] policy={policy_name} -> {len(key_ts)} keyframes")

    out = out_root / clip_id
    out.mkdir(parents=True, exist_ok=True)

    manifest = []
    for k, (ts, ov) in enumerate(zip(key_ts, overlaps)):
        fi = frame_index_for_t_s(frame_ts, ts)
        t_ns = int(frame_ts[fi])
        j = int(np.abs(traj_ts - t_ns).argmin())
        dt_ms = abs(int(traj_ts[j]) - t_ns) / 1e6
        if dt_ms > 100:
            raise RuntimeError(f"pose match {dt_ms:.1f} ms at frame {fi}")
        T_wc = traj_T[j] @ T_dc
        pitch, roll = pitch_roll_deg(T_wc[:3, :3])
        if abs(pitch) > MAX_ABS_PITCH_DEG or abs(roll) > MAX_ABS_ROLL_DEG:
            print(f"  skip frame {fi}: pitch={pitch:.1f} roll={roll:.1f}")
            continue
        pts, obs_us, obs_dt, n_obs = visible_points_for_timestamp(
            t_ns, point_uids, xyz, obs_ts, offsets, uids_all
        )
        depth, _uv, _z = project_sparse_depth(pts, T_wc, fx, fy, cx, cy, width, height)
        depth = apply_fov_to_depth(depth)
        n_pix = int(np.count_nonzero(depth > 0))
        if n_pix < 500:
            print(f"  skip frame {fi}: only {n_pix} sparse pixels")
            continue
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, bgr = cap.read()
        if not ok:
            print(f"  skip frame {fi}: read failed")
            continue
        # renumber kept frames sequentially in folder names
        k_keep = len(manifest)
        folder = out / f"k{k_keep:02d}_idx{fi:06d}"
        folder.mkdir(exist_ok=True)
        cv2.imwrite(str(folder / "rgb.png"), bgr)
        np.save(folder / "depth_sparse.npy", depth.astype(np.float32))
        np.save(folder / "intrinsics_K.npy", K)
        np.save(folder / "T_world_camera.npy", T_wc.astype(np.float64))
        meta = {
            "clip_id": clip_id,
            "k": k_keep,
            "frame_index": int(fi),
            "t_s": float(frame_ts[fi] / 1e9),
            "overlap_with_prev": float(ov),
            "n_observed_uids": int(n_obs),
            "n_sparse_pixels": n_pix,
            "sparse_fov_filtered": True,
            "pitch_deg": pitch,
            "roll_deg": roll,
            "pose_dt_ms": float(dt_ms),
            "obs_dt_ms": float(obs_dt),
            "pose_convention": "aria_zup_opencv",
            "T_world_camera": "T_world_device @ T_device_camera",
        }
        (folder / "meta.json").write_text(json.dumps(meta, indent=2))
        manifest.append(meta)
        print(
            f"  k={k_keep:02d} t={meta['t_s']:.2f} idx={fi} "
            f"pix={n_pix} pitch={pitch:.1f} roll={roll:.1f} ov={ov:.2f}"
        )
    (out / "manifest.json").write_text(json.dumps({
        "clip_id": clip_id,
        "start_s": t0,
        "end_s": t1,
        "policy": policy_name,
        "policy_params": policy,
        "sparse_fov_filtered": True,
        "n_keyframes": len(manifest),
        "frames": manifest,
    }, indent=2))
    print("wrote", out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--policy",
        default="covis30",
        choices=sorted(POLICIES),
        help="Keyframe sampling policy (default: covis30)",
    )
    parser.add_argument(
        "--rec",
        type=Path,
        default=REC_DEFAULT,
        help="Recording root (rgb/, mps/, metadata/)",
    )
    parser.add_argument(
        "--clips-json",
        type=Path,
        default=CLIPS_JSON_DEFAULT,
        help="clips.json path",
    )
    parser.add_argument(
        "--t-device-camera",
        type=Path,
        default=T_DC_DEFAULT,
        help="T_device_camera.npy",
    )
    parser.add_argument(
        "--obs-npz",
        type=Path,
        default=OBS_NPZ_DEFAULT,
        help="visible_uids npz cache",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output root (default: <clips-json parent>/keyframes_<policy>)",
    )
    parser.add_argument(
        "clips",
        nargs="*",
        default=["all"],
        help="Clip ids or 'all'",
    )
    args = parser.parse_args()
    policy_name = args.policy
    policy = POLICIES[policy_name]
    rec = args.rec
    out_root = args.out or (args.clips_json.resolve().parent / f"keyframes_{policy_name}")

    clips = json.loads(args.clips_json.read_text())["clips"]
    want = args.clips or ["all"]
    if want == ["all"]:
        selected = clips
    else:
        by_id = {c["clip_id"]: c for c in clips}
        selected = [by_id[name] for name in want]

    frame_ts = np.load(rec / "rgb/camera-rgb_frame_timestamps.npy").astype(np.int64)
    traj_ts = np.load(rec / "mps/closed/trajectory_timestamps.npy").astype(np.int64)
    traj_T = np.load(rec / "mps/closed/trajectory_transforms.npy").astype(np.float64)
    T_dc = np.load(args.t_device_camera).astype(np.float64)
    z = np.load(args.obs_npz)
    obs_ts, offsets, uids_all = z["timestamps_us"], z["offsets"], z["uids"]
    print("loading semidense points…")
    point_uids, xyz = load_semidense_points(rec / "mps/slam/semidense_points.csv.gz")
    Kjson = json.loads((rec / "metadata/camera-rgb_intrinsics_undistorted.json").read_text())
    fx = float(Kjson["intrinsics"]["focal_lengths"]["fx"])
    fy = float(Kjson["intrinsics"]["focal_lengths"]["fy"])
    cx = float(Kjson["intrinsics"]["principal_point"]["cx"])
    cy = float(Kjson["intrinsics"]["principal_point"]["cy"])
    width = int(Kjson["resolution"]["width"])
    height = int(Kjson["resolution"]["height"])
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)

    cap = cv2.VideoCapture(str(rec / "rgb/camera-rgb_undistorted.mp4"))
    if not cap.isOpened():
        raise RuntimeError("cannot open rgb video")
    print(f"rec={rec} policy={policy_name} out={out_root} n_clips={len(selected)}")
    out_root.mkdir(parents=True, exist_ok=True)
    failed: list[str] = []
    for clip in selected:
        try:
            export_one(
                clip, frame_ts, traj_ts, traj_T, T_dc, obs_ts, offsets, uids_all,
                point_uids, xyz, K, fx, fy, cx, cy, width, height, cap,
                out_root, policy_name, policy,
            )
        except Exception as e:
            failed.append(f"{clip['clip_id']}: {e}")
            print(f"FAIL {clip['clip_id']}: {e}")
            continue
    cap.release()
    if failed:
        print(f"done with {len(failed)} failures:")
        for line in failed:
            print(" ", line)
    else:
        print("done: all clips ok")


if __name__ == "__main__":
    main()


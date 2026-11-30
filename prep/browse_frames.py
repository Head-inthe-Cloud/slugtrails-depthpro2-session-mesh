#!/usr/bin/env python3
"""Browse SlugTrails RGB videos and save sample frames + sparse depth.

Navigation: ±5 s, ±1 s, ±1 frame. Save writes a subfolder under
``EVA Evaluating Visual Accessibility/SlugTrails samples/`` with RGB,
metadata, and a sparse depth map from the semidense points that the
SLAM cameras actually observed at that frame, projected into RGB.

Example::

  conda activate eva
  python browse_frames.py
  python browse_frames.py --session BE_0_0 --save-frame 1000   # headless
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import cv2
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.widgets import Button

EVA_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RECORDINGS = Path(
    "/Users/cyqpp/Work/Research/SlugTrailsDev/data/hf_package/"
    "slugtrails-1.0/recordings"
)
DEFAULT_SAVE_ROOT = EVA_ROOT / "SlugTrails samples"
SLUGTRAILS_ROOT = Path("/Users/cyqpp/Work/Research/SlugTrailsDev")

# Aria Gen1 upright RGB uses this after rotate_camera_calib_cw90deg.
MAX_DEPTH_M = 30.0
MIN_DEPTH_M = 0.15
# SLAM tracking is ~10 Hz; keep the nearest observation burst within this.
OBS_MATCH_MAX_US = 100_000
CACHE_DIR = Path(__file__).resolve().parent / "cache"


def list_sessions(recordings: Path) -> list[str]:
    return sorted(
        p.name
        for p in recordings.iterdir()
        if p.is_dir() and (p / "RECORDING.json").is_file()
    )


def load_semidense_points(csv_gz: Path) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(uids, xyz)`` sorted by uid."""
    uids: list[int] = []
    pts: list[list[float]] = []
    with gzip.open(csv_gz, "rt") as f:
        for row in csv.DictReader(f):
            uids.append(int(row["uid"]))
            pts.append(
                [
                    float(row["px_world"]),
                    float(row["py_world"]),
                    float(row["pz_world"]),
                ]
            )
    uid_arr = np.asarray(uids, dtype=np.int64)
    xyz = np.asarray(pts, dtype=np.float64)
    order = np.argsort(uid_arr)
    return uid_arr[order], xyz[order]


def resolve_observations_csv(vrs_path: Path) -> Path:
    """MPS semidense observations live beside the VRS, not in the HF package."""
    parent = vrs_path.parent
    direct = parent / f"mps_{vrs_path.stem}_vrs" / "slam" / "semidense_observations.csv.gz"
    if direct.is_file():
        return direct
    hits = sorted(parent.glob(f"mps_{vrs_path.stem}*/slam/semidense_observations.csv.gz"))
    if not hits:
        raise FileNotFoundError(
            f"No semidense_observations.csv.gz next to {vrs_path}. "
            "Per-frame visibility is not in the HF point cloud."
        )
    return hits[0]


def load_observation_index(obs_csv: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Timestamps (us) and concatenated unique point uids visible at each timestamp.

    Both SLAM cameras are unioned. Built once and cached under ``cache/``.
    """
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache = CACHE_DIR / f"{obs_csv.parent.parent.name}_visible_uids.npz"
    if cache.is_file() and cache.stat().st_mtime >= obs_csv.stat().st_mtime:
        z = np.load(cache)
        print(f"  observation index cache {cache.name}  timestamps={len(z['timestamps_us']):,}")
        return z["timestamps_us"], z["offsets"], z["uids"]

    print(f"  indexing {obs_csv} (first time, a few minutes)…")
    cap = 2_000_000
    ts = np.empty(cap, dtype=np.int64)
    uid = np.empty(cap, dtype=np.int64)
    n = 0
    with gzip.open(obs_csv, "rt") as f:
        reader = csv.reader(f)
        next(reader)  # header
        for row in reader:
            if n == cap:
                cap *= 2
                ts_n = np.empty(cap, dtype=np.int64)
                uid_n = np.empty(cap, dtype=np.int64)
                ts_n[:n] = ts
                uid_n[:n] = uid
                ts, uid = ts_n, uid_n
            uid[n] = int(row[0])
            ts[n] = int(row[1])
            n += 1
            if n % 5_000_000 == 0:
                print(f"    read {n:,} observations")
    ts = ts[:n]
    uid = uid[:n]
    print(f"    sorting {n:,} observations…")
    order = np.argsort(ts, kind="mergesort")
    ts = ts[order]
    uid = uid[order]
    if n == 0:
        timestamps = np.zeros(0, dtype=np.int64)
        offsets = np.zeros(1, dtype=np.int64)
        uids = np.zeros(0, dtype=np.int64)
    else:
        cuts = np.flatnonzero(ts[1:] != ts[:-1]) + 1
        starts = np.empty(len(cuts) + 1, dtype=np.int64)
        ends = np.empty(len(cuts) + 1, dtype=np.int64)
        starts[0] = 0
        starts[1:] = cuts
        ends[:-1] = cuts
        ends[-1] = n
        timestamps = ts[starts]
        pieces: list[np.ndarray] = []
        offsets = np.empty(len(starts) + 1, dtype=np.int64)
        offsets[0] = 0
        for i, (a, b) in enumerate(zip(starts, ends)):
            u = np.unique(uid[a:b])
            pieces.append(u)
            offsets[i + 1] = offsets[i] + len(u)
        uids = np.concatenate(pieces) if pieces else np.zeros(0, dtype=np.int64)
    np.savez(cache, timestamps_us=timestamps, offsets=offsets, uids=uids)
    print(f"    cached {len(timestamps):,} SLAM timestamps → {cache.name}")
    return timestamps, offsets, uids


def lookup_points(point_uids: np.ndarray, xyz: np.ndarray, query: np.ndarray) -> np.ndarray:
    if query.size == 0 or point_uids.size == 0:
        return np.zeros((0, 3), dtype=np.float64)
    idx = np.searchsorted(point_uids, query)
    in_range = idx < point_uids.size
    idx_c = np.clip(idx, 0, point_uids.size - 1)
    ok = in_range & (point_uids[idx_c] == query)
    return xyz[idx_c[ok]]


def visible_points_for_timestamp(
    timestamp_ns: int,
    point_uids: np.ndarray,
    xyz: np.ndarray,
    obs_timestamps_us: np.ndarray,
    obs_offsets: np.ndarray,
    obs_uids: np.ndarray,
) -> tuple[np.ndarray, int, float, int]:
    """Points observed by either SLAM camera nearest this RGB timestamp.

    Returns xyz, observation timestamp (us), |dt| in ms, and uid count.
    """
    if obs_timestamps_us.size == 0:
        return np.zeros((0, 3), dtype=np.float64), 0, float("inf"), 0
    t_us = int(round(timestamp_ns / 1000.0))
    j = int(np.searchsorted(obs_timestamps_us, t_us))
    cands = []
    if j < obs_timestamps_us.size:
        cands.append(j)
    if j > 0:
        cands.append(j - 1)
    best = min(cands, key=lambda i: abs(int(obs_timestamps_us[i]) - t_us))
    obs_us = int(obs_timestamps_us[best])
    dt_ms = abs(obs_us - t_us) / 1000.0
    if dt_ms * 1000.0 > OBS_MATCH_MAX_US:
        return np.zeros((0, 3), dtype=np.float64), obs_us, dt_ms, 0
    a = int(obs_offsets[best])
    b = int(obs_offsets[best + 1])
    query = obs_uids[a:b]
    pts = lookup_points(point_uids, xyz, query)
    return pts, obs_us, dt_ms, int(query.size)


def load_rgb_intrinsics(path: Path) -> tuple[dict, int, int]:
    data = json.loads(path.read_text())
    return data["intrinsics"], int(data["resolution"]["width"]), int(
        data["resolution"]["height"]
    )


def resolve_vrs(session: str) -> Optional[Path]:
    """Prefer SlugTrails helper; fall back to local Aria tree."""
    if str(SLUGTRAILS_ROOT) not in sys.path:
        sys.path.insert(0, str(SLUGTRAILS_ROOT))
    try:
        from slugtrails.paths import resolve_vrs_path

        p = resolve_vrs_path(session)
        if p is not None and p.is_file():
            return p
    except Exception:
        pass
    aria = Path("/Users/cyqpp/Work/Research/Aria/recordings/v3")
    prefix = session.split("_")[0]
    scene = aria / prefix
    if scene.is_dir():
        hits = sorted(scene.glob(f"{session}*.vrs"))
        if hits:
            return hits[0]
    return None


def load_T_device_camera_rgb(vrs_path: Path, upright: bool = True) -> np.ndarray:
    """4x4 T_device_camera for upright undistorted RGB (Gen1: CW90 calib rotate)."""
    from projectaria_tools.core import data_provider, calibration

    provider = data_provider.create_vrs_data_provider(str(vrs_path))
    device_calib = provider.get_device_calibration()
    src = device_calib.get_camera_calib("camera-rgb")
    lin = calibration.get_linear_camera_calibration(
        int(src.get_image_size()[0]),
        int(src.get_image_size()[1]),
        src.get_focal_lengths()[0],
        "pinhole",
        src.get_transform_device_camera(),
    )
    if upright:
        # Matches HF camera-rgb_undistorted.mp4 (np.rot90 k=3 / CW90 calib).
        lin = calibration.rotate_camera_calib_cw90deg(lin)
    return np.asarray(lin.get_transform_device_camera().to_matrix(), dtype=np.float64)


def nearest_pose_index(
    traj_ts: np.ndarray, timestamp_ns: int, max_diff_ms: float = 100.0
) -> Optional[int]:
    idx = int(np.abs(traj_ts.astype(np.int64) - int(timestamp_ns)).argmin())
    dt_ms = abs(int(traj_ts[idx]) - int(timestamp_ns)) / 1e6
    if dt_ms > max_diff_ms:
        return None
    return idx


def project_sparse_depth(
    points_world: np.ndarray,
    T_world_camera: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    width: int,
    height: int,
    max_depth: float = MAX_DEPTH_M,
    min_depth: float = MIN_DEPTH_M,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project world points → sparse depth (HxW, 0=empty) + u,v,z of hits.

    Uses OpenCV pinhole on the upright RGB camera frame
    (T_world_camera must include rotated Gen1 extrinsics).
    Closest point wins per pixel.
    """
    T_cw = np.linalg.inv(T_world_camera)
    pc = (T_cw[:3, :3] @ points_world.T).T + T_cw[:3, 3]
    z = pc[:, 2]
    keep = (z > min_depth) & (z < max_depth)
    pc = pc[keep]
    z = z[keep]
    if pc.size == 0:
        empty = np.zeros((height, width), dtype=np.float32)
        return empty, np.zeros((0, 2)), np.zeros((0,))

    u = fx * pc[:, 0] / z + cx
    v = fy * pc[:, 1] / z + cy
    ui = np.rint(u).astype(np.int32)
    vi = np.rint(v).astype(np.int32)
    in_img = (ui >= 0) & (ui < width) & (vi >= 0) & (vi < height)
    ui, vi, z = ui[in_img], vi[in_img], z[in_img].astype(np.float32)

    depth = np.zeros((height, width), dtype=np.float32)
    # Sort far→near so nearer overwrites.
    order = np.argsort(-z)
    depth[vi[order], ui[order]] = z[order]
    uv = np.stack([ui.astype(np.float64), vi.astype(np.float64)], axis=1)
    return depth, uv, z


def depth_viz(
    depth: np.ndarray, rgb: Optional[np.ndarray] = None, radius: int = 6
) -> np.ndarray:
    """Draw sparse depth as visible disks (1 px points vanish when the frame is scaled)."""
    h, w = depth.shape
    valid = depth > 0
    base = rgb.copy() if rgb is not None else np.zeros((h, w, 3), np.uint8)
    if not np.any(valid):
        return base
    d = depth[valid]
    dmin, dmax = float(np.percentile(d, 2)), float(np.percentile(d, 98))
    if dmax <= dmin:
        dmin, dmax = float(d.min()), float(d.max() + 1e-6)
    norm = np.clip((d - dmin) / (dmax - dmin), 0, 1)
    colors = (plt.cm.turbo(norm)[..., :3] * 255).astype(np.uint8)
    ys, xs = np.where(valid)
    out = base
    r = max(1, int(radius))
    for x, y, col in zip(xs, ys, colors):
        cv2.circle(
            out,
            (int(x), int(y)),
            r,
            (int(col[0]), int(col[1]), int(col[2])),
            -1,
            lineType=cv2.LINE_AA,
        )
    return out


@dataclass
class SessionData:
    session_id: str
    root: Path
    video_path: Path
    frame_timestamps: np.ndarray
    traj_timestamps: np.ndarray
    traj_transforms: np.ndarray  # T_world_device
    point_uids: np.ndarray
    points_world: np.ndarray
    obs_timestamps_us: np.ndarray
    obs_offsets: np.ndarray
    obs_uids: np.ndarray
    observations_path: Path
    T_device_camera: np.ndarray
    intrinsics: dict
    width: int
    height: int
    fps: float
    n_frames: int
    recording_json: dict
    vrs_path: Optional[Path]


def load_session(recordings: Path, session_id: str) -> SessionData:
    root = recordings / session_id
    video_path = root / "rgb" / "camera-rgb_undistorted.mp4"
    ts_path = root / "rgb" / "camera-rgb_frame_timestamps.npy"
    traj_dir = root / "mps" / "closed"
    points_path = root / "mps" / "slam" / "semidense_points.csv.gz"
    K_path = root / "metadata" / "camera-rgb_intrinsics_undistorted.json"
    card_path = root / "RECORDING.json"

    for p in (video_path, ts_path, traj_dir / "trajectory_transforms.npy", points_path, K_path):
        if not p.exists():
            raise FileNotFoundError(p)

    print(f"[{session_id}] loading video timestamps…")
    frame_ts = np.load(ts_path)
    print(f"[{session_id}] loading MPS closed trajectory…")
    traj_ts = np.load(traj_dir / "trajectory_timestamps.npy")
    traj_T = np.load(traj_dir / "trajectory_transforms.npy")
    print(f"[{session_id}] loading semidense points ({points_path.name})…")
    point_uids, points = load_semidense_points(points_path)
    print(f"[{session_id}]  {len(points):,} points")

    vrs = resolve_vrs(session_id)
    if vrs is None:
        raise FileNotFoundError(
            f"No local .vrs for {session_id}; needed for T_device_camera. "
            "Set SLUGTRAILS_ARIA_ROOT or place Aria recordings under "
            "/Users/cyqpp/Work/Research/Aria/recordings/v3"
        )
    obs_csv = resolve_observations_csv(vrs)
    print(f"[{session_id}] loading per-frame observations from {obs_csv}")
    obs_ts, obs_off, obs_uids = load_observation_index(obs_csv)
    print(f"[{session_id}] loading T_device_camera from {vrs}")
    T_dc = load_T_device_camera_rgb(vrs, upright=True)
    intrinsics, w, h = load_rgb_intrinsics(K_path)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    n_vid = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.release()
    n_frames = min(len(frame_ts), n_vid) if n_vid > 0 else len(frame_ts)

    card = json.loads(card_path.read_text()) if card_path.is_file() else {}
    return SessionData(
        session_id=session_id,
        root=root,
        video_path=video_path,
        frame_timestamps=frame_ts[:n_frames],
        traj_timestamps=traj_ts,
        traj_transforms=traj_T,
        point_uids=point_uids,
        points_world=points,
        obs_timestamps_us=obs_ts,
        obs_offsets=obs_off,
        obs_uids=obs_uids,
        observations_path=obs_csv,
        T_device_camera=T_dc,
        intrinsics=intrinsics,
        width=w,
        height=h,
        fps=fps,
        n_frames=n_frames,
        recording_json=card,
        vrs_path=vrs,
    )


class FrameBrowser:
    def __init__(
        self,
        recordings: Path,
        save_root: Path,
        session_id: Optional[str] = None,
        start_frame: int = 0,
    ):
        self.recordings = Path(recordings)
        self.save_root = Path(save_root)
        self.save_root.mkdir(parents=True, exist_ok=True)
        self.sessions = list_sessions(self.recordings)
        if not self.sessions:
            raise RuntimeError(f"No sessions in {self.recordings}")
        if session_id is None:
            session_id = self.sessions[0]
        if session_id not in self.sessions:
            raise ValueError(f"Unknown session {session_id}; have {self.sessions}")

        self.data: Optional[SessionData] = None
        self.cap: Optional[cv2.VideoCapture] = None
        self.frame_idx = int(start_frame)
        self._cache_rgb: Optional[np.ndarray] = None
        self._cache_idx: int = -1
        self._preview_overlay = True
        self._last_status = ""

        self.fig, self.ax = plt.subplots(figsize=(11, 10))
        plt.subplots_adjust(bottom=0.22, left=0.02, right=0.98, top=0.95)
        self._setup_buttons()
        self.fig.canvas.mpl_connect("key_press_event", self.on_key)
        self.load_session(session_id)

    def _setup_buttons(self):
        # Row 0: time / frame nav
        y0, h, w, g = 0.12, 0.045, 0.09, 0.01
        specs = [
            ("-5s", lambda e: self.nav_time(-5.0)),
            ("-1s", lambda e: self.nav_time(-1.0)),
            ("-1f", lambda e: self.nav_frame(-1)),
            ("+1f", lambda e: self.nav_frame(+1)),
            ("+1s", lambda e: self.nav_time(+1.0)),
            ("+5s", lambda e: self.nav_time(+5.0)),
        ]
        self._btns = []
        x = 0.04
        for label, cb in specs:
            axb = plt.axes([x, y0, w, h])
            b = Button(axb, label)
            b.on_clicked(cb)
            self._btns.append(b)
            x += w + g

        ax_save = plt.axes([x + 0.02, y0, 0.14, h])
        self.btn_save = Button(ax_save, "Save frame", color="#7dcea0")
        self.btn_save.on_clicked(lambda e: self.save_current())
        self._btns.append(self.btn_save)

        ax_ov = plt.axes([x + 0.18, y0, 0.12, h])
        self.btn_overlay = Button(ax_ov, "Toggle depth")
        self.btn_overlay.on_clicked(self.toggle_overlay)
        self._btns.append(self.btn_overlay)

        # Row 1: session switch
        y1 = 0.05
        ax_prev = plt.axes([0.04, y1, 0.14, h])
        self.btn_prev_s = Button(ax_prev, "Prev session")
        self.btn_prev_s.on_clicked(lambda e: self.cycle_session(-1))
        ax_next = plt.axes([0.20, y1, 0.14, h])
        self.btn_next_s = Button(ax_next, "Next session")
        self.btn_next_s.on_clicked(lambda e: self.cycle_session(+1))
        self._btns.extend([self.btn_prev_s, self.btn_next_s])

    def load_session(self, session_id: str):
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self.data = load_session(self.recordings, session_id)
        self.cap = cv2.VideoCapture(str(self.data.video_path))
        self.frame_idx = int(np.clip(self.frame_idx, 0, self.data.n_frames - 1))
        self._cache_idx = -1
        self._cache_rgb = None
        self._last_status = f"Loaded {session_id}"
        self.redraw()

    def cycle_session(self, delta: int):
        assert self.data is not None
        i = self.sessions.index(self.data.session_id)
        i = (i + delta) % len(self.sessions)
        self.frame_idx = 0
        self.load_session(self.sessions[i])

    def nav_time(self, seconds: float):
        assert self.data is not None
        t0 = int(self.data.frame_timestamps[self.frame_idx])
        target = t0 + int(seconds * 1e9)
        idx = int(np.abs(self.data.frame_timestamps - target).argmin())
        self.frame_idx = int(np.clip(idx, 0, self.data.n_frames - 1))
        self.redraw()

    def nav_frame(self, delta: int):
        assert self.data is not None
        self.frame_idx = int(
            np.clip(self.frame_idx + delta, 0, self.data.n_frames - 1)
        )
        self.redraw()

    def toggle_overlay(self, _event=None):
        self._preview_overlay = not self._preview_overlay
        self.redraw()

    def on_key(self, event):
        if event.key in ("right", "d"):
            self.nav_frame(+1)
        elif event.key in ("left", "a"):
            self.nav_frame(-1)
        elif event.key == "up":
            self.nav_time(+1.0)
        elif event.key == "down":
            self.nav_time(-1.0)
        elif event.key == "s":
            self.save_current()
        elif event.key == "o":
            self.toggle_overlay()
        elif event.key == "]":
            self.cycle_session(+1)
        elif event.key == "[":
            self.cycle_session(-1)

    def read_rgb(self, idx: int) -> np.ndarray:
        assert self.cap is not None and self.data is not None
        if idx == self._cache_idx and self._cache_rgb is not None:
            return self._cache_rgb
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, bgr = self.cap.read()
        if not ok:
            raise RuntimeError(f"Failed to read frame {idx}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        self._cache_idx = idx
        self._cache_rgb = rgb
        return rgb

    def camera_pose_for_frame(self, idx: int) -> tuple[np.ndarray, int, int, float]:
        """Return T_world_camera, timestamp_ns, traj_idx, dt_ms."""
        assert self.data is not None
        t_ns = int(self.data.frame_timestamps[idx])
        j = nearest_pose_index(self.data.traj_timestamps, t_ns)
        if j is None:
            j = int(np.abs(self.data.traj_timestamps.astype(np.int64) - t_ns).argmin())
        dt_ms = abs(int(self.data.traj_timestamps[j]) - t_ns) / 1e6
        T_wd = self.data.traj_transforms[j]
        T_wc = T_wd @ self.data.T_device_camera
        return T_wc, t_ns, j, dt_ms

    def sparse_depth_for_frame(self, idx: int) -> tuple[np.ndarray, np.ndarray, dict]:
        assert self.data is not None
        T_wc, t_ns, j, dt_ms = self.camera_pose_for_frame(idx)
        fx = float(self.data.intrinsics["focal_lengths"]["fx"])
        fy = float(self.data.intrinsics["focal_lengths"]["fy"])
        cx = float(self.data.intrinsics["principal_point"]["cx"])
        cy = float(self.data.intrinsics["principal_point"]["cy"])
        visible, obs_us, obs_dt_ms, n_obs = visible_points_for_timestamp(
            t_ns,
            self.data.point_uids,
            self.data.points_world,
            self.data.obs_timestamps_us,
            self.data.obs_offsets,
            self.data.obs_uids,
        )
        depth, uv, z = project_sparse_depth(
            visible,
            T_wc,
            fx,
            fy,
            cx,
            cy,
            self.data.width,
            self.data.height,
        )
        info = {
            "timestamp_ns": t_ns,
            "traj_index": int(j),
            "pose_dt_ms": float(dt_ms),
            "obs_timestamp_us": int(obs_us),
            "obs_dt_ms": float(obs_dt_ms),
            "n_observed_uids": int(n_obs),
            "n_projected_points": int(len(visible)),
            "n_depth_pixels": int(np.count_nonzero(depth > 0)),
            "T_world_camera": T_wc,
        }
        return depth, uv, info

    def save_current(self, _event=None) -> Path:
        assert self.data is not None
        idx = self.frame_idx
        rgb = self.read_rgb(idx)
        depth, uv, info = self.sparse_depth_for_frame(idx)
        T_wc = info["T_world_camera"]

        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        folder_name = f"{self.data.session_id}_f{idx:06d}_{stamp}"
        out = self.save_root / folder_name
        out.mkdir(parents=True, exist_ok=False)

        rgb_path = out / "rgb.png"
        cv2.imwrite(str(rgb_path), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        np.save(out / "depth_sparse.npy", depth.astype(np.float32))
        # Also store as .npz with uv list for convenience.
        ys, xs = np.where(depth > 0)
        np.savez_compressed(
            out / "depth_sparse.npz",
            depth=depth.astype(np.float32),
            u=xs.astype(np.int32),
            v=ys.astype(np.int32),
            z=depth[ys, xs].astype(np.float32),
        )
        viz = depth_viz(depth, rgb)
        cv2.imwrite(str(out / "overlay.png"), cv2.cvtColor(viz, cv2.COLOR_RGB2BGR))
        cv2.imwrite(
            str(out / "depth_viz.png"),
            cv2.cvtColor(depth_viz(depth, None), cv2.COLOR_RGB2BGR),
        )
        np.save(out / "T_world_camera.npy", T_wc.astype(np.float64))
        np.save(out / "T_device_camera.npy", self.data.T_device_camera.astype(np.float64))

        K = np.array(
            [
                [
                    self.data.intrinsics["focal_lengths"]["fx"],
                    0.0,
                    self.data.intrinsics["principal_point"]["cx"],
                ],
                [
                    0.0,
                    self.data.intrinsics["focal_lengths"]["fy"],
                    self.data.intrinsics["principal_point"]["cy"],
                ],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        np.save(out / "intrinsics_K.npy", K)

        meta = {
            "session": self.data.session_id,
            "recording_id": self.data.recording_json.get(
                "recording_id", self.data.session_id
            ),
            "floor_stem": self.data.recording_json.get("floor_stem"),
            "parent_video": str(self.data.video_path),
            "parent_video_rel": str(
                self.data.video_path.relative_to(self.data.root)
            ),
            "frame_index": int(idx),
            "timestamp_ns": int(info["timestamp_ns"]),
            "timestamp_s": float(info["timestamp_ns"]) / 1e9,
            "fps": float(self.data.fps),
            "n_frames": int(self.data.n_frames),
            "image_size": [int(self.data.width), int(self.data.height)],
            "pose": {
                "source": "mps/closed/trajectory_transforms.npy",
                "pose_type": "T_world_camera = T_world_device @ T_device_camera",
                "traj_index": int(info["traj_index"]),
                "pose_dt_ms": float(info["pose_dt_ms"]),
                "vrs_for_extrinsics": str(self.data.vrs_path)
                if self.data.vrs_path
                else None,
            },
            "point_cloud": {
                "source": "semidense_observations.csv.gz uids at nearest SLAM timestamp, projected into RGB",
                "points": "mps/slam/semidense_points.csv.gz",
                "observations": str(self.data.observations_path),
                "n_points_total": int(len(self.data.points_world)),
                "obs_timestamp_us": int(info["obs_timestamp_us"]),
                "obs_dt_ms": float(info["obs_dt_ms"]),
                "n_observed_uids": int(info["n_observed_uids"]),
                "n_projected_points": int(info["n_projected_points"]),
                "n_depth_pixels": int(info["n_depth_pixels"]),
                "min_depth_m": MIN_DEPTH_M,
                "max_depth_m": MAX_DEPTH_M,
            },
            "intrinsics": self.data.intrinsics,
            "files": {
                "rgb": "rgb.png",
                "depth_sparse_npy": "depth_sparse.npy",
                "depth_sparse_npz": "depth_sparse.npz",
                "overlay": "overlay.png",
                "depth_viz": "depth_viz.png",
                "T_world_camera": "T_world_camera.npy",
                "T_device_camera": "T_device_camera.npy",
                "intrinsics_K": "intrinsics_K.npy",
            },
            "saved_utc": datetime.now(timezone.utc).isoformat(),
        }
        (out / "metadata.json").write_text(json.dumps(meta, indent=2))
        self._last_status = f"Saved → {out.name}  ({info['n_depth_pixels']} depth px)"
        print(self._last_status)
        self.redraw()
        return out

    def redraw(self):
        assert self.data is not None
        rgb = self.read_rgb(self.frame_idx)
        show = rgb
        n_depth = None
        dt_ms = None
        obs_dt_ms = None
        if self._preview_overlay:
            try:
                depth, _, info = self.sparse_depth_for_frame(self.frame_idx)
                show = depth_viz(depth, rgb)
                n_depth = info["n_depth_pixels"]
                dt_ms = info["pose_dt_ms"]
                obs_dt_ms = info["obs_dt_ms"]
            except Exception as e:
                self._last_status = f"depth preview failed: {e}"

        self.ax.clear()
        self.ax.imshow(show)
        self.ax.axis("off")
        t_ns = int(self.data.frame_timestamps[self.frame_idx])
        t0 = int(self.data.frame_timestamps[0])
        rel_s = (t_ns - t0) / 1e9
        lines = [
            f"{self.data.session_id}  |  frame {self.frame_idx}/{self.data.n_frames - 1}"
            f"  |  t={rel_s:.2f}s (abs {t_ns})",
        ]
        if n_depth is not None:
            lines.append(
                f"visible depth px={n_depth}  poseΔ={dt_ms:.1f}ms  "
                f"obsΔ={obs_dt_ms:.1f}ms  overlay=on"
            )
        else:
            lines.append("overlay=off")
        if self._last_status:
            lines.append(self._last_status)
        self.ax.set_title("\n".join(lines), fontsize=10)
        self.fig.canvas.draw_idle()

    def run(self):
        plt.show()

    def close(self):
        if self.cap is not None:
            self.cap.release()


def refresh_saved_samples(recordings: Path, save_root: Path) -> None:
    """Rewrite sparse depth in existing sample folders using per-frame observations."""
    folders = sorted(
        p for p in Path(save_root).iterdir() if p.is_dir() and (p / "metadata.json").is_file()
    )
    if not folders:
        raise SystemExit(f"No sample folders in {save_root}")
    by_session: dict[str, list[Path]] = {}
    for folder in folders:
        meta = json.loads((folder / "metadata.json").read_text())
        by_session.setdefault(meta["session"], []).append(folder)

    sessions: dict[str, SessionData] = {}
    for session_id, group in by_session.items():
        sessions[session_id] = load_session(recordings, session_id)
        data = sessions[session_id]
        for folder in group:
            meta = json.loads((folder / "metadata.json").read_text())
            idx = int(meta["frame_index"])
            bgr = cv2.imread(str(folder / "rgb.png"), cv2.IMREAD_COLOR)
            if bgr is None:
                raise FileNotFoundError(folder / "rgb.png")
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            t_ns = int(data.frame_timestamps[idx])
            j = nearest_pose_index(data.traj_timestamps, t_ns)
            if j is None:
                j = int(np.abs(data.traj_timestamps.astype(np.int64) - t_ns).argmin())
            dt_ms = abs(int(data.traj_timestamps[j]) - t_ns) / 1e6
            T_wc = data.traj_transforms[j] @ data.T_device_camera
            fx = float(data.intrinsics["focal_lengths"]["fx"])
            fy = float(data.intrinsics["focal_lengths"]["fy"])
            cx = float(data.intrinsics["principal_point"]["cx"])
            cy = float(data.intrinsics["principal_point"]["cy"])
            visible, obs_us, obs_dt_ms, n_obs = visible_points_for_timestamp(
                t_ns,
                data.point_uids,
                data.points_world,
                data.obs_timestamps_us,
                data.obs_offsets,
                data.obs_uids,
            )
            depth, _, _ = project_sparse_depth(
                visible, T_wc, fx, fy, cx, cy, data.width, data.height
            )
            np.save(folder / "depth_sparse.npy", depth.astype(np.float32))
            ys, xs = np.where(depth > 0)
            np.savez_compressed(
                folder / "depth_sparse.npz",
                depth=depth.astype(np.float32),
                u=xs.astype(np.int32),
                v=ys.astype(np.int32),
                z=depth[ys, xs].astype(np.float32),
            )
            viz = depth_viz(depth, rgb)
            cv2.imwrite(str(folder / "overlay.png"), cv2.cvtColor(viz, cv2.COLOR_RGB2BGR))
            cv2.imwrite(
                str(folder / "depth_viz.png"),
                cv2.cvtColor(depth_viz(depth, None), cv2.COLOR_RGB2BGR),
            )
            n_pix = int(np.count_nonzero(depth > 0))
            meta["point_cloud"] = {
                "source": "semidense_observations.csv.gz uids at nearest SLAM timestamp, projected into RGB",
                "points": "mps/slam/semidense_points.csv.gz",
                "observations": str(data.observations_path),
                "n_points_total": int(len(data.points_world)),
                "obs_timestamp_us": int(obs_us),
                "obs_dt_ms": float(obs_dt_ms),
                "n_observed_uids": int(n_obs),
                "n_projected_points": int(len(visible)),
                "n_depth_pixels": n_pix,
                "min_depth_m": MIN_DEPTH_M,
                "max_depth_m": MAX_DEPTH_M,
            }
            meta["pose"]["pose_dt_ms"] = float(dt_ms)
            meta["pose"]["traj_index"] = int(j)
            (folder / "metadata.json").write_text(json.dumps(meta, indent=2))
            print(
                f"{folder.name}: observed={n_obs} projected={len(visible)} "
                f"pixels={n_pix} obsΔ={obs_dt_ms:.2f}ms"
            )


def save_frame_headless(
    recordings: Path, save_root: Path, session: str, frame_index: int
) -> Path:
    browser = FrameBrowser(
        recordings, save_root, session_id=session, start_frame=frame_index
    )
    # Avoid opening a window: save then close.
    out = browser.save_current()
    browser.close()
    plt.close(browser.fig)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--recordings",
        type=Path,
        default=DEFAULT_RECORDINGS,
        help="SlugTrails recordings root",
    )
    parser.add_argument(
        "--save-root",
        type=Path,
        default=DEFAULT_SAVE_ROOT,
        help="Default: EVA/SlugTrails samples",
    )
    parser.add_argument("--session", type=str, default=None)
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument(
        "--save-frame",
        type=int,
        default=None,
        help="Headless: save this frame index and exit",
    )
    parser.add_argument(
        "--refresh-saved",
        action="store_true",
        help="Rewrite sparse depth in existing --save-root folders from per-frame observations",
    )
    args = parser.parse_args()

    if args.refresh_saved:
        refresh_saved_samples(args.recordings, args.save_root)
        return

    if args.save_frame is not None:
        if args.session is None:
            parser.error("--save-frame requires --session")
        out = save_frame_headless(
            args.recordings, args.save_root, args.session, args.save_frame
        )
        print(f"Wrote {out}")
        return

    browser = FrameBrowser(
        args.recordings,
        args.save_root,
        session_id=args.session,
        start_frame=args.start_frame,
    )
    try:
        browser.run()
    finally:
        browser.close()


if __name__ == "__main__":
    main()

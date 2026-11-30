"""Workspace paths from environment variables (no hardcoded EC2/Mac roots)."""

from __future__ import annotations

import os
from pathlib import Path


def _path(name: str, default: str | None = None) -> Path | None:
    raw = os.environ.get(name, default)
    if not raw:
        return None
    return Path(raw).expanduser().resolve()


def slugtrails_data_root() -> Path | None:
    return _path("SLUGTRAILS_DATA_ROOT")


def scene_recording(scene_id: str) -> Path | None:
    root = slugtrails_data_root()
    if root is None:
        return None
    sid = scene_id.replace("-", "_")
    cand = root / "recordings" / sid
    return cand if cand.is_dir() else None


def workspace_root() -> Path:
    return _path("SCENE_WORKSPACE_ROOT", "./workspace") or Path("./workspace")


def scene_workspace(scene_id: str) -> Path:
    sid = scene_id.replace("-", "_")
    return workspace_root() / sid


def depth_pro2_root() -> Path | None:
    return _path("DEPTH_PRO2_ROOT")


def sam3_root() -> Path | None:
    return _path("SAM3_ROOT")


def valid_mask_path() -> Path | None:
    return _path("VALID_MASK_PATH")


def t_device_camera_path() -> Path | None:
    return _path("T_DEVICE_CAMERA_PATH")
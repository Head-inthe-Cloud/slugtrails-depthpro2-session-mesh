#!/usr/bin/env python3
"""Depth Pro 2 batch inference on SlugTrails keyframes → flat ``*_depth.npy`` trees.

Open-source reconstruction of the EC2 helper that was not tracked in
``hazard-detection`` git. Expects Apple's ``ml-depth-pro-2`` checkout at
``DEPTH_PRO2_ROOT`` (``uv sync`` / venv with ``depth-pro-2`` on PATH).

Output layout (matches ``fuse_pow3r_tsdf``)::

  {out_root}/depths/{clip_id}/{frame_stem}_depth.npy
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from fov_mask import apply_fov_to_depth  # noqa: E402

DEPTH_MIN = 0.15
DEPTH_MAX = 15.0

DEPTH_SUBDIR = "depths"


def dp2_python() -> Path:
    root = os.environ.get("DEPTH_PRO2_ROOT")
    if not root:
        raise SystemExit("Set DEPTH_PRO2_ROOT to your ml-depth-pro-2 clone")
    root_p = Path(root).expanduser()
    for cand in (
        root_p / ".venv" / "bin" / "python",
        root_p / ".venv" / "Scripts" / "python.exe",
    ):
        if cand.is_file():
            return cand
    return Path(sys.executable)


def wait_gpu_free(need_mib: int) -> None:
    if need_mib <= 0 or shutil.which("nvidia-smi") is None:
        return
    while True:
        try:
            out = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=memory.free",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
            )
            free = int(out.strip().splitlines()[0].strip())
        except (subprocess.CalledProcessError, ValueError):
            return
        if free >= need_mib:
            return
        print(f"GPU free_mib={free} < {need_mib}; sleeping 60s", flush=True)
        time.sleep(60)


def predict_one(
    rgb_path: Path,
    out_depth: Path,
    *,
    dp2_py: Path,
    model: str,
    f_px: float | None,
) -> None:
    out_depth.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="dp2_") as td:
        tdir = Path(td)
        stem = rgb_path.stem
        # DP2 CLI expects an image path; copy to stable name.
        img_in = tdir / f"{stem}.png"
        bgr = cv2.imread(str(rgb_path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise RuntimeError(f"cannot read {rgb_path}")
        cv2.imwrite(str(img_in), bgr)
        cli = dp2_py.parent / "depth-pro-2"
        if not cli.is_file():
            cli = dp2_py.parent / "depth-pro-2.exe"
        if not cli.is_file():
            raise SystemExit(
                f"depth-pro-2 CLI not found under {dp2_py.parent}; "
                "run `uv sync` in DEPTH_PRO2_ROOT"
            )
        out_dir = tdir / "out"
        out_dir.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                str(cli),
                "predict",
                "-i",
                str(img_in),
                "-o",
                str(out_dir),
                "-m",
                model,
                "--save-npz",
            ],
            check=True,
            cwd=str(Path(os.environ["DEPTH_PRO2_ROOT"]).expanduser()),
        )

        npz_hits = list((tdir / "out").glob("*.npz"))
        if not npz_hits:
            npz_hits = list(tdir.glob("**/*.npz"))
        if not npz_hits:
            raise RuntimeError(f"no npz from DP2 for {rgb_path}")
        z = np.load(npz_hits[0])
        depth = np.asarray(z["depth"], dtype=np.float32)
        if depth.ndim == 3:
            depth = depth[..., 0]
        h, w = bgr.shape[:2]
        if depth.shape[:2] != (h, w):
            depth = cv2.resize(depth, (w, h), interpolation=cv2.INTER_LINEAR)
        if f_px is not None and "focallength_px" in z:
            # Keep metric scale tied to SlugTrails intrinsics when DP2 focal differs.
            f_model = float(np.asarray(z["focallength_px"]).reshape(-1)[0])
            if f_model > 1e-3:
                depth = depth * (f_px / f_model)
        depth = apply_fov_to_depth(depth)
        depth[(depth < DEPTH_MIN) | (depth > DEPTH_MAX)] = 0.0
        np.save(out_depth, depth.astype(np.float32))


def keyframe_f_px(folder: Path) -> float | None:
    k_path = folder / "intrinsics_K.npy"
    if not k_path.is_file():
        return None
    k = np.load(k_path)
    return float((k[0, 0] + k[1, 1]) * 0.5)


def iter_frames(key_root: Path, clip: str) -> list[tuple[Path, str]]:
    clip_dir = key_root / clip
    if not clip_dir.is_dir():
        raise FileNotFoundError(f"missing keyframes {clip_dir}")
    out: list[tuple[Path, str]] = []
    for d in sorted(clip_dir.iterdir()):
        if not d.is_dir():
            continue
        rgb = d / "rgb.png"
        if rgb.is_file():
            out.append((d, d.name))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-root", type=Path, required=True)
    ap.add_argument("--key-root", type=Path, default=None)
    ap.add_argument("--clips", nargs="+", required=True)
    ap.add_argument("--model", default=os.environ.get("DEPTH_PRO2_MODEL", "depthpro2-h"))
    ap.add_argument("--skip-existing", action="store_true", default=True)
    ap.add_argument("--no-skip-existing", dest="skip_existing", action="store_false")
    ap.add_argument("--need-free-mib", type=int, default=0)
    ap.add_argument(
        "--no-pow3r-compare",
        action="store_true",
        help="legacy flag (no-op; kept for runner compatibility)",
    )
    args = ap.parse_args()

    key_root = args.key_root or Path(
        os.environ.get("KEYFRAME_ROOT", args.out_root.parent / "keyframes_fps10")
    )
    depth_root = args.out_root / DEPTH_SUBDIR
    dp2_py = dp2_python()
    wait_gpu_free(args.need_free_mib)

    n_ok = n_skip = n_fail = 0
    for clip in args.clips:
        print(f"\n=== DP2 clip {clip} ===", flush=True)
        for folder, stem in iter_frames(key_root, clip):
            out_d = depth_root / clip / f"{stem}_depth.npy"
            if args.skip_existing and out_d.is_file():
                n_skip += 1
                continue
            try:
                predict_one(
                    folder / "rgb.png",
                    out_d,
                    dp2_py=dp2_py,
                    model=args.model,
                    f_px=keyframe_f_px(folder),
                )
                n_ok += 1
                if n_ok % 25 == 0:
                    print(f"  wrote {n_ok} depths…", flush=True)
            except Exception as e:
                n_fail += 1
                print(f"  FAIL {stem}: {e}", flush=True)
    print(
        f"\nDONE depths ok={n_ok} skip={n_skip} fail={n_fail} → {depth_root}",
        flush=True,
    )
    if n_ok + n_skip < 1:
        raise SystemExit("no depth maps produced")


if __name__ == "__main__":
    main()
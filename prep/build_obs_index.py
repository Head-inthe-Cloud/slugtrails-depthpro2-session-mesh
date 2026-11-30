#!/usr/bin/env python3
"""Build (or refresh) the semidense visibility NPZ used by ``export_clip_keyframes``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PREP = Path(__file__).resolve().parent
sys.path.insert(0, str(PREP))
from browse_frames import load_observation_index  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "obs_csv",
        type=Path,
        nargs="?",
        help="…/mps/slam/semidense_observations.csv.gz",
    )
    ap.add_argument("--recording", type=Path, help="recording root (uses mps/slam/…)")
    ap.add_argument("--out", type=Path, required=True, help="output .npz path")
    args = ap.parse_args()
    if args.obs_csv is None:
        if args.recording is None:
            ap.error("pass obs_csv or --recording")
        obs_csv = args.recording / "mps" / "slam" / "semidense_observations.csv.gz"
    else:
        obs_csv = args.obs_csv
    if not obs_csv.is_file():
        raise SystemExit(f"missing {obs_csv}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    ts, off, uids = load_observation_index(obs_csv)
    # load_observation_index writes cache under prep/cache; copy to --out
    cache_parent = obs_csv.parent.parent
    cache_name = f"{cache_parent.name}_visible_uids.npz"
    import shutil

    from browse_frames import CACHE_DIR

    built = CACHE_DIR / cache_name
    if not built.is_file():
        built = PREP / "cache" / cache_name
    if built.is_file():
        shutil.copy2(built, args.out)
    else:
        import numpy as np

        np.savez(args.out, timestamps_us=ts, offsets=off, uids=uids)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
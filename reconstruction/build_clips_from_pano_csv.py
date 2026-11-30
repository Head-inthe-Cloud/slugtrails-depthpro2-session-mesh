#!/usr/bin/env python3
"""Build clips.json: walk segments between panos + panorama clips @ fps2."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--recording", type=Path, required=True)
    ap.add_argument("--recording-id", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument(
        "--lead-in-s",
        type=float,
        default=10.0,
        help="seconds before first pano for lead_in",
    )
    args = ap.parse_args()
    rec = args.recording
    csv_path = rec / "labels" / "panorama_timestamp_labels.csv"
    if not csv_path.is_file():
        raise SystemExit(f"missing {csv_path}")
    rows = list(csv.DictReader(csv_path.open()))
    panos = []
    for i, r in enumerate(rows):
        start = float(r["start_timestamp_s"])
        end = float(r["end_timestamp_s"])
        panos.append(
            {
                "clip_id": f"pano_{i:02d}",
                "kind": "panorama",
                "start_s": start,
                "end_s": end,
                "pano_index": i,
                "duration_s": end - start,
                "x_m": float(r.get("x_m") or 0),
                "y_m": float(r.get("y_m") or 0),
                "sample_policy": "fps2",
            }
        )
    ts_path = rec / "rgb" / "camera-rgb_frame_timestamps.npy"
    frame_ts = np.load(ts_path)
    t_video0 = float(frame_ts[0]) / 1e9
    t_video1 = float(frame_ts[-1]) / 1e9

    walks: list[dict] = []
    p0 = panos[0]["start_s"]
    lead_start = max(t_video0, p0 - args.lead_in_s)
    if p0 - lead_start >= 1.0:
        walks.append(
            {
                "clip_id": "walk_lead_in",
                "kind": "lead_in",
                "start_s": lead_start,
                "end_s": p0,
                "duration_s": p0 - lead_start,
                "prev_pano": None,
                "next_pano": 0,
                "sample_policy": "fps10",
            }
        )
    for i in range(len(panos) - 1):
        a, b = panos[i]["end_s"], panos[i + 1]["start_s"]
        if b - a < 0.5:
            continue
        walks.append(
            {
                "clip_id": f"walk_{i:02d}_to_{i + 1:02d}",
                "kind": "between_panos",
                "start_s": a,
                "end_s": b,
                "duration_s": b - a,
                "prev_pano": i,
                "next_pano": i + 1,
                "sample_policy": "fps10",
            }
        )
    last_end = panos[-1]["end_s"]
    if t_video1 - last_end >= 1.0:
        walks.append(
            {
                "clip_id": "walk_trail",
                "kind": "trail",
                "start_s": last_end,
                "end_s": t_video1,
                "duration_s": t_video1 - last_end,
                "prev_pano": len(panos) - 1,
                "next_pano": None,
                "sample_policy": "fps10",
            }
        )
    out = {
        "recording": args.recording_id,
        "pano_csv": str(csv_path),
        "n_panos": len(panos),
        "t_video_s": [t_video0, t_video1],
        "clips": walks + panos,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2))
    print(
        f"wrote {args.out} walks={len(walks)} panos={len(panos)} "
        f"video=[{t_video0:.2f},{t_video1:.2f}]"
    )


if __name__ == "__main__":
    main()

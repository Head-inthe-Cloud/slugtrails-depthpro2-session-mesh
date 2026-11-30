#!/usr/bin/env python3
"""Run SAM3 text prompts on keyframe RGBs → per-frame bool masks.

Examples (conda env ``sam3`` on GPU host)::

  python sam3_text_masks.py ~/EVA/clip_recon/keyframes_fps10 \\
      --prompt wall --out-root ~/EVA/clip_recon/BE_0_0/sam3_masks/wall

  python sam3_text_masks.py ~/EVA/clip_recon/keyframes_fps10_BE_1_0 \\
      --prompt person --out-root ~/EVA/clip_recon/BE_1_0/sam3_masks/person \\
      --also-prompt \"people\"

  # Only the 1 FPS wall-vote subset:
  python sam3_text_masks.py ~/EVA/clip_recon/keyframes_fps10 \\
      --prompt door --also-prompt doors \\
      --frame-list frames_1fps.json \\
      --out-root ~/EVA/clip_recon/BE_0_0/sam3_masks/door
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from sam3 import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor


def load_frame_list(path: Path) -> list[tuple[str, str]]:
    """Return [(clip, stem), ...] from frames_1fps.json-style list."""
    raw = json.loads(Path(path).read_text())
    if isinstance(raw, dict) and "frames" in raw:
        raw = raw["frames"]
    out: list[tuple[str, str]] = []
    for row in raw:
        clip = str(row["clip"])
        stem = str(row.get("stem") or row.get("frame") or row.get("name"))
        out.append((clip, stem))
    return out


def list_frame_dirs(
    key_root: Path,
    clips: list[str] | None,
    frame_list: list[tuple[str, str]] | None = None,
) -> list[Path]:
    if frame_list is not None:
        frames: list[Path] = []
        missing = 0
        for clip, stem in frame_list:
            folder = key_root / clip / stem
            if (folder / "rgb.png").is_file():
                frames.append(folder)
            else:
                missing += 1
        if missing:
            print(f"warn: {missing}/{len(frame_list)} frame-list entries missing rgb", flush=True)
        return frames

    clip_dirs = sorted(p for p in key_root.iterdir() if p.is_dir())
    if clips:
        want = set(clips)
        clip_dirs = [p for p in clip_dirs if p.name in want]
    frames = []
    for c in clip_dirs:
        frames.extend(
            sorted(
                p
                for p in c.iterdir()
                if p.is_dir() and (p / "rgb.png").is_file()
            )
        )
    return frames


def sam3_mask(processor: Sam3Processor, autocast, bgr: np.ndarray, prompt: str) -> np.ndarray:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(rgb)
    with autocast:
        state = processor.set_image(pil)
        state = processor.set_text_prompt(prompt=prompt, state=state)
    masks = state.get("masks")
    if masks is None or len(masks) == 0:
        return np.zeros(rgb.shape[:2], dtype=bool)
    m = masks.detach().float().cpu().numpy()
    if m.ndim == 4:
        m = m[:, 0]
    return (m > 0.5).any(axis=0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("key_root", type=Path)
    ap.add_argument("--prompt", type=str, required=True)
    ap.add_argument("--also-prompt", action="append", default=[], help="Extra prompts OR-merged")
    ap.add_argument("--out-root", type=Path, required=True)
    ap.add_argument("--clips", nargs="*", default=None)
    ap.add_argument(
        "--frame-list",
        type=Path,
        default=None,
        help="JSON list of {clip,stem} (e.g. frames_1fps.json); overrides --clips",
    )
    ap.add_argument("--confidence", type=float, default=0.5)
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--viz-every", type=int, default=0, help="Save overlay every N frames (0=off)")
    args = ap.parse_args()

    frame_list = load_frame_list(args.frame_list) if args.frame_list else None
    frames = list_frame_dirs(args.key_root, args.clips, frame_list=frame_list)
    if not frames:
        raise SystemExit(f"no frames under {args.key_root}")
    prompts = [args.prompt, *args.also_prompt]
    args.out_root.mkdir(parents=True, exist_ok=True)
    (args.out_root / "meta.json").write_text(
        json.dumps(
            {
                "key_root": str(args.key_root),
                "prompts": prompts,
                "n_frames": len(frames),
                "confidence": args.confidence,
                "frame_list": str(args.frame_list) if args.frame_list else None,
            },
            indent=2,
        )
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"SAM3 on {device}  prompts={prompts}  frames={len(frames)}", flush=True)
    model = build_sam3_image_model()
    processor = Sam3Processor(model, confidence_threshold=args.confidence)
    autocast = torch.autocast(device, dtype=torch.bfloat16 if device == "cuda" else torch.float32)

    for i, folder in enumerate(tqdm(frames, desc="sam3")):
        clip = folder.parent.name
        out_dir = args.out_root / clip
        out_dir.mkdir(parents=True, exist_ok=True)
        out_npy = out_dir / f"{folder.name}.npy"
        if args.skip_existing and out_npy.is_file():
            continue
        bgr = cv2.imread(str(folder / "rgb.png"), cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        union = np.zeros(bgr.shape[:2], dtype=bool)
        for p in prompts:
            union |= sam3_mask(processor, autocast, bgr, p)
        np.save(out_npy, union.astype(np.uint8))
        if args.viz_every and (i % args.viz_every == 0):
            ov = bgr.copy()
            ov[union] = (0.45 * ov[union] + 0.55 * np.array([40, 200, 40])).astype(np.uint8)
            cv2.imwrite(str(out_dir / f"{folder.name}_viz.jpg"), ov, [int(cv2.IMWRITE_JPEG_QUALITY), 80])

    print(f"done → {args.out_root}", flush=True)


if __name__ == "__main__":
    main()

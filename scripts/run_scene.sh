#!/usr/bin/env bash
# Full DP2 with-panorama + SAM3 person filter + session TSDF + CC≤5000.
# Usage: ./scripts/run_scene.sh [BE_1_0]
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SCENE_ARG="${1:-}"
if [[ -n "$SCENE_ARG" ]]; then
  export CONFIG="${CONFIG:-$ROOT/config.yaml}"
  if [[ -f "$CONFIG" ]]; then
    python3 - "$CONFIG" "$SCENE_ARG" <<'PY'
import sys
from pathlib import Path
import yaml
p, scene = Path(sys.argv[1]), sys.argv[2].replace("-", "_")
text = p.read_text()
if "scene_id:" in text:
    import re
    text = re.sub(r"^scene_id:.*$", f"scene_id: {scene}", text, count=1, flags=re.M)
else:
    text = f"scene_id: {scene}\n" + text
p.write_text(text)
PY
  fi
fi
# shellcheck source=load_config.sh
source "$ROOT/scripts/load_config.sh"
PY="${PYTHON_RECON}"
DP2_PY="${PYTHON_DP2:-$PY}"
SAM3_PY="${PYTHON_SAM3}"
BE="$BE"
DP="$BE/recon/depth_pro2_withpano"
DEPTH_RAW="$DP/depths"
DEPTH_NH="$DP/depths_nohuman"
MASK_ROOT="$BE/sam3_masks/person"
CLIPS="$BE/code/clips.json"
OUT="$DP/tsdf_mv_consensus_session_dmax5"
LOG="$BE/logs/run_scene.log"
mkdir -p "$BE/logs" "$DP" "$DEPTH_RAW" "$DEPTH_NH" "$MASK_ROOT" "$OUT"
exec > >(tee -a "$LOG") 2>&1
stage() { echo; echo "===== $* ====="; }

if [[ ! -f "$CLIPS" ]]; then
  stage "prep (missing clips.json)"
  bash "$ROOT/scripts/prep_scene.sh"
fi

stage "1 Depth Pro 2 (walk + pano clips)"
ALL_CLIPS=$("$PY" -c "import json; print(' '.join(c['clip_id'] for c in json.load(open('$CLIPS'))['clips']))")
# shellcheck disable=SC2086
"$DP2_PY" -u "$ROOT/reconstruction/run_depth_pro2_chunk_clouds.py" \
  --out-root "$DP" --key-root "$KEYFRAME_ROOT" --need-free-mib 0 --clips $ALL_CLIPS

stage "2 SAM3 person masks"
export PYTHONPATH="${SAM3_ROOT}:${PYTHONPATH:-}"
N_KEYS=$(find "$KEYFRAME_ROOT" -name rgb.png | wc -l | tr -d ' ')
N_MASK=$(find "$MASK_ROOT" -name '*.npy' 2>/dev/null | wc -l | tr -d ' ')
if [[ "$N_MASK" -lt "$N_KEYS" ]]; then
  "$SAM3_PY" -u "$ROOT/reconstruction/sam3_text_masks.py" "$KEYFRAME_ROOT" \
    --prompt person --also-prompt people \
    --out-root "$MASK_ROOT" --skip-existing --viz-every 0
fi

stage "2b person-filtered depths"
"$PY" -u "$ROOT/reconstruction/filter_depth_human_masks.py" \
  "$DEPTH_RAW" "$MASK_ROOT" --out-root "$DEPTH_NH" --dilate 3 --skip-existing

stage "3 session TSDF"
run_fuse() {
  "$PY" -u "$ROOT/reconstruction/fuse_session_mv_consensus.py" \
    --depth-root "$DEPTH_NH" --key-root "$KEYFRAME_ROOT" \
    --clips-json "$CLIPS" --out-dir "$OUT" \
    --depth-max 5 --voxel "$1" --sdf-trunc "$2" \
    --block-count 250000 --extract-device auto --force
}
if ! run_fuse 0.04 0.12; then
  run_fuse 0.05 0.15
fi

stage "4 CC clean ≤5000"
CLEAN="$OUT/session_full_clean_cc5000.ply"
"$PY" -u "$ROOT/reconstruction/session_mesh_cc_sweep.py" \
  --mesh "$OUT/session_full.ply" --thresholds 5000 \
  --export-clean 5000 --clean-out "$CLEAN" --out-dir "$OUT/mesh_cc_sweep"

echo "MESH=$CLEAN"
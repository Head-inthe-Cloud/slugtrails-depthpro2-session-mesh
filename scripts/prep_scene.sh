#!/usr/bin/env bash
# Build clips.json, obs index, and keyframes (walk fps10 + pano fps2).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
CONFIG="${CONFIG:-$ROOT/config.yaml}"
# shellcheck source=load_config.sh
source "$ROOT/scripts/load_config.sh"
PY="${PYTHON_RECON}"
BE="$BE"
REC="$SLUGTRAILS_RECORDING"
mkdir -p "$BE/code" "$BE/logs" "$KEYFRAME_ROOT"
OBS_OUT="$BE/code/mps_visible_uids.npz"
if [[ ! -f "$OBS_OUT" ]]; then
  "$PY" -u "$ROOT/prep/build_obs_index.py" --recording "$REC" --out "$OBS_OUT"
fi
"$PY" -u "$ROOT/reconstruction/build_clips_from_pano_csv.py" \
  --recording "$REC" --recording-id "$SCENE_ID" --out "$BE/code/clips.json"
export OBS_NPZ_PATH="$OBS_OUT"
export CLIPS_JSON_PATH="$BE/code/clips.json"
WALK_CLIPS=$("$PY" -c "import json; print(' '.join(c['clip_id'] for c in json.load(open('$BE/code/clips.json'))['clips'] if c.get('kind')!='panorama'))")
PANO_CLIPS=$("$PY" -c "import json; print(' '.join(c['clip_id'] for c in json.load(open('$BE/code/clips.json'))['clips'] if c.get('kind')=='panorama'))")
# shellcheck disable=SC2086
"$PY" -u "$ROOT/prep/export_clip_keyframes.py" \
  --policy fps10 --rec "$REC" --clips-json "$BE/code/clips.json" \
  --t-device-camera "$T_DEVICE_CAMERA_PATH" --obs-npz "$OBS_OUT" \
  --out "$KEYFRAME_ROOT" $WALK_CLIPS
# shellcheck disable=SC2086
"$PY" -u "$ROOT/prep/export_clip_keyframes.py" \
  --policy fps2 --rec "$REC" --clips-json "$BE/code/clips.json" \
  --t-device-camera "$T_DEVICE_CAMERA_PATH" --obs-npz "$OBS_OUT" \
  --out "$KEYFRAME_ROOT" $PANO_CLIPS
echo "PREP_DONE scene=$SCENE_ID keyframes=$KEYFRAME_ROOT"
#!/usr/bin/env bash
# Source after setting CONFIG path. Exports env vars for pipeline scripts.
set -euo pipefail
_LIB_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
_REPO_ROOT="$(cd "$_LIB_DIR/.." && pwd)"
CONFIG="${CONFIG:-$_REPO_ROOT/config.yaml}"
if [[ ! -f "$CONFIG" ]]; then
  echo "Copy config.example.yaml → config.yaml and edit paths." >&2
  exit 1
fi
eval "$(
  python3 - "$CONFIG" <<'PY'
import os, sys
from pathlib import Path
try:
    import yaml
except ImportError:
    raise SystemExit("pip install pyyaml for config parsing")
cfg = yaml.safe_load(Path(sys.argv[1]).read_text()) or {}
scene = cfg.get("scene_id", "BE_1_0").replace("-", "_")
ws_root = Path(os.path.expanduser(cfg.get("workspace_root", "./workspace")))
ws = ws_root / scene
data = Path(os.path.expanduser(cfg["slugtrails_data_root"]))
rec = data / "recordings" / scene
env = {
    "SCENE_ID": scene,
    "SCENE_WORKSPACE_ROOT": str(ws_root),
    "SLUGTRAILS_DATA_ROOT": str(data),
    "SLUGTRAILS_RECORDING": str(rec),
    "DEPTH_PRO2_ROOT": str(Path(os.path.expanduser(cfg["depth_pro2_root"]))),
    "SAM3_ROOT": str(Path(os.path.expanduser(cfg.get("sam3_root", "")))),
    "VALID_MASK_PATH": str(Path(os.path.expanduser(cfg.get("valid_mask", "")))),
    "T_DEVICE_CAMERA_PATH": str(Path(os.path.expanduser(cfg.get("t_device_camera", "")))),
    "PYTHON_RECON": cfg.get("python_recon", "python"),
    "PYTHON_DP2": cfg.get("python_dp2", ""),
    "PYTHON_SAM3": cfg.get("python_sam3", cfg.get("python_recon", "python")),
    "DEPTH_PRO2_MODEL": cfg.get("depth_pro2_model", "depthpro2-h"),
    "BE": str(ws),
    "KEYFRAME_ROOT": str(ws / "keyframes_fps10"),
}
for k, v in env.items():
    if v:
        print(f'export {k}="{v}"')
PY
)"
export REPO_ROOT="${REPO_ROOT:-$_REPO_ROOT}"
export PYTHONPATH="${REPO_ROOT}/reconstruction:${REPO_ROOT}/prep:${PYTHONPATH:-}"
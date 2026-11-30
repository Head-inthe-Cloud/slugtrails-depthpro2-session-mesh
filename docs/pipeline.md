# DP2 with-panorama session mesh

Canonical recipe (from EVA `PROTOCOL.md` §10):

1. **clips.json** — walk segments @ 10 fps + panorama clips @ 2 fps (`build_clips_from_pano_csv.py`).
2. **keyframes_fps10/** — RGB, sparse depth, `intrinsics_K.npy`, `T_world_camera.npy` per frame (`export_clip_keyframes.py`).
3. **depths/** — Depth Pro 2 metric depth per keyframe, flat `{clip}/{stem}_depth.npy`.
4. **SAM3 person** masks → **depths_nohuman/** via morphological dilate (3 px).
5. **session mv_consensus TSDF** with `--depth-max 5` m integration cap.
6. **CC≤5000** triangle-component filter on `session_full.ply`.

Person filtering is **always on** in `scripts/run_scene.sh` (not optional).
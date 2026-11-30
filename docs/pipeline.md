# Session mesh pipeline

This page matches the tutorial in the README: one **SlugTrails** indoor recording (RGB frames plus poses) from clip preparation through depth, person masking, fusion, and the final **mesh**.

Steps for one scene:

1. **clips.json** — Define walk segments (about 10 frames per second) and panorama segments (about 2 frames per second) using `build_clips_from_pano_csv.py`.
2. **keyframes_fps10/** — Export RGB, sparse depth, intrinsics, and world pose per frame with `export_clip_keyframes.py`.
3. **depths/** — Run Depth Pro 2 to write one metric depth `.npy` per keyframe (`{clip}/{stem}_depth.npy`).
4. **Person masks** — SAM 3 text prompts for “person” / “people”; dilate masks slightly, then write person-filtered depth maps beside the raw depths.
5. **Session TSDF** — Fuse all filtered views with a 5 m depth integration cap (`fuse_session_mv_consensus.py`).
6. **Mesh cleanup** — Drop tiny disconnected triangle components from `session_full.ply` and export the cleaned session mesh.

Person filtering is **always on** in `scripts/run_scene.sh` (not optional).
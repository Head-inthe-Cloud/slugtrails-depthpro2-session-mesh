# slugtrails-depthpro2-session-mesh

Plug-and-play **SlugTrails → Depth Pro 2 (with panorama clips) → SAM3 person filter → Open3D TSDF → CC≤5000 mesh**.

This repo ships **integration code only** — no SlugTrails recordings, no model weights, no prebuilt meshes.

## Quick start (≤10 steps)

1. `git clone https://github.com/Head-inthe-Cloud/slugtrails-depthpro2-session-mesh.git && cd slugtrails-depthpro2-session-mesh`
2. `conda env create -f environment.yml && conda activate slugtrails-dp2-mesh`
3. `cp config.example.yaml config.yaml` and set `slugtrails_data_root`, `depth_pro2_root`, `sam3_root`
4. Clone Apple DP2: `git clone https://github.com/apple-aiml-research/ml-depth-pro-2.git ~/third_party/ml-depth-pro-2 && cd ~/third_party/ml-depth-pro-2 && uv sync` (first `depth-pro-2 predict` downloads weights per **LICENSE_MODEL**)
5. Clone SAM3: `git clone https://github.com/facebookresearch/sam3.git ~/third_party/sam3` and `pip install -e .` in your SAM env; download the image checkpoint from Hugging Face per Meta’s SAM License
6. Download SlugTrails: `huggingface-cli download slugtrails-1.0 --repo-type dataset --local-dir ~/data/slugtrails-1.0`
7. Ensure `config.yaml` points at `~/data/slugtrails-1.0` and set `scene_id: BE_1_0` (or another `recordings/<id>` folder)
8. `chmod +x scripts/*.sh`
9. **One command:** `./scripts/run_scene.sh BE_1_0`
10. Output mesh: `workspace/BE_1_0/recon/depth_pro2_withpano/tsdf_mv_consensus_session_dmax5/session_full_clean_cc5000.ply`

Optional prep only: `./scripts/prep_scene.sh` (clips + keyframes before depth).

## Pipeline

| Stage | Script |
|-------|--------|
| Clips + keyframes | `scripts/prep_scene.sh` |
| Depth Pro 2 | `reconstruction/run_depth_pro2_chunk_clouds.py` |
| SAM3 person masks | `reconstruction/sam3_text_masks.py` |
| Depth filter | `reconstruction/filter_depth_human_masks.py` |
| Session TSDF | `reconstruction/fuse_session_mv_consensus.py` |
| Floater clean | `reconstruction/session_mesh_cc_sweep.py` |

Details: `docs/pipeline.md`, prerequisites: `docs/PREREQUISITES.md`.

## Environment variables

Set via `config.yaml` → `scripts/load_config.sh`:

| Variable | Meaning |
|----------|---------|
| `SLUGTRAILS_DATA_ROOT` | HF dataset root |
| `DEPTH_PRO2_ROOT` | Apple `ml-depth-pro-2` clone |
| `SAM3_ROOT` | SAM3 checkout on `PYTHONPATH` |
| `VALID_MASK_PATH` | Aria valid disk mask (default: `assets/valid_mask.png`) |
| `T_DEVICE_CAMERA_PATH` | `T_device_camera.npy` (default bundled asset) |

## EC2 gap (documented)

The historical helper `run_depth_pro2_chunk_clouds.py` on EC2 was **not** in the `hazard-detection` git history. This repository includes an **open-source replacement** that shells out to Apple’s `depth-pro-2 predict --save-npz`. If you have the original EC2 script, diff against ours and file an issue — behavior should match flat `{clip}/{stem}_depth.npy` layout.

## Citations

- **Depth Pro 2:** Bochkanov et al., [arXiv:2611.26603](https://arxiv.org/abs/2611.26603)
- **SAM 3:** Meta, [facebookresearch/sam3](https://github.com/facebookresearch/sam3)
- **SlugTrails:** Cheng & Manduchi, [arXiv:2609.19876](https://arxiv.org/abs/2609.19876) — dataset **CC BY 4.0**

## License

MIT for code in this repository. See `NOTICE` and `THIRD_PARTY.md`.
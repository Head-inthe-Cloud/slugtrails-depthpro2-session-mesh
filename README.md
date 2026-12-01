# Tutorial: indoor RGB + poses → mesh (Depth Pro 2)

This repository is a **simple, step-by-step tutorial** for turning **indoor RGB video with camera poses** into a **3D mesh**, using **[Depth Pro 2](https://arxiv.org/abs/2611.26603)** for metric depth. We walk through the full path on the **[SlugTrails](https://huggingface.co/datasets/slugtrails-1.0)** dataset—a worked example of egocentric indoor video where poses are already available. Along the way we use [SAM 3](https://github.com/facebookresearch/sam3) to keep people out of the geometry and Open3D to fuse many views into one mesh.

You download SlugTrails scenes, model weights, and run the steps on your machine. This repo does not ship recordings, weights, or finished meshes.

## Demo

Depth Pro 2 reconstruction on SlugTrails (`BE_1_0`) — floor-plan emerge → bird-in → egocentric walkthrough. You only need a **video** and **good camera poses** (no LiDAR).

[![Depth Pro 2 on SlugTrails — trilogy demo](https://img.youtube.com/vi/9Hp2bn3SaL0/maxresdefault.jpg)](https://www.youtube.com/watch?v=9Hp2bn3SaL0)

**Watch:** [youtube.com/watch?v=9Hp2bn3SaL0](https://www.youtube.com/watch?v=9Hp2bn3SaL0)

## Quick start

**1. Clone this repo**

```bash
git clone https://github.com/Head-inthe-Cloud/slugtrails-depthpro2-session-mesh.git
cd slugtrails-depthpro2-session-mesh
```

**2. Create the Python environment**

```bash
conda env create -f environment.yml
conda activate slugtrails-dp2-mesh
```

**3. Point the pipeline at your machine**

Copy the example config and edit paths (dataset root, Depth Pro 2 checkout, SAM 3 checkout):

```bash
cp config.example.yaml config.yaml
```

**4. Install Depth Pro 2**

Apple’s upstream repo uses `uv` for dependencies. The first prediction run downloads weights under their model license.

```bash
git clone https://github.com/apple-aiml-research/ml-depth-pro-2.git ~/third_party/ml-depth-pro-2
cd ~/third_party/ml-depth-pro-2 && uv sync
cd -
```

**5. Install SAM 3**

Clone Meta’s repo, install in your environment, and download the image checkpoint from Hugging Face per the [SAM License](https://github.com/facebookresearch/sam3).

```bash
git clone https://github.com/facebookresearch/sam3.git ~/third_party/sam3
pip install -e ~/third_party/sam3
```

**6. Download a SlugTrails scene**

The [SlugTrails 1.0 dataset](https://huggingface.co/datasets/slugtrails-1.0) (CC BY 4.0) holds recordings under `recordings/<scene_id>/`.

```bash
huggingface-cli download slugtrails-1.0 --repo-type dataset --local-dir ~/data/slugtrails-1.0
```

Set `slugtrails_data_root` in `config.yaml` to that folder and pick a scene, e.g. `scene_id: BE_1_0`.

**7. Make scripts executable**

```bash
chmod +x scripts/*.sh
```

**8. Run the full pipeline**

One command prepares clips if needed, estimates depth, removes people from depth maps, fuses views, and exports a cleaned mesh:

```bash
./scripts/run_scene.sh BE_1_0
```

When it finishes, the last line prints the path to the **final mesh** (`MESH=...` under your `workspace/` tree).

Optional: run preparation only (`./scripts/prep_scene.sh`) to build clip lists and keyframe images before depth.

More detail: [docs/pipeline.md](docs/pipeline.md), [docs/PREREQUISITES.md](docs/PREREQUISITES.md).

## Pipeline (what each step does)

1. **Prepare clips and keyframes** — Split a recording into short clips (walking video plus wide panorama segments) and export RGB frames with camera poses and intrinsics.
2. **Depth Pro 2** — Predict a metric depth map for every keyframe.
3. **SAM 3 person masks** — Detect people in each RGB frame so they can be excluded from geometry.
4. **Filter depth** — Zero out depth where people appear (with a small safety margin) so the mesh is not built from moving bodies.
5. **Fuse views (TSDF)** — Merge all filtered depth maps into one volumetric model, then extract a surface mesh (integration capped at 5 m for stability).
6. **Clean the mesh** — Remove small disconnected floater islands so the result is easier to use downstream.

| Stage | Main script |
|-------|----------------|
| Clips + keyframes | `scripts/prep_scene.sh` |
| Depth | `reconstruction/run_depth_pro2_chunk_clouds.py` |
| Person masks | `reconstruction/sam3_text_masks.py` |
| Depth without people | `reconstruction/filter_depth_human_masks.py` |
| Multi-view fusion | `reconstruction/fuse_session_mv_consensus.py` |
| Mesh cleanup | `reconstruction/session_mesh_cc_sweep.py` |

## Configuration

Paths and interpreters are read from `config.yaml` via `scripts/load_config.sh`:

| Variable | Meaning |
|----------|---------|
| `SLUGTRAILS_DATA_ROOT` | Root of the Hugging Face SlugTrails package |
| `DEPTH_PRO2_ROOT` | Local clone of Apple `ml-depth-pro-2` |
| `SAM3_ROOT` | Local clone of Meta SAM 3 |
| `VALID_MASK_PATH` | Aria fisheye valid disk mask (default: `assets/valid_mask.png`) |
| `T_DEVICE_CAMERA_PATH` | Device-to-RGB extrinsic (default bundled asset) |

## Note on Depth Pro 2 integration

If you previously used a private helper script on a cloud machine, this repo ships an **open-source replacement** that calls Apple’s `depth-pro-2 predict --save-npz`. Output layout matches flat per-keyframe `{clip}/{stem}_depth.npy` files. If behavior differs from your old setup, compare logs and open an issue.

## Citations

Please cite the methods and data you use:

- **Depth Pro 2:** Bochkanov, Hansen, Reizenstein, Balla, Zheng, & Szeliski, *Depth Pro 2*, arXiv:2611.26603, 2025. [https://arxiv.org/abs/2611.26603](https://arxiv.org/abs/2611.26603)
- **SAM 3:** Meta AI, Segment Anything Model 3. [https://github.com/facebookresearch/sam3](https://github.com/facebookresearch/sam3) (see repository for the paper and license)
- **SlugTrails:** Cheng & Manduchi, *SlugTrails: A Wearable Egocentric SLAM Dataset for Indoor Human Navigation*, arXiv:2609.19876, 2025; dataset [slugtrails-1.0](https://huggingface.co/datasets/slugtrails-1.0) (CC BY 4.0). [https://arxiv.org/abs/2609.19876](https://arxiv.org/abs/2609.19876)

## License

MIT for code in this repository. See [NOTICE](NOTICE) and [THIRD_PARTY.md](THIRD_PARTY.md) for upstream terms (model weights, SlugTrails data, SAM license).
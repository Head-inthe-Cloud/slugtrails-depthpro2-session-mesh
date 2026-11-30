# Prerequisites

## Hardware

- **GPU recommended** for Depth Pro 2 H+ and SAM 3 (NVIDIA ≥12 GB VRAM for H+, or Apple MPS with `depthpro2-s`).
- **Disk:** ~50 GB free for one SlugTrails scene, DP2 weights, and SAM3 checkpoint (excluding mesh outputs).

## Software

| Item | Notes |
|------|--------|
| conda/mamba | `environment.yml` creates `slugtrails-dp2-mesh` |
| [uv](https://github.com/astral-sh/uv) | Required by Apple Depth Pro 2 upstream |
| git + git-lfs | SlugTrails HF package uses LFS for videos |

## Bring your own (not in this repo)

1. **SlugTrails data** — [Hugging Face `slugtrails-1.0`](https://huggingface.co/datasets/slugtrails-1.0) (CC BY 4.0).
2. **Depth Pro 2** — clone [apple-aiml-research/ml-depth-pro-2](https://github.com/apple-aiml-research/ml-depth-pro-2); accept [LICENSE_MODEL](https://github.com/apple-aiml-research/ml-depth-pro-2/blob/main/LICENSE_MODEL) when weights download.
3. **SAM 3** — clone [facebookresearch/sam3](https://github.com/facebookresearch/sam3); install in a env with PyTorch; download HF weights per SAM License.

## Legal

This repository is **MIT** for its scripts and documentation. Running the default pipeline still binds you to upstream terms for weights and SlugTrails data. Depth Pro 2 **H+ weights are research/non-commercial** per Apple. SAM 3 uses the custom SAM License (not OSI open source). See `THIRD_PARTY.md`.
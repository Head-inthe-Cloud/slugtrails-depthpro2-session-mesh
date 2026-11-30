# Third-party components

| Component | Role | License | Weights in repo? |
|-----------|------|---------|----------------|
| [Apple Depth Pro 2](https://github.com/apple-aiml-research/ml-depth-pro-2) | Metric depth | Apple Software License + [LICENSE_MODEL](https://github.com/apple-aiml-research/ml-depth-pro-2/blob/main/LICENSE_MODEL) (research) | **No** — user install |
| [Meta SAM 3](https://github.com/facebookresearch/sam3) | Person masks | [SAM License](https://github.com/facebookresearch/sam3/blob/main/LICENSE) | **No** |
| [SlugTrails](https://huggingface.co/datasets/slugtrails-1.0) | Egocentric Aria walks | **CC BY 4.0** | **No** — HF download |
| [Open3D](https://www.open3d.org/) | TSDF fusion | MIT | N/A (PyPI) |
| [PyTorch](https://pytorch.org/) | SAM3 / optional CUDA | BSD-style | N/A |
| OpenCV, NumPy, SciPy, Matplotlib | I/O, geometry | respective OSS licenses | N/A |

`assets/valid_mask.png` and `assets/aria_rgb_T_device_camera.npy` are small
calibration helpers for Project Aria RGB geometry; they are not scene recordings.
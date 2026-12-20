# InfoLoD

**InfoLoD: Training-Data-Free Hierarchical 3D Gaussian Splatting via Fisher-Guided View Synthesis**

Zhenyu Xia, Pengcheng Han, Lin Chen, Shuhui Bu

This repository is the official implementation of InfoLoD. Starting from a pre-trained 3D Gaussian Splatting (3DGS) model — without any original training images — InfoLoD builds a hierarchical LoD representation with Fisher-guided pseudo viewpoints and renders it with budget-aware out-of-core streaming.

## Pipeline

The code is organized around the three stages of the paper:

1. **Stage 1 — Fisher-guided virtual view generation**
   `scripts/generate_views.py` samples pseudo viewpoints on a collision mesh, scores candidate views by the Fisher Information Matrix (`infolod/fisher.py`), and writes `camera_poses_bfs.txt`.
2. **Stage 2 — LoD hierarchy construction**
   `scripts/build_lod.py` partitions the scene into spatial cells, downsamples Gaussians per cell (`infolod/`), and distills each LoD level from the pre-trained teacher using the generated views.
3. **Stage 3 — Budget-aware streaming rendering**
   `scripts/render_lod.py` manages GPU chunks with a spatio-temporal working set and adaptive LoD selection under a VRAM budget (`infolod/render_manager.py`, `memory_pool.py`, `spatial_partition.py`).

## Repository layout

```text
.
├── infolod/                    # Core Python package (spatial partition, memory pool, Fisher, etc.)
├── scripts/
│   ├── extract_collision_mesh.py  # Build collision proxy mesh from a 3DGS PLY
│   ├── generate_views.py          # Stage 1: Fisher-guided virtual views
│   ├── build_lod.py               # Stage 2: hierarchical LoD construction
│   ├── render_lod.py              # Stage 3: adaptive streaming rendering
│   └── visualize_cameras.py       # Optional camera pose visualization
├── configs/                    # Scene configs and per-scene LoD parameters
├── gaussian_renderer/          # Rendering entry point (based on 3DGS)
├── scene/                      # Scene and Gaussian model utilities (based on 3DGS)
├── utils/                      # Common utilities (based on 3DGS)
├── submodules/                 # CUDA extensions: diff-gaussian-rasterization, simple-knn, fused-ssim
├── docs/                       # Chinese technical documentation
├── environment.yml
└── README.md
```

## Installation

We recommend a recent NVIDIA GPU with CUDA support. The environment was developed with PyTorch 1.12 and CUDA 11.6. Compiling the CUDA extensions in `submodules/` requires a CUDA toolkit (`nvcc`) compatible with your GPU.

```bash
conda env create -f environment.yml
conda activate infolod
```

If the CUDA extensions were not installed by the command above:

```bash
pip install -e submodules/diff-gaussian-rasterization
pip install -e submodules/simple-knn
pip install -e submodules/fused-ssim
```

If your CUDA / PyTorch versions differ, adjust `environment.yml` and rebuild the extensions accordingly.

## Data and model layout

InfoLoD does not redistribute datasets or pre-trained models. The experiments in the paper use MatrixCity, the Building and Rubble scenes from the Mega-NeRF benchmark, and the NWPU campus dataset. Please obtain them from their original sources and respect their licenses.

A scene directory is expected to look like:

```text
output/<scene>/
├── config.yaml                       # Copy of configs/<scene>.yaml (with scene_dirpath set)
├── point_cloud.ply                   # Pre-trained teacher 3DGS model
└── point_cloud_collision_mesh.obj    # Generated in Step 1
```

The pre-trained 3DGS model can be produced by any standard 3DGS training pipeline. `config.yaml` describes the scene (paths, background, image scale, etc.) and is read by `scripts/build_lod.py` and `scripts/render_lod.py`.

Example setup for Rubble:

```bash
mkdir -p output/rubble
cp configs/rubble.yaml output/rubble/config.yaml
# Copy your pre-trained point_cloud.ply to output/rubble/point_cloud.ply
# Put the COLMAP scene at the path specified by scene_dirpath in config.yaml
```

## Usage

Run all commands from the repository root.

### Step 1 — Build the collision proxy mesh

```bash
python scripts/extract_collision_mesh.py \
  --ply_file output/rubble/point_cloud.ply \
  --mesh_file output/rubble/point_cloud_collision_mesh.obj
```

### Step 2 — Stage 1: Fisher-guided virtual view generation

```bash
python scripts/generate_views.py \
  --ply_file output/rubble/point_cloud.ply \
  --mesh_file output/rubble/point_cloud_collision_mesh.obj \
  --output_dir output/rubble/ \
  --low_h -1.5 --high_h -3.0 \
  --low_iter 400 --high_iter 200 \
  --increase_radius 15
```

The resulting poses are saved to `output/rubble/camera_poses_bfs.txt`.

### Step 3 — Stage 2: LoD hierarchy construction

```bash
python scripts/build_lod.py -o output/rubble/ \
  --cell_size_x 0.5 --cell_size_y 0.5 --cell_size_z 0.5 \
  --render_sh_degree 3 \
  --camera_poses_type bfs
```

LoD assets and intermediate results are written to `output/rubble/lod_data/`.

### Step 4 — Stage 3: budget-aware streaming rendering

```bash
python scripts/render_lod.py -o output/rubble/ \
  --cell_size_x 0.5 --cell_size_y 0.5 --cell_size_z 0.5 \
  --render_sh_degree 3 \
  --use_adaptive
```

Rendered images are written under `output/rubble/render/`. Remove `--use_adaptive` to render with the single-LoD path, or use `--use_multilod` for dual-LoD rendering.

The streaming VRAM budget is configured in `infolod/config.py` (`VRAM_BUDGET_MB`).

### Optional — Visualize camera poses

```bash
python scripts/visualize_cameras.py \
  --poses_file output/rubble/camera_poses_bfs.txt \
  --mesh_file output/rubble/point_cloud_collision_mesh.obj
```

## Scene parameters

Reference parameters for the four scenes in the paper are listed in `configs/lod_params.yaml`:

| Scene | low_h | high_h | low_iter | high_iter | increase_radius | cell_size (x, y, z) |
|---|---|---|---|---|---|---|
| Rubble | -1.5 | -3.0 | 400 | 200 | 15 | 0.5, 0.5, 0.5 |
| Building | -1.5 | -3.0 | 400 | 250 | 15 | 0.5, 0.5, 0.5 |
| MatrixCity | 1.0 | 2.0 | 2000 | 2000 | 20 | 0.5, 0.5, 0.5 |
| NWPU | -1.5 | -3.0 | 200 | 100 | 5 | 0.5, 0.5, 4.0 |

The `configs/<scene>.yaml` files contain the corresponding scene configuration templates. Update `scene_dirpath` to point to your local dataset before running Stage 3.

## Documentation

Chinese technical documents from the development of the method are kept under `docs/`:

- `docs/LOD_SELECTOR_TECHNICAL_DOC.md` — adaptive multi-level LoD selection
- `docs/STRATIFIED_CAMERA_GENERATION_DOC.md` — stratified virtual camera generation
- `docs/generate_stratified_cameras_详细技术文档.md` — camera generation details
- `docs/view_select.md` — view selection notes
- `docs/更新记录.txt` — development changelog

## Citation

If you find this work useful, please cite:

```bibtex
@article{xia2026infolod,
  title={InfoLoD: Training-Data-Free Hierarchical 3D Gaussian Splatting via Fisher-Guided View Synthesis},
  author={Xia, Zhenyu and Han, Pengcheng and Chen, Lin and Bu, Shuhui},
  journal={arXiv preprint},
  year={2026}
}
```

## Acknowledgements

This codebase builds on [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting) and related large-scene Gaussian rendering projects. The CUDA extensions under `submodules/` are third-party components and retain their original licenses (see `submodules/*/LICENSE*`). Please follow the corresponding licenses when using this repository.

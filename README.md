# InfoLoD

**InfoLoD: Training-Data-Free Hierarchical 3D Gaussian Splatting via Fisher-Guided View Synthesis**

Zhenyu Xia, Pengcheng Han, Lin Chen, Shuhui Bu

*IEEE Transactions on Visualization and Computer Graphics (TVCG), vol. 32, no. 12, pp. 9904–9917, 2026* · [DOI: 10.1109/TVCG.2026.3725300](https://doi.org/10.1109/TVCG.2026.3725300)

![InfoLoD overview](assets/images/teaser.png)

This repository is the official implementation of InfoLoD. Starting from a pre-trained 3D Gaussian Splatting (3DGS) model — without any original training images — InfoLoD builds a hierarchical LoD representation with Fisher-guided pseudo viewpoints and renders it with budget-aware out-of-core streaming.

## Pipeline

![InfoLoD pipeline](assets/images/pipeline.png)

The code is organized around the three stages of the paper:

1. **Stage 1 — Fisher-guided virtual view generation**
   `scripts/generate_views.py` samples pseudo viewpoints on a collision mesh, scores candidate views by the Fisher Information Matrix (`infolod/fisher.py`), and writes `camera_poses_bfs.txt`.
2. **Stage 2 — LoD hierarchy construction**
   `scripts/build_lod.py` partitions the scene into spatial cells, downsamples Gaussians per cell (`infolod/`), and distills each LoD level from the pre-trained teacher using the generated views.
3. **Stage 3 — Budget-aware streaming rendering**
   `scripts/render_lod.py` manages GPU chunks with a spatio-temporal working set and adaptive LoD selection under a VRAM budget (`infolod/render_manager.py`, `memory_pool.py`, `spatial_partition.py`).

![Fisher-guided data-free distillation](assets/images/fisher_guided_views.png)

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
├── assets/images/              # Figures used in this README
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
# Ubuntu / Debian: GLM headers are required by the CUDA rasterizer
sudo apt-get install libglm-dev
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

Use a standard degree-3 3DGS teacher PLY with XYZ, opacity, scale, rotation, three `f_dc_*` and 45 `f_rest_*` fields. The teacher loader requires these fields even when rendering at a lower SH degree. `config.yaml` describes the scene (paths, background, image scale, etc.) and is read by `scripts/build_lod.py` and `scripts/render_lod.py`.

Example setup for Rubble:

```bash
mkdir -p output/rubble
cp configs/rubble.yaml output/rubble/config.yaml
# Copy your pre-trained point_cloud.ply to output/rubble/point_cloud.ply
# Put the COLMAP scene at the path specified by scene_dirpath in config.yaml
```

Steps 1–3 do not need the original training images. Step 4 uses the COLMAP camera records and reads the matching images from disk. For the Rubble config, provide the following under `data/rubble/train/`:

- `sparse/0/cameras.bin` and `sparse/0/images.bin` with undistorted PINHOLE or SIMPLE_PINHOLE cameras, or the PINHOLE text equivalents.
- `images/` with paths matching the COLMAP image names.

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
  --increase_radius 15 \
  --up_axis=-z
```

The resulting poses are saved to `output/rubble/camera_poses_bfs.txt`.

### Camera up direction and ground plane (`--up_axis`)

`scripts/generate_views.py` fits the main ground plane of the collision mesh with RANSAC and uses its normal as the vertical axis (`up_vec`), so camera height and viewing direction are perpendicular to the scene ground plane rather than assuming the ground is exactly parallel to the world XY plane. The fitted normal is then oriented by `--up_axis`:

- `--up_axis=-z`: choose the normal pointing toward -Z (Z-down; camera sits on the -Z side and looks toward +Z). Used by Rubble, Building and NWPU.
- `--up_axis +z`: choose the normal pointing toward +Z (Z-up; camera sits on the +Z side and looks toward -Z). Used by MatrixCity.

These are the conventions of the scenes used in the paper, but a COLMAP-derived scene may have a different Z direction depending on how it was aligned. Always check the actual scene coordinates; do **not** infer the up direction from the average face-normal sign of the collision mesh (mesh normals depend on reconstruction/triangulation and are unrelated to the world axis convention). The default is `-z`; pass `+z` for Z-up scenes such as MatrixCity. If you prefer using the raw coordinate axis without plane fitting, pass `--no_ground_plane_fit`.

### Step 3 — Stage 2: LoD hierarchy construction

```bash
python scripts/build_lod.py -o output/rubble/ \
  --cell_size_x 0.5 --cell_size_y 0.5 --cell_size_z 0.5 \
  --render_sh_degree 3 \
  --camera_poses_type bfs
```

The builder writes optimized PLYs and build metadata under `output/rubble/lod_data/`. It creates LOD1 and, for larger scenes, LOD2. The default is 5,000 distillation iterations per level. Set `lod_iterations` in the scene config for short test runs.

The builder checks input file sizes and modification times, camera type, grid dimensions and SH degree before reusing optimized PLYs. If inputs change or metadata is missing, use a new scene directory or pass `--rebuild` to **replace the generated LoD PLYs**. Keep the teacher and camera poses in the scene directory.

### Step 4 — Stage 3: budget-aware streaming rendering

```bash
python scripts/render_lod.py -o output/rubble/ \
  --cell_size_x 0.5 --cell_size_y 0.5 --cell_size_z 0.5 \
  --render_sh_degree 3 \
  --use_adaptive
```

Rendered images are written under `output/rubble/render/`. Remove `--use_adaptive` to render with the single-LoD path, or use `--use_multilod` for dual-LoD rendering.

Both commands use `output/rubble/cache/` by default. Use `--cache_dir PATH` to select another directory. The renderer rebuilds missing partitions from the PLYs and reports which levels it loaded. Use only trusted local cache files because they are serialized with Python pickle. Keep cell sizes consistent across construction and rendering.

Adaptive rendering saves images by default. Disk writes can affect throughput measurements.

The streaming VRAM budget is configured in `infolod/config.py` (`VRAM_BUDGET_MB`).

### Spherical harmonics degree

`--render_sh_degree` controls the order of spherical harmonics (SH) used during LoD construction and rendering. The code supports degree `0` to `3`:

- Default CLI value: `0` (DC component only, lowest memory usage). This also matches `DEFAULT_RENDER_SH_DEGREE = 0` in `infolod/config.py`.
- Paper setting: `3` (full 3rd-order SH, 16 coefficients in total: 1 DC + 15 higher-order coefficients).
- Maximum supported degree: `3` (`MAX_SH_DEGREE = 3`).

The paper experiments use degree 3, so pass `--render_sh_degree 3` explicitly to both Stage 2 and Stage 3 (also recorded as `render_sh_degree: 3` in `configs/lod_params.yaml`):

```bash
python scripts/build_lod.py -o output/rubble/ --render_sh_degree 3 ...
python scripts/render_lod.py -o output/rubble/ --render_sh_degree 3 --use_adaptive ...
```

Without this argument, rendering falls back to degree 0 and uses only the SH DC term (lower VRAM, different appearance). The fallback `getattr(cfg, 'render_sh_degree', 3)` inside some rendering functions is never used by the CLI entry points, because the CLI always sets `cfg.render_sh_degree = args.render_sh_degree`.

### Optional — Visualize camera poses

```bash
python scripts/visualize_cameras.py \
  --poses_file output/rubble/camera_poses_bfs.txt \
  --mesh_file output/rubble/point_cloud_collision_mesh.obj
```

## GPU smoke test

Run `python tests/smoke_gpu.py` in the installed environment from the repository root. It creates a temporary synthetic scene, extracts a collision mesh, generates views, distills two LoD levels for two iterations each, checks reuse, and exercises adaptive, dual and single rendering. The test checks pipeline operation and image output. It does not measure paper quality or performance.

## Scene parameters

Reference parameters for the four scenes in the paper are listed in `configs/lod_params.yaml`:

| Scene | low_h | high_h | low_iter | high_iter | increase_radius | cell_size (x, y, z) | up_axis |
|---|---|---|---|---|---|---|---|
| Rubble | -1.5 | -3.0 | 400 | 200 | 15 | 0.5, 0.5, 0.5 | `-z` |
| Building | -1.5 | -3.0 | 400 | 250 | 15 | 0.5, 0.5, 0.5 | `-z` |
| MatrixCity | 1.0 | 2.0 | 2000 | 2000 | 20 | 0.5, 0.5, 0.5 | `+z` |
| NWPU | -1.5 | -3.0 | 200 | 100 | 5 | 0.5, 0.5, 4.0 | `-z` |

> **Note:** These values are reference settings from the processed scenes used in the paper. A COLMAP reconstruction may have a different world scale and even a different sign of the Z axis depending on how it was aligned. In particular, `low_h`, `high_h`, `cell_size`, `increase_radius`, and `up_axis` are tied to the actual scene scale and coordinate convention. Camera heights are measured along the ground-plane normal fitted from the collision mesh, so `low_h`, `high_h`, and `cell_size` should be consistent with the actual scene scale (check the point-cloud bounds). Treat `configs/lod_params.yaml` as a starting point and adjust the values for your own scene.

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
@ARTICLE{11659125,
  author={Xia, Zhenyu and Han, Pengcheng and Chen, Lin and Bu, Shuhui},
  journal={IEEE Transactions on Visualization and Computer Graphics},
  title={InfoLoD: Training-Data-Free Hierarchical 3D Gaussian Splatting via Fisher-Guided View Synthesis},
  year={2026},
  volume={32},
  number={12},
  pages={9904-9917},
  keywords={Rendering (computer graphics);Visualization;Memory;Modeling;Cameras;Graphics processing units;Training;Optimization;Timing;PSNR;3D Gaussian Splatting;Level-of-Detail;data-free distillation;Fisher information;budget-aware rendering},
  doi={10.1109/TVCG.2026.3725300}
}
```

## Acknowledgements

This codebase builds on [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting) and related large-scene Gaussian rendering projects. The CUDA extensions under `submodules/` are third-party components and retain their original licenses (see `submodules/*/LICENSE*`). Please follow the corresponding licenses when using this repository.

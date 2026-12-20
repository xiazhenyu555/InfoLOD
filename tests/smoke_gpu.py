"""Run from the repository root with python tests/smoke_gpu.py."""
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image
from plyfile import PlyData, PlyElement
import yaml


def run(script, root, *flags):
    subprocess.run([sys.executable, f"scripts/{script}.py", "-o", str(root),
                    "--render_sh_degree", "3", "--cell_size_z", "0.5", *flags], check=True)


def smoke(root):
    config = yaml.safe_load(Path("configs/rubble.yaml").read_text())
    config.update(scene_dirpath=str(root), image_scale=1.0, lod_iterations=2)
    (root / "config.yaml").write_text(yaml.safe_dump(config))
    sparse = root / "sparse/0"
    sparse.mkdir(parents=True)
    (sparse / "cameras.txt").write_text("1 PINHOLE 128 128 100 100 64 64\n")
    (sparse / "images.txt").write_text("1 1 0 0 0 0 0 0 1 view.png\n\n")
    (root / "images").mkdir()
    Image.new("RGB", (128, 128), "gray").save(root / "images/view.png")

    fields = ["x", "y", "z", "opacity"]
    for prefix, count in [("f_dc", 3), ("f_rest", 45), ("scale", 3), ("rot", 4)]:
        fields.extend(f"{prefix}_{i}" for i in range(count))
    points = np.zeros(1024, dtype=[(name, "f4") for name in fields])
    points["x"], points["y"] = np.random.default_rng(42).uniform(-1.5, 1.5, (2, len(points)))
    points["z"] = np.random.default_rng(43).uniform(3.95, 4.05, len(points))
    points["rot_0"], points["opacity"] = 1, 0.5
    for i in range(3):
        points[f"scale_{i}"] = -3.5
    PlyData([PlyElement.describe(points, "vertex")]).write(str(root / "point_cloud.ply"))
    inputs = ["--ply_file", str(root / "point_cloud.ply"),
              "--mesh_file", str(root / "point_cloud_collision_mesh.obj")]
    subprocess.run([sys.executable, "scripts/extract_collision_mesh.py", *inputs], check=True)
    subprocess.run([sys.executable, "scripts/generate_views.py", *inputs, "--output_dir", str(root),
                    "--low_iter", "1", "--high_iter", "1", "--up_axis=-z",
                    "--image_width", "128", "--image_height", "128"], check=True)
    run("build_lod", root)
    assert len(list((root / "cache").glob("*.pkl"))) == 3
    optimized = root / "lod_data/optimized_lod2.ply"
    stamp = optimized.stat().st_mtime_ns
    run("build_lod", root)
    assert optimized.stat().st_mtime_ns == stamp
    run("render_lod", root, "--use_adaptive")
    output = root / "render/train/rendered"
    assert np.asarray(Image.open(output / "view.png")).max() > 0
    run("render_lod", root, "--use_multilod", "--cache_dir", str(root / "cold"))
    assert len(list((root / "cold").glob("*.pkl"))) == 2
    for level in ("lod0", "lod1"):
        assert (output / level / "view.png").is_file()
    (output / "view.png").unlink()
    run("render_lod", root)
    assert (output / "view.png").is_file()


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as directory:
        smoke(Path(directory))

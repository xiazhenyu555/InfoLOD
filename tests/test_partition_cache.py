"""Dependency-free tests for cache invalidation and cross-level chunk lookup."""
import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

# Avoid importing infolod.__init__, which initializes CUDA dependencies.
spec = importlib.util.spec_from_file_location(
    "partition_cache", Path(__file__).resolve().parents[1] / "infolod/partition_cache.py"
)
cache = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cache)


class Grid:
    bucket_stride = 8
    cell_size = (0.5, 0.5, 0.5)
    point_data = None

    def __init__(self, shift=0):
        self.chunks_meta = {0: {"grid_origin_shift": (shift, 0, 0),
                                "world_origin": (0, 0, 0), "cell_size": self.cell_size}}
        self.cpu_tensors = {}
        self.bucket_members = {}
        self.id_mappings = ({0: (0, 0, 0), 1: (1, 0, 0)}, {(0, 0, 0): 0, (1, 0, 0): 1})
        self.chunks_meta[1] = self.chunks_meta[0]

    def load_ply(self, source, max_sh_degree):
        self.point_data = Path(source).read_bytes()

    def setup_spatial_partition(self, origin):
        self.cpu_tensors[0] = self.point_data

    def set_partition_data(self, **data):
        self.cpu_tensors = data["cpu_tensors"]


class CacheTest(unittest.TestCase):
    def test_shifted_grid_and_fallback(self):
        systems = dict(lod0=Grid(), lod1=Grid(1), lod2=Grid(2))
        self.assertEqual(cache.match_chunk(systems, 1, 2), (1, 0))
        self.assertEqual(cache.match_chunk(systems, 0, 2), (0, 0))
        systems["lod2"] = Grid()
        self.assertEqual(cache.match_chunk(systems, 1, 2), (2, 1))

    def test_cache(self):
        with TemporaryDirectory() as directory:
            source = Path(directory) / "teacher.ply"
            source.write_bytes(b"teacher")
            cache.partition(Grid(), source, directory, 3)
            restored = Grid()
            cache.partition(restored, source, directory, 3)
            self.assertIsNone(restored.point_data)
            self.assertEqual(restored.cpu_tensors[0], b"teacher")
            next(source.parent.glob("*.pkl")).write_bytes(b"")
            cache.partition(Grid(), source, directory, 3)
            source.write_bytes(b"new teacher")
            changed = Grid()
            cache.partition(changed, source, directory, 3)
            self.assertEqual(changed.cpu_tensors[0], b"new teacher")
            cache.partition(Grid(), source, directory, 0)
            self.assertEqual(len(list(source.parent.glob("*.pkl"))), 2)

    def test_interrupted_write(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "model.ply"
            path.write_bytes(b"original")
            with self.assertRaises(OSError):
                with cache.atomic_output(path) as tmp:
                    tmp.write_bytes(b"incomplete")
                    raise OSError("interrupted")
            self.assertEqual(path.read_bytes(), b"original")


if __name__ == "__main__":
    unittest.main()

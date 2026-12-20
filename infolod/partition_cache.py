"""Partition storage shared by construction and rendering. Only use trusted local caches."""
import hashlib
import json
import os
from pathlib import Path
import pickle
import tempfile
from contextlib import contextmanager


@contextmanager
def atomic_output(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=path.suffix, delete=False) as f:
        tmp = Path(f.name)
    try:
        yield tmp
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def file_stamp(path):
    stat = Path(path).stat()
    return [stat.st_size, stat.st_mtime_ns]


def partition(system, source, cache_dir, degree, origin=None):
    """Load or build one grid. All levels use the teacher's cell dimensions and origin."""
    source = Path(source)
    settings = [2, str(source.resolve()), system.cell_size, system.bucket_stride, degree, origin]
    key = hashlib.sha256(json.dumps(settings).encode()).hexdigest()
    path = Path(cache_dir) / (key + '.pkl')
    stamp = file_stamp(source)
    if path.exists():
        try:
            with path.open('rb') as f:
                data = pickle.load(f)
            if data['source'] == stamp:
                system.set_partition_data(**data['partition'])
                print(f'Loaded {source.name} partition from {path}')
                return
        except (OSError, EOFError, pickle.UnpicklingError, KeyError, TypeError, ValueError) as exc:
            print(f'Rebuilding unreadable cache {path}: {exc}')

    if system.point_data is None:
        system.load_ply(str(source), max_sh_degree=3)
    system.setup_spatial_partition(origin=origin)
    meta = next(iter(system.chunks_meta.values()))
    fields = ('chunks_meta', 'cpu_tensors', 'bucket_members', 'id_mappings')
    grid = {field: getattr(system, field) for field in fields}
    grid.update(world_origin=meta['world_origin'], cell_size=meta['cell_size'])
    with atomic_output(path) as tmp, tmp.open('wb') as f:
        pickle.dump(dict(source=stamp, partition=grid), f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f'Saved {source.name} partition to {path}')


def match_chunk(systems, chunk_id, level):
    """Each partition shifts its Morton coordinates by its own minimum grid index."""
    base = systems['lod0']
    if level:
        index = base.id_mappings[0][chunk_id]
        shift = base.chunks_meta[chunk_id]['grid_origin_shift']
        while level:
            target = systems[f'lod{level}']
            offset = next(iter(target.chunks_meta.values()))['grid_origin_shift']
            grid = tuple(i + s - o for i, s, o in zip(index, shift, offset))
            local_id = target.id_mappings[1].get(grid)
            if local_id is not None:
                return level, local_id
            level -= 1
    return 0, chunk_id

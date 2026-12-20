"""
Morton编码工具模块：提供3D Morton编码和解码功能
"""
from typing import Tuple, Set


def _part1by2(n: int) -> int:
    """Morton编码的辅助函数：将32位整数的低21位分散到3D空间"""
    n &= 0x1fffff
    n = (n | (n << 32)) & 0x1f00000000ffff
    n = (n | (n << 16)) & 0x1f0000ff0000ff
    n = (n | (n << 8))  & 0x100f00f00f00f00f
    n = (n | (n << 4))  & 0x10c30c30c30c30c3
    n = (n | (n << 2))  & 0x1249249249249249
    return n


def _compact1by2(x: int) -> int:
    """Morton解码的辅助函数：将分散的位重新组合"""
    x &= 0x1249249249249249
    x = (x ^ (x >> 2)) & 0x10c30c30c30c30c3
    x = (x ^ (x >> 4)) & 0x100f00f00f00f00f
    x = (x ^ (x >> 8)) & 0x1f0000ff0000ff
    x = (x ^ (x >> 16)) & 0x1f00000000ffff
    x = (x ^ (x >> 32)) & 0x1fffff
    return x


def morton3_encode(x: int, y: int, z: int) -> int:
    """3D Morton编码：将3D坐标编码为单个整数"""
    return _part1by2(x) | (_part1by2(y) << 1) | (_part1by2(z) << 2)


def morton3_decode(code: int) -> Tuple[int, int, int]:
    """3D Morton解码：将Morton码解码为3D坐标"""
    x = _compact1by2(code >> 0)
    y = _compact1by2(code >> 1)
    z = _compact1by2(code >> 2)
    return int(x), int(y), int(z)


def get_neighbor_buckets(bucket_id: int, kind: int = 6) -> Set[int]:
    """
    获取邻居桶的ID集合
    
    Args:
        bucket_id: 当前桶的Morton编码ID
        kind: 邻域类型 (6: 面邻接, 18: 面+边邻接, 26: 面+边+顶点邻接)
    
    Returns:
        包含邻居桶ID的集合
    """
    bx, by, bz = morton3_decode(bucket_id)
    
    if kind == 6:
        # 6邻域：仅面邻接
        offsets = [(1,0,0), (-1,0,0), (0,1,0), (0,-1,0), (0,0,1), (0,0,-1)]
    elif kind == 18:
        # 18邻域：面邻接 + 边邻接
        offsets = []
        for dx in [-1, 0, 1]:
            for dy in [-1, 0, 1]:
                for dz in [-1, 0, 1]:
                    if (dx, dy, dz) != (0, 0, 0) and (abs(dx) + abs(dy) + abs(dz) in (1, 2)):
                        offsets.append((dx, dy, dz))
    else:  # 26邻域：所有邻接
        offsets = [
            (dx, dy, dz) 
            for dx in [-1, 0, 1] 
            for dy in [-1, 0, 1] 
            for dz in [-1, 0, 1]
            if (dx, dy, dz) != (0, 0, 0)
        ]
    
    # 包含自己和所有邻居
    neighbors = {morton3_encode(bx, by, bz)}
    for dx, dy, dz in offsets:
        neighbors.add(morton3_encode(bx + dx, by + dy, bz + dz))
    
    return neighbors

"""
空间分区模块：负责将3D高斯点云分割为空间块
"""
import torch
import numpy as np
from collections import defaultdict
from typing import Dict, Tuple, Optional, Callable

from .morton_utils import morton3_encode
from .config import DEFAULT_CELL_SIZE, DEFAULT_BUCKET_STRIDE, DEFAULT_PACK_DTYPE


def _prepare_tensor_data(tensor: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
    """准备张量数据：转换到CPU并确保正确的数据类型"""
    return None if tensor is None else tensor.detach().cpu()


def _normalize_scale_tensor(scale_tensor: torch.Tensor) -> torch.Tensor:
    """标准化尺度张量为[N,3]形状"""
    scale_tensor = scale_tensor.to(torch.float32)
    if scale_tensor.ndim == 1:  # [N] -> [N,3]
        scale_tensor = scale_tensor.reshape(-1, 1).repeat(1, 3)
    elif scale_tensor.shape[1] == 1:  # [N,1] -> [N,3]
        scale_tensor = scale_tensor.repeat(1, 3)
    return scale_tensor


def _calculate_aabb(positions: torch.Tensor, scales: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
    """计算轴对齐包围盒（AABB）"""
    if scales is not None:
        # 使用3σ规则计算保守的AABB
        radius = 3.0 * torch.amax(scales, dim=1)  # [N]
        aabb_min = torch.min(positions - radius[:, None], dim=0).values
        aabb_max = torch.max(positions + radius[:, None], dim=0).values
    else:
        aabb_min = torch.min(positions, dim=0).values
        aabb_max = torch.max(positions, dim=0).values
    
    return aabb_min, aabb_max


def _calculate_aabb_fixed_size(
    grid_key: Tuple[int, int, int],
    world_origin: Tuple[float, float, float],
    cell_size: Tuple[float, float, float],
    grid_offset: Tuple[int, int, int]
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    计算固定尺寸的AABB包围盒（大小为cell_size）
    
    Args:
        grid_key: 网格坐标 (kx, ky, kz)
        world_origin: 世界坐标原点
        cell_size: 单元格尺寸 (sx, sy, sz)
        grid_offset: 网格偏移量 (用于将网格坐标转换回实际网格坐标)
    
    Returns:
        aabb_min, aabb_max: AABB的最小和最大坐标
    """
    kx, ky, kz = grid_key
    ox, oy, oz = world_origin
    sx, sy, sz = cell_size
    gx_offset, gy_offset, gz_offset = grid_offset
    
    # 将网格坐标转换回实际网格坐标（考虑偏移）
    actual_gx = kx + gx_offset
    actual_gy = ky + gy_offset
    actual_gz = kz + gz_offset
    
    # 计算该网格单元的世界坐标范围
    min_x = ox + actual_gx * sx
    min_y = oy + actual_gy * sy
    min_z = oz + actual_gz * sz
    
    max_x = min_x + sx
    max_y = min_y + sy
    max_z = min_z + sz
    
    aabb_min = torch.tensor([min_x, min_y, min_z], dtype=torch.float32)
    aabb_max = torch.tensor([max_x, max_y, max_z], dtype=torch.float32)
    
    return aabb_min, aabb_max


def _pack_tensor(tensor: Optional[torch.Tensor], dtype: torch.dtype, pin_memory: bool = True) -> Optional[torch.Tensor]:
    """打包张量：转换数据类型并可选地固定内存"""
    if tensor is None:
        return None
    
    tensor = tensor.to(dtype=dtype)
    return tensor.pin_memory() if pin_memory else tensor.contiguous()


def _estimate_tensor_bytes(tensor_dict: Dict[str, Optional[torch.Tensor]]) -> int:
    """估算张量字典的内存使用量（字节）"""
    total_bytes = 0
    for tensor in tensor_dict.values():
        if tensor is not None:
            total_bytes += tensor.numel() * tensor.element_size()
            # total_bytes += tensor.numel() * tensor.element_size()
    return total_bytes


class SpatialPartitioner:
    """空间分区器：将3D点云分割为规则网格块"""
    
    def __init__(
        self,
        cell_size: Tuple[float, float, float] = DEFAULT_CELL_SIZE,
        bucket_stride: int = DEFAULT_BUCKET_STRIDE,
        pack_dtype: torch.dtype = DEFAULT_PACK_DTYPE,
        pin_memory: bool = True,
        use_fixed_aabb: bool = False
    ):
        self.cell_size = cell_size
        self.bucket_stride = bucket_stride
        self.pack_dtype = pack_dtype
        self.pin_memory = pin_memory
        self.use_fixed_aabb = use_fixed_aabb  # 是否使用固定尺寸的AABB
    
    @torch.no_grad()
    def partition(
        self,
        positions: torch.Tensor,
        scales: Optional[torch.Tensor] = None,
        rotations: Optional[torch.Tensor] = None,
        features_dc: Optional[torch.Tensor] = None,
        features_rest: Optional[torch.Tensor] = None,
        opacities: Optional[torch.Tensor] = None,
        origin: Optional[Tuple[float, float, float]] = None
    ) -> Tuple[Dict[int, dict], Dict[int, dict], Dict[int, Tuple[int, int, int]], Dict[Tuple[int, int, int], int], Dict[int, list]]:
        """
        对点云进行空间分区
        
        Args:
            positions: [N,3] 点的世界坐标
            scales: [N,3] 或 [N] 高斯尺度（可选）
            rotations: [N,4] 四元数旋转（可选）
            features_dc: [N,3,1] 球面谐波DC分量（可选）
            features_rest: [N,3,K] 球面谐波其他分量（可选）
            opacities: [N,1] 不透明度（可选）
            origin: 网格原点，如果为None则自动计算
        
        Returns:
            chunks_meta: 块元数据字典
            cpu_tensors: CPU张量数据字典
            id2grid: ID到网格坐标的映射
            grid2id: 网格坐标到ID的映射
            bucket_members: 桶成员列表
        """
        N = positions.shape[0]
        pos_cpu = positions.detach().cpu().to(torch.float32)
        
        # 计算网格原点和单元尺寸
        origin, cell_dims = self._calculate_grid_params(pos_cpu, origin)
        
        # 将连续坐标转换为块网格坐标
        grid_coords = self._world_to_grid_coords(pos_cpu, origin, cell_dims)
        
        # 按网格坐标分组点 每个块里面有哪些高斯点的序号
        point_groups = self._group_points_by_grid(grid_coords, N)
        
        # 准备CPU张量数据
        tensor_data = self._prepare_tensor_data_dict(
            scales, rotations, features_dc, features_rest, opacities
        )

        # 构建每个块的数据和元数据 chunks_meta是块元数据记录了AABB盒子等 cpu_tensors是块张量数据记录了pos scale rot color opacity
         # id2grid是块ID到网格坐标的映射 grid2id
        chunks_meta, cpu_tensors, id_mappings = self._build_chunks(
            point_groups, pos_cpu, tensor_data, origin, cell_dims
        )
        
        # 构建桶成员表
        bucket_members = self._build_bucket_members(chunks_meta)
        
        return chunks_meta, cpu_tensors, id_mappings[0], id_mappings[1], bucket_members
    
    def _calculate_grid_params(
        self, 
        positions: torch.Tensor, 
        origin: Optional[Tuple[float, float, float]]
    ) -> Tuple[Tuple[float, float, float], Tuple[float, float, float]]:
        """计算网格参数"""
        if origin is None:
            xyz_min = positions.min(dim=0).values
            origin = (float(xyz_min[0]), float(xyz_min[1]), float(xyz_min[2]))
        
        cell_dims = tuple(map(float, self.cell_size))  # 稍微放大一点，防止边界问题
         # cell size稍微放大一点，防止边界问题
        return origin, cell_dims
    
    def _world_to_grid_coords(
        self, 
        positions: torch.Tensor, 
        origin: Tuple[float, float, float], 
        cell_dims: Tuple[float, float, float]
    ) -> torch.Tensor:
        """将世界坐标转换为网格坐标"""
        ox, oy, oz = origin
        sx, sy, sz = cell_dims
        
        grid = torch.floor(
            (positions - torch.tensor([ox, oy, oz])) / torch.tensor([sx, sy, sz])
        ).to(torch.int64)
        
        # 平移到非负坐标
        gx, gy, gz = grid[:, 0], grid[:, 1], grid[:, 2]
        gx_min, gy_min, gz_min = int(gx.min()), int(gy.min()), int(gz.min())
        gx -= gx_min
        gy -= gy_min
        gz -= gz_min
        
        # 检查坐标范围
        max_coord = max(int(gx.max()), int(gy.max()), int(gz.max()))
        if max_coord >= (1 << 21):
            raise ValueError(f"网格坐标过大({max_coord})，请增大cell_size或分区构建")
        
        self.grid_offset = (gx_min, gy_min, gz_min)
        return torch.stack([gx, gy, gz], dim=1)
    
    def _group_points_by_grid(self, grid_coords: torch.Tensor, N: int) -> Dict[Tuple[int, int, int], list]:
        """按网格坐标分组点"""
        groups = defaultdict(list)
        for i in range(N):
            key = (int(grid_coords[i, 0]), int(grid_coords[i, 1]), int(grid_coords[i, 2]))
            groups[key].append(i)  # 每个块里面有哪些高斯点
        return groups
    
    def _prepare_tensor_data_dict(self, scales, rotations, features_dc, features_rest, opacities) -> Dict[str, Optional[torch.Tensor]]:
        """准备张量数据字典"""
        scales_cpu = _prepare_tensor_data(scales)
        if scales_cpu is not None:
            scales_cpu = _normalize_scale_tensor(scales_cpu)
        
        return {
            "scale": scales_cpu,
            "rot": _prepare_tensor_data(rotations),
            "features_dc": _prepare_tensor_data(features_dc),
            "features_rest": _prepare_tensor_data(features_rest),
            "opacity": _prepare_tensor_data(opacities)
        }
    
    def _build_chunks(
        self, 
        point_groups: Dict[Tuple[int, int, int], list], 
        positions_cpu: torch.Tensor,
        tensor_data: Dict[str, Optional[torch.Tensor]],
        origin: Tuple[float, float, float],
        cell_dims: Tuple[float, float, float]
    ) -> Tuple[Dict[int, dict], Dict[int, dict], Tuple[Dict[int, Tuple[int, int, int]], Dict[Tuple[int, int, int], int]]]:
        """构建块数据和元数据"""
        chunks_meta = {}
        cpu_tensors = {}
        id2grid = {}
        grid2id = {}
        
        for grid_key, point_indices in point_groups.items(): # grid_key是块的网格坐标  point_indices是这个块里面有哪些高斯点的序号
            chunk_id, chunk_meta, chunk_tensors = self._build_single_chunk(
                grid_key, point_indices, positions_cpu, tensor_data, origin, cell_dims
            ) # chunk_id 是块ID Morton编码
             # chunk_meta 是块元数据
             # chunk_tensors 是块张量数据 pos scale rot color opacity
            
            chunks_meta[chunk_id] = chunk_meta
            cpu_tensors[chunk_id] = chunk_tensors
            id2grid[chunk_id] = grid_key
            grid2id[grid_key] = chunk_id
        
        return chunks_meta, cpu_tensors, (id2grid, grid2id)
    
    def _build_single_chunk(
        self,
        grid_key: Tuple[int, int, int], # 每个块
        point_indices: list, # 这个块里面有哪些高斯点的序号
        positions_cpu: torch.Tensor,
        tensor_data: Dict[str, Optional[torch.Tensor]],
        origin: Tuple[float, float, float],
        cell_dims: Tuple[float, float, float],
        expansion_factor: float = 1.0  # 扩展因子，存储1.1倍cell_size范围内的点
    ) -> Tuple[int, dict, dict]:
        """
        构建单个块的数据
        
        Args:
            expansion_factor: 扩展因子，用于包含周围的点。例如1.1表示存储1.1倍cell_size范围内的点
        """
        kx, ky, kz = grid_key
        
        if expansion_factor <= 1.0:
            idx_tensor = torch.as_tensor(point_indices, dtype=torch.long)
        else:
            # 只有真正启用扩展采样时，才对全量点云做空间筛选。
            ox, oy, oz = origin
            sx, sy, sz = cell_dims
            gx_offset, gy_offset, gz_offset = self.grid_offset

            actual_gx = kx + gx_offset
            actual_gy = ky + gy_offset
            actual_gz = kz + gz_offset

            base_min_x = ox + actual_gx * sx
            base_min_y = oy + actual_gy * sy
            base_min_z = oz + actual_gz * sz
            base_max_x = base_min_x + sx
            base_max_y = base_min_y + sy
            base_max_z = base_min_z + sz

            expand_x = (expansion_factor - 1.0) * sx / 2.0
            expand_y = (expansion_factor - 1.0) * sy / 2.0
            expand_z = (expansion_factor - 1.0) * sz / 2.0

            expanded_min_x = base_min_x - expand_x
            expanded_min_y = base_min_y - expand_y
            expanded_min_z = base_min_z - expand_z
            expanded_max_x = base_max_x + expand_x
            expanded_max_y = base_max_y + expand_y
            expanded_max_z = base_max_z + expand_z

            mask = (
                (positions_cpu[:, 0] >= expanded_min_x) & (positions_cpu[:, 0] < expanded_max_x) &
                (positions_cpu[:, 1] >= expanded_min_y) & (positions_cpu[:, 1] < expanded_max_y) &
                (positions_cpu[:, 2] >= expanded_min_z) & (positions_cpu[:, 2] < expanded_max_z)
            )

            expanded_indices = torch.where(mask)[0]
            if len(expanded_indices) == 0:
                idx_tensor = torch.as_tensor(point_indices, dtype=torch.long)
            else:
                idx_tensor = expanded_indices
        
        # 提取块内的点数据（包含扩展范围内的点）
        pos_chunk = positions_cpu.index_select(0, idx_tensor)
        
        # 构建SoA格式的张量数据
        chunk_tensors = {"pos": _pack_tensor(pos_chunk, self.pack_dtype, self.pin_memory)}
        
        for key, tensor in tensor_data.items(): # scale, rot, color, opacity
            if tensor is not None:
                chunk_tensor = tensor.index_select(0, idx_tensor).to(torch.float32)
                chunk_tensors[key] = _pack_tensor(chunk_tensor, self.pack_dtype, self.pin_memory)
            else:
                chunk_tensors[key] = None
        
        # 计算AABB
        if self.use_fixed_aabb:
            # 使用固定尺寸的AABB（等于cell_size）
            aabb_min, aabb_max = _calculate_aabb_fixed_size(
                grid_key, origin, cell_dims, self.grid_offset
            )
        else:
            # 使用动态计算的AABB（基于点位置和尺度）
            scales_chunk = chunk_tensors.get("scale")
            if scales_chunk is not None:
                scales_f32 = scales_chunk.to(torch.float32)
                aabb_min, aabb_max = _calculate_aabb(pos_chunk, scales_f32)
            else:
                aabb_min, aabb_max = _calculate_aabb(pos_chunk)
        
        # 计算Morton编码的块ID和桶ID
        chunk_id = morton3_encode(kx, ky, kz)
        bx, by, bz = kx // self.bucket_stride, ky // self.bucket_stride, kz // self.bucket_stride
        bucket_id = morton3_encode(bx, by, bz)
        
        # 估算内存使用量
        bytes_estimate = _estimate_tensor_bytes(chunk_tensors)
        
        # 构建元数据
        chunk_meta = {
            "grid": (kx, ky, kz),
            "aabb": (
                (float(aabb_min[0]), float(aabb_min[1]), float(aabb_min[2])),
                (float(aabb_max[0]), float(aabb_max[1]), float(aabb_max[2]))
            ),
            "bytes": bytes_estimate,
            "count": len(idx_tensor),  # 修改：使用实际存储的点数（包含扩展区域）
            "base_count": len(point_indices),  # 新增：原始cell内的点数
            "bucket_id": bucket_id,
            "cell_size": cell_dims,
            "grid_origin_shift": self.grid_offset,
            "world_origin": origin,
            "expansion_factor": expansion_factor,  # 记录扩展因子
        }
        
        return chunk_id, chunk_meta, chunk_tensors
    
    def _build_bucket_members(self, chunks_meta: Dict[int, dict]) -> Dict[int, list]:
        """构建桶成员表"""
        bucket_members = defaultdict(list)
        for chunk_id, meta in chunks_meta.items():
            bucket_members[meta["bucket_id"]].append(chunk_id)
        return bucket_members


def make_world_to_grid_fn(
    world_origin: Tuple[float, float, float], 
    cell_size: Tuple[float, float, float]
) -> Callable[[Tuple[float, float, float]], Tuple[int, int, int]]:
    """
    创建世界坐标到网格坐标的转换函数
    
    Args:
        world_origin: 世界坐标原点
        cell_size: 单元格尺寸
    
    Returns:
        转换函数
    """
    ox, oy, oz = world_origin
    sx, sy, sz = cell_size
    
    def world_to_grid(cam_pos_xyz: Tuple[float, float, float]) -> Tuple[int, int, int]:
        x, y, z = cam_pos_xyz
        gx = int(np.floor((x - ox) / sx))
        gy = int(np.floor((y - oy) / sy))
        gz = int(np.floor((z - oz) / sz))
        return gx, gy, gz
    
    return world_to_grid

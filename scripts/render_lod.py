#!/usr/bin/env python3
"""
InfoLoD render_views 集成模块
提供与原始render_views.py相同接口的渲染函数，但使用InfoLoD的内存管理
"""

import os
import sys
import torch
import pickle
import heapq
import time
import numpy as np
from tqdm import tqdm

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from infolod import InfoLoDSystem
from gaussian_renderer import render
from scene.cameras import get_render_camera
from scene.scene_loader import Scene, SceneDataset
from scene.colmap_loader import read_colmap_views_info
from utils.image_utils import psnr, read_image, save_image
# from utils.utils import colormap
import yaml
import argparse
import easydict
from infolod.config import  VRAM_BUDGET_MB
import math

try:
    import torch
    _TORCH = True
except Exception:
    _TORCH = False

from numba import njit, prange

from infolod.utils import (
    clear_cuda_cache_aggressively, 
    monitor_gpu_memory,
    generate_cache_key,
    get_cache_filepath,
    load_partition_cache,
    color_correct,
    load_lod1_cache
)

from infolod.render_utils import (
    _create_temp_gaussian_model,
)
from infolod.chunk_visibility import (
    cull_chunks_camera_aabb,
    extract_chunk_visibility_data,
    summarize_visibility,
)
from infolod.point_visibility import filter_points_by_frustum


def _to_numpy_f32(x):
    if _TORCH and isinstance(x, torch.Tensor):
        x = x.detach().cpu().numpy()
    return np.asarray(x, dtype=np.float32)

def _extract_ids_centers(chunks_meta):
    """
    从 {chunk_id: {'aabb': (min, max), ...}} 中提取中心点数组
    返回: ids(list[str/int]), centers(np.float32[N,3])
    """
    ids, centers = [], []
    for cid, meta in chunks_meta.items():
        aabb = meta.get('aabb')
        if aabb is None:
            continue
        mn, mx = aabb
        cx = 0.5 * (mn[0] + mx[0])
        cy = 0.5 * (mn[1] + mx[1])
        cz = 0.5 * (mn[2] + mx[2])
        ids.append(cid)
        centers.append((cx, cy, cz))
    if len(centers) == 0:
        return [], np.empty((0, 3), dtype=np.float32)
    return ids, np.asarray(centers, dtype=np.float32)

def _extract_ids_aabb_corners(chunks_meta):
    """
    从 {chunk_id: {'aabb': (min, max), ...}} 中提取AABB的8个顶点
    返回: ids(list[str/int]), corners(np.float32[N, 8, 3])
    """
    ids, all_corners = [], []
    for cid, meta in chunks_meta.items():
        aabb = meta.get('aabb')
        if aabb is None:
            continue
        mn, mx = aabb
        # 生成AABB的8个顶点
        corners = np.array([
            [mn[0], mn[1], mn[2]],  # 0: min corner
            [mx[0], mn[1], mn[2]],  # 1
            [mn[0], mx[1], mn[2]],  # 2
            [mx[0], mx[1], mn[2]],  # 3
            [mn[0], mn[1], mx[2]],  # 4
            [mx[0], mn[1], mx[2]],  # 5
            [mn[0], mx[1], mx[2]],  # 6
            [mx[0], mx[1], mx[2]],  # 7: max corner
        ], dtype=np.float32)
        ids.append(cid)
        all_corners.append(corners)
    
    if len(all_corners) == 0:
        return [], np.empty((0, 8, 3), dtype=np.float32)
    return ids, np.asarray(all_corners, dtype=np.float32)

@njit(parallel=True, fastmath=True)
def _cull_numba(centers, cam_pos, E, K, img_w, img_h, margin, max_d2):
    """
    Numba 并行判定：
    - world 点 -> camera（E: 4x4），丢弃 Zc<=0
    - camera -> 像平面（K: 3x3），做像素+margin 范围测试
    - 可选距离过滤（对 world 空间中心点）
    返回 uint8 mask（1 可见 / 0 不可见）
    """
    n = centers.shape[0]
    out = np.zeros(n, dtype=np.uint8)

    # 预计算 margin 像素
    mx = img_w * margin
    my = img_h * margin

    for i in prange(n):
        x = centers[i, 0]; y = centers[i, 1]; z = centers[i, 2]

        # 距离过滤（world 空间）
        if max_d2 >= 0.0:
            dx = x - cam_pos[0]; dy = y - cam_pos[1]; dz = z - cam_pos[2]
            if dx*dx + dy*dy + dz*dz > max_d2:
                continue

        # world -> camera（只用前三行 + 偏置）
        Xc = E[0,0]*x + E[0,1]*y + E[0,2]*z + E[0,3]
        Yc = E[1,0]*x + E[1,1]*y + E[1,2]*z + E[1,3]
        Zc = E[2,0]*x + E[2,1]*y + E[2,2]*z + E[2,3]

        if Zc <= 0.0:
            continue

        # camera -> 像素（透视除法）
        px = K[0,0]*Xc + K[0,1]*Yc + K[0,2]*Zc
        py = K[1,0]*Xc + K[1,1]*Yc + K[1,2]*Zc
        pz = K[2,0]*Xc + K[2,1]*Yc + K[2,2]*Zc
        if pz == 0.0:
            continue

        u = px / pz
        v = py / pz

        if (u >= -mx) and (u <= img_w + mx) and (v >= -my) and (v <= img_h + my):
            out[i] = 1
    return out

@njit(parallel=True, fastmath=True, cache=True) # cache=True 避免每次重启编译
def _cull_numba_optimized(centers, P, img_w, img_h, margin, max_d2, cam_pos):
    """
    P: 3x4 预计算投影矩阵 (K @ E[:3,:])
    """
    n = centers.shape[0]
    out = np.zeros(n, dtype=np.bool_) # 直接用 bool

    # 预计算边界
    min_u = -img_w * margin
    max_u = img_w * (1 + margin)
    min_v = -img_h * margin
    max_v = img_h * (1 + margin)
    
    # 提取矩阵参数 (避免在循环中重复索引)
    p00, p01, p02, p03 = P[0,0], P[0,1], P[0,2], P[0,3]
    p10, p11, p12, p13 = P[1,0], P[1,1], P[1,2], P[1,3]
    p20, p21, p22, p23 = P[2,0], P[2,1], P[2,2], P[2,3]
    
    cx, cy, cz = cam_pos[0], cam_pos[1], cam_pos[2]

    for i in prange(n):
        x = centers[i, 0]
        y = centers[i, 1]
        z = centers[i, 2]

        # 1. 距离剔除 (最快，先做)
        if max_d2 > 0:
            dx = x - cx
            dy = y - cy
            dz = z - cz
            # 只要有一轴超过 sqrt(max_d2) 就可以提前粗略判断，这里直接用欧氏距离
            if (dx*dx + dy*dy + dz*dz) > max_d2:
                continue

        # 2. 投影计算 (合并了 World->Camera->Image)
        # w_clip 实际上就是 Zc (对于标准针孔相机)
        w_clip = p20*x + p21*y + p22*z + p23
        
        # 3. 近裁剪面剔除
        if w_clip <= 0.001: # 避免除以0
            continue
            
        # 4. 透视除法
        inv_w = 1.0 / w_clip
        u = (p00*x + p01*y + p02*z + p03) * inv_w
        v = (p10*x + p11*y + p12*z + p13) * inv_w

        # 5. 屏幕空间剔除
        if (u >= min_u) and (u <= max_u) and (v >= min_v) and (v <= max_v):
            out[i] = True
            
    return out

@njit(parallel=True, fastmath=True, cache=True)
def _cull_numba_aabb(aabb_corners, P, img_w, img_h, margin, max_d2, cam_pos):
    """
    基于AABB包围盒顶点的视锥剔除
    aabb_corners: [N, 8, 3] - N个chunk，每个有8个顶点
    P: 3x4 预计算投影矩阵 (K @ E[:3,:])
    
    只要AABB的8个顶点中有任何一个在视锥内，就认为该chunk可见
    """
    n = aabb_corners.shape[0]  # chunk数量
    out = np.zeros(n, dtype=np.bool_)

    # 预计算边界
    min_u = -img_w * margin
    max_u = img_w * (1 + margin)
    min_v = -img_h * margin
    max_v = img_h * (1 + margin)
    
    # 提取矩阵参数
    p00, p01, p02, p03 = P[0,0], P[0,1], P[0,2], P[0,3]
    p10, p11, p12, p13 = P[1,0], P[1,1], P[1,2], P[1,3]
    p20, p21, p22, p23 = P[2,0], P[2,1], P[2,2], P[2,3]
    
    cx, cy, cz = cam_pos[0], cam_pos[1], cam_pos[2]

    for i in prange(n):
        # 检查AABB的8个顶点
        chunk_visible = False
        
        for corner_idx in range(8):
            x = aabb_corners[i, corner_idx, 0]
            y = aabb_corners[i, corner_idx, 1]
            z = aabb_corners[i, corner_idx, 2]
            
            # 1. 距离剔除 (可选，对AABB中心或任一顶点)
            if max_d2 > 0:
                dx = x - cx
                dy = y - cy
                dz = z - cz
                if (dx*dx + dy*dy + dz*dz) > max_d2:
                    continue  # 这个顶点太远，检查下一个顶点
            
            # 2. 投影计算
            w_clip = p20*x + p21*y + p22*z + p23
            
            # 3. 近裁剪面剔除
            if w_clip <= 0.001:
                continue  # 这个顶点在相机后面，检查下一个顶点
            
            # 4. 透视除法
            inv_w = 1.0 / w_clip
            u = (p00*x + p01*y + p02*z + p03) * inv_w
            v = (p10*x + p11*y + p12*z + p13) * inv_w

            # 5. 屏幕空间边界测试
            if (u >= min_u) and (u <= max_u) and (v >= min_v) and (v <= max_v):
                # 找到至少一个顶点在视锥内
                chunk_visible = True
                break  # 不需要检查其他顶点了
        
        out[i] = chunk_visible
            
    return out




class LODSelector:
    """
    Advanced LOD selection strategy with two-phase allocation
    Phase A: Base allocation by distance (near->L0, mid->L1, far->L2)
    Phase B: Progressive refinement based on cost-benefit ratio
    """
    
    def __init__(self, lod_systems, budget_config=None):
        """
        Initialize LOD selector
        
        Args:
            lod_systems: Dictionary of LOD systems {'lod0': system0, 'lod1': system1, ...}
            budget_config: Budget configuration dict
        """
        self.lod_systems = lod_systems
        self.num_lods = len(lod_systems)
        
        # Default budget configuration
        self.budget = budget_config or {
            'max_vram_mb': 500,        # Max VRAM budget in MB
            'max_points': 5_00_000,   # Max points budget
            'max_upload_mb': 500,       # Max upload bandwidth per frame in MB
            'point_size_bytes': 256,    # Estimated bytes per Gaussian point
        }
        
        # Distance thresholds for phase A (near, mid, far boundaries)
        self.distance_thresholds = [150.0, 300.0, 500.0]  # Adjust based on scene scale
        
        # Previous frame state for delta tracking
        self.prev_chunk_lods = {}  # chunk_id -> lod_level
        
        # Remove unused LRU cache variables
        # self.chunk_access_order = []
        # self.max_lru_size = 1000
        
        # Pre-compute chunk centers for frustum culling (avoid recomputation per frame)
        self._precompute_chunk_data()
    
    def _precompute_chunk_data(self):
        """
        Pre-compute compact chunk AABB data from LOD0 for repeated visibility tests.
        """
        lod0_system = self.lod_systems.get('lod0')
        if lod0_system is None or not hasattr(lod0_system, 'chunks_meta'):
            print("Warning: LOD0 system not available for precomputing chunk data")
            self.chunk_ids = []
            self.chunk_aabb_corners = np.empty((0, 8, 3), dtype=np.float32)
            self.chunk_centers = np.empty((0, 3), dtype=np.float32)
            self.chunk_extents = np.empty((0, 3), dtype=np.float32)
            self.chunk_radii = np.empty((0,), dtype=np.float32)
            return
        
        self.chunk_ids, self.chunk_centers, self.chunk_extents, self.chunk_radii = (
            extract_chunk_visibility_data(lod0_system.chunks_meta)
        )
        self.chunk_aabb_corners = np.empty((0, 8, 3), dtype=np.float32)
        print(f"Pre-computed {len(self.chunk_ids)} chunk AABB center/extent data for frustum culling")
    
    def is_chunk_in_frustum(self, chunk_meta, camera_position, extrinsic, intrinsic, 
                           image_width, image_height, margin=0.1):
        """
        Check if a chunk center can be projected onto the current camera frame
        
        Args:
            chunk_meta: Chunk metadata containing aabb
            camera_position: Camera position [x, y, z]
            extrinsic: Camera extrinsic matrix (4x4) - world to camera transform
            intrinsic: Camera intrinsic matrix (3x3)
            image_width: Image width in pixels
            image_height: Image height in pixels
            margin: Margin ratio for frustum culling (0.1 = 10% margin beyond frame)
        
        Returns:
            bool: True if chunk center is visible in camera frustum
        """
        # Get chunk center from AABB
        aabb = chunk_meta.get('aabb')
        if aabb is None:
            return False
        
        aabb_min, aabb_max = aabb
        chunk_center = np.array([
            (aabb_min[0] + aabb_max[0]) / 2.0,
            (aabb_min[1] + aabb_max[1]) / 2.0,
            (aabb_min[2] + aabb_max[2]) / 2.0
        ], dtype=np.float32)
        
        # Convert to homogeneous coordinates
        chunk_center_homo = np.append(chunk_center, 1.0)
        
        # Transform to camera space using extrinsic matrix
        if isinstance(extrinsic, torch.Tensor):
            extrinsic_np = extrinsic.cpu().numpy()
        else:
            extrinsic_np = np.array(extrinsic)
        
        camera_space = extrinsic_np @ chunk_center_homo  # 4x4 @ 4x1 = 4x1
        
        # Check if point is behind camera (negative z in camera space)
        if camera_space[2] <= 0:
            return False
        
        # Project to image plane using intrinsic matrix
        if isinstance(intrinsic, torch.Tensor):
            intrinsic_np = intrinsic.cpu().numpy()
        else:
            intrinsic_np = np.array(intrinsic)
        
        # Perspective projection: [x, y, z] -> [x/z, y/z, 1]
        camera_xyz = camera_space[:3]
        projected_homo = intrinsic_np @ camera_xyz  # 3x3 @ 3x1 = 3x1
        
        # Normalize by depth
        pixel_x = projected_homo[0] / projected_homo[2]
        pixel_y = projected_homo[1] / projected_homo[2]
        
        # Check if projection is within image bounds (with margin)
        margin_x = image_width * margin
        margin_y = image_height * margin
        
        in_frustum = (
            pixel_x >= -margin_x and 
            pixel_x <= image_width + margin_x and
            pixel_y >= -margin_y and 
            pixel_y <= image_height + margin_y
        )
        
        return in_frustum
    def get_visible_chunks_by_frustum(self, camera_position, extrinsic, 
                                intrinsic, image_width, image_height, 
                                max_distance=None, margin=0.1):
        """
        使用 camera-space AABB 做保守视锥剔除。
        不依赖硬 max_distance，而是根据相机前方测试和投影面积估计筛掉低贡献 chunk。
        """
        if len(self.chunk_ids) == 0:
            return []
        
        E = _to_numpy_f32(extrinsic)
        K = _to_numpy_f32(intrinsic)

        mask, scores = cull_chunks_camera_aabb(
            self.chunk_centers,
            self.chunk_extents,
            E,
            K,
            float(image_width),
            float(image_height),
            float(margin),
            0.0,
        )

        stats = summarize_visibility(mask, scores)
        print(
            "Chunk AABB culling:"
            f" total={len(self.chunk_ids)},"
            f" visible={stats['visible_chunks']},"
            f" avg_score={stats['avg_score']:.6f},"
            f" max_score={stats['max_score']:.6f}"
        )

        from itertools import compress
        visible = list(compress(self.chunk_ids, mask))
        return visible

    def get_visible_chunks_by_frustum1(self, camera_position, extrinsic, 
                                    intrinsic, image_width, image_height, 
                                    max_distance=None, margin=0.1):
        """
        并行（Numba）版：批量投影 + 屏幕范围测试
        使用预计算的块中心，避免每帧重复计算
        """
        tmp_time = time.time()
        
        # 使用预计算的块中心（已在初始化时计算好）
        if len(self.chunk_ids) == 0:
            return []

        cam_pos = _to_numpy_f32(camera_position).reshape(3)
        E = _to_numpy_f32(extrinsic).reshape(4, 4)
        K = _to_numpy_f32(intrinsic).reshape(3, 3)
        img_w = float(image_width)
        img_h = float(image_height)

        max_d2 = -1.0 if (max_distance is None) else float(max_distance) ** 2

        # Numba 并行核（使用预计算的 self.chunk_centers）
        mask = _cull_numba(self.chunk_centers, cam_pos, E, K, img_w, img_h, float(margin), max_d2)

        # 组装可见 ID（保持原顺序）
        visible = [cid for cid, keep in zip(self.chunk_ids, mask) if keep == 1]
        count_time = time.time()
        print(f"time get_visible_chunks_by_frustum : {count_time - tmp_time:.6f}")
        return visible
        
    def compute_chunk_distance(self, chunk_meta, camera_position):
        """Compute distance from chunk center to camera"""
        # Get chunk center from AABB
        aabb = chunk_meta.get('aabb')
        if aabb is None:
            return float('inf')
        
        aabb_min, aabb_max = aabb
        chunk_center = np.array([
            (aabb_min[0] + aabb_max[0]) / 2.0,
            (aabb_min[1] + aabb_max[1]) / 2.0,
            (aabb_min[2] + aabb_max[2]) / 2.0
        ])
        
        camera_pos = np.array(camera_position)
        
        return np.linalg.norm(camera_pos - chunk_center)
    
    def estimate_chunk_cost(self, chunk_meta, lod_level):
        """Estimate memory and point cost for a chunk at given LOD"""
        num_points = chunk_meta.get('count', 1000)
        
        # Points decrease with higher LOD (coarser)
        lod_scale = 2 ** lod_level  # L0:1, L1:2, L2:4
        estimated_points = num_points // lod_scale
        
        vram_cost_mb = (estimated_points * self.budget['point_size_bytes']) / (1024 * 1024)
        
        return {
            'points': estimated_points,
            'vram_mb': vram_cost_mb
        }
    
    def estimate_quality_gain(self, chunk_meta, from_lod, to_lod, camera_position):
        """
        Estimate quality improvement (ΔU) from upgrading lod
        ΔU ≈ coverage × error_reduction
        """
        if to_lod >= from_lod:
            return 0.0  # No gain for downgrade or same level
        
        # Coverage factor: closer chunks and larger chunks have more coverage
        distance = self.compute_chunk_distance(chunk_meta, camera_position)
        coverage = 1.0 / (1.0 + distance / 10.0)  # Normalize by scene scale
        
        # Size factor
        num_points = chunk_meta.get('count', 1000)
        size_factor = np.log10(max(num_points, 1))
        
        # Error reduction: upgrading from L1->L0 gives more detail
        lod_diff = from_lod - to_lod
        error_reduction = lod_diff  # Simple linear model, can be refined
        
        quality_gain = coverage * size_factor * error_reduction
        
        return quality_gain
    
    def phase_a_base_allocation(self, visible_chunks_meta, camera_position):
        """
        Phase A: Base allocation by distance with budget enforcement
        Strategy:
        1. Assign initial LOD levels based on distance: near->L0, mid->L1, far->L2
        2. Calculate total memory and points
        3. If over budget, progressively degrade LOD from farthest chunks
        
        Returns:
            chunk_lod_assignments: dict {chunk_id: lod_level}
            total_points: total point count
            total_vram_mb: total VRAM usage
        """
        assert hasattr(self, 'distance_thresholds') and len(self.distance_thresholds) >= 2, \
            "distance_thresholds 至少含两个阈值"
        assert self.distance_thresholds[0] < self.distance_thresholds[1], \
            "distance_thresholds 必须递增"
        assert self.num_lods >= 1, "num_lods 必须 >= 1"

        chunk_distances = []
        
        for chunk_id, chunk_meta in visible_chunks_meta.items():
            dist = self.compute_chunk_distance(chunk_meta, camera_position)
            chunk_distances.append((chunk_id, dist, chunk_meta))
        
        # Sort by distance (near to far)
        chunk_distances.sort(key=lambda x: x[1])
        
        # Step 1: Assign initial LOD levels based on distance for ALL chunks
        chunk_lod_assignments = {}
        
        for chunk_id, dist, chunk_meta in chunk_distances:
            # Assign LOD based on distance thresholds
            if dist < self.distance_thresholds[0]:
                lod_level = 0  # Near: L0
            elif dist < self.distance_thresholds[1]:
                lod_level = min(1, self.num_lods - 1)  # Mid: L1
            else:
                lod_level = min(2, self.num_lods - 1)  # Far: L2 (if exists)
            
            chunk_lod_assignments[chunk_id] = lod_level
        
        # Step 2: Calculate total cost
        total_points = 0
        total_vram_mb = 0.0
        
        for chunk_id, lod_level in chunk_lod_assignments.items():
            chunk_meta = visible_chunks_meta[chunk_id]
            cost = self.estimate_chunk_cost(chunk_meta, lod_level)
            total_points += cost['points']
            total_vram_mb += cost['vram_mb']
        
        print(f"Phase A Initial: {len(chunk_lod_assignments)} chunks, "
              f"Points: {total_points:,}, VRAM: {total_vram_mb:.1f}MB")
        
        # Step 3: If over budget, degrade LOD from farthest to nearest
        while (total_vram_mb > self.budget['max_vram_mb']):
            
            # print(f"Over budget {self.budget['max_vram_mb']}! Starting LOD degradation from farthest chunks...")
            degraded_count = 0
            
            # Process chunks from far to near
            for chunk_id, dist, chunk_meta in reversed(chunk_distances):
                # Check if still over budget
                if (total_vram_mb <= self.budget['max_vram_mb']):
                    break
                
                current_lod = chunk_lod_assignments[chunk_id]
                
                # Try to increase LOD level (degrade quality)
                if current_lod < self.num_lods - 1:
                    new_lod = current_lod + 1
                    
                    # Calculate cost difference
                    old_cost = self.estimate_chunk_cost(chunk_meta, current_lod)
                    new_cost = self.estimate_chunk_cost(chunk_meta, new_lod)
                    
                    # Update assignment and budget
                    chunk_lod_assignments[chunk_id] = new_lod
                    total_points = total_points - old_cost['points'] + new_cost['points']
                    total_vram_mb = total_vram_mb - old_cost['vram_mb'] + new_cost['vram_mb']
                    degraded_count += 1
                    
                    # if degraded_count % 10 == 0:
                    #     print(f"  Degraded {degraded_count} chunks, "
                    #           f"Points: {total_points:,}, VRAM: {total_vram_mb:.1f}MB"," current_lod :",current_lod," new_lod:",new_lod)
            
        #     print(f"  Total degraded: {degraded_count} chunks")
        
        # print(f"Phase A Final: {len(chunk_lod_assignments)} chunks, "
        #       f"Points: {total_points:,}, VRAM: {total_vram_mb:.1f}MB")
        
        return chunk_lod_assignments, total_points, total_vram_mb
    
    # chunk_lod_assignments is dict {chunk_id: lod_level}
    # visible_chunks_meta is dict {chunk_id: chunk_meta}
    def phase_b_refinement(self, chunk_lod_assignments, visible_chunks_meta, 
                          camera_position, current_points, current_vram_mb):
        """
        Phase B: Progressive refinement with cost-benefit analysis
        Consider l→l-1 upgrades, use max-heap based on ρ=ΔU/ΔC
        Constrain by upload bandwidth, total VRAM, and total points
        
        Returns:
            refined_assignments: dict {chunk_id: lod_level}
        """
        
        # Build upgrade candidates heap (max-heap, so negate priority)
        upgrade_heap = []
        
        for chunk_id, current_lod in chunk_lod_assignments.items():
            if current_lod == 0:
                continue  # Already at finest level
            
            target_lod = current_lod - 1  # Upgrade by one level
            chunk_meta = visible_chunks_meta[chunk_id]
            
            # Calculate quality gain (ΔU)
            delta_quality = self.estimate_quality_gain(
                chunk_meta, current_lod, target_lod, camera_position
            )
            
            # Calculate cost increase (ΔC)
            current_cost = self.estimate_chunk_cost(chunk_meta, current_lod)
            target_cost = self.estimate_chunk_cost(chunk_meta, target_lod)
            
            delta_points = target_cost['points'] - current_cost['points']
            delta_vram = target_cost['vram_mb'] - current_cost['vram_mb']
            
            # Normalized cost (combine points and VRAM)
            delta_cost_normalized = (delta_points / self.budget['max_points'] + 
                                    delta_vram / self.budget['max_vram_mb'])
            
            if delta_cost_normalized <= 0:
                continue  # Skip if no cost increase
            
            # Cost-benefit ratio: ρ = ΔU / ΔC
            cost_benefit_ratio = delta_quality / delta_cost_normalized
            
            # Use negative for max-heap
            heapq.heappush(upgrade_heap, (
                -cost_benefit_ratio,  # Priority (negated for max-heap) 大根堆
                chunk_id,
                target_lod,
                delta_points,
                delta_vram
            ))
        
        # Track budget usage
        total_points = current_points
        total_vram_mb = current_vram_mb
        total_upload_mb = 0.0
        
        refined_assignments = chunk_lod_assignments.copy()
        upgrades_applied = 0
        
        # Process upgrades from highest to lowest cost-benefit ratio
        while upgrade_heap:
            neg_ratio, chunk_id, target_lod, delta_points, delta_vram = heapq.heappop(upgrade_heap)
            
            # Check upload bandwidth constraint (only if chunk LOD changed from prev frame)
            upload_cost = 0.0
            prev_lod = self.prev_chunk_lods.get(chunk_id, None)
            if prev_lod != target_lod:
                # Need to upload new LOD data
                upload_cost = delta_vram
            
            # Check all constraints
            if (total_points + delta_points > self.budget['max_points'] or
                total_vram_mb + delta_vram > self.budget['max_vram_mb'] or
                total_upload_mb + upload_cost > self.budget['max_upload_mb']):
                # Budget exceeded, stop refinement
                break
            
            # Accept upgrade
            refined_assignments[chunk_id] = target_lod
            total_points += delta_points
            total_vram_mb += delta_vram
            total_upload_mb += upload_cost
            upgrades_applied += 1
        
        print(f"Phase B: Applied {upgrades_applied} upgrades, "
              f"Points: {total_points:,}, VRAM: {total_vram_mb:.1f}MB, "
              f"Upload: {total_upload_mb:.1f}MB")
        
        return refined_assignments
    
    def select_chunks_with_lod(self, camera_position, camera_forward, max_distance=3,
                              extrinsic=None, intrinsic=None, image_width=None, image_height=None,
                              use_frustum_culling=True):
        """
        Main entry point: select chunks and assign LOD levels
        
        Args:
            camera_position: Camera position [x, y, z]
            camera_forward: Camera forward direction [x, y, z]
            max_distance: Maximum distance for chunk selection
            extrinsic: Camera extrinsic matrix (required for frustum culling)
            intrinsic: Camera intrinsic matrix (required for frustum culling)
            image_width: Image width in pixels (required for frustum culling)
            image_height: Image height in pixels (required for frustum culling)
            use_frustum_culling: Whether to use frustum culling (default: True)
        
        Returns:
            chunk_lod_map: dict {lod_level: [chunk_ids]}
            assignments: dict {chunk_id: lod_level}
        """
        # Gather visible chunks from all LOD systems
        lod0_system_time = time.time()
        visible_chunks_meta = {}
        
        # Use LOD0 system to get all potentially visible chunks
        lod0_system = self.lod_systems.get('lod0')
        if lod0_system:
            # Use frustum culling if camera parameters are provided
            if  use_frustum_culling:
                print("Using frustum culling for chunk selection")
                visible_chunk_ids = self.get_visible_chunks_by_frustum(
                    camera_position,
                    extrinsic,
                    intrinsic,
                    image_width,
                    image_height,
                    # max_distance=max_distance,
                    margin=0.1
                )
            else:
                # Fallback to distance-based selection
                print("Using distance-based chunk selection")
                visible_chunk_ids = lod0_system._get_visible_chunks_by_distance( 
                    camera_position, camera_forward, max_distance=max_distance, max_chunks=500
                )
            print(f"Found {len(visible_chunk_ids)} visible chunks in LOD0")
            for chunk_id in visible_chunk_ids:
                if chunk_id in lod0_system.chunks_meta:
                    visible_chunks_meta[chunk_id] = lod0_system.chunks_meta[chunk_id]
        
        if not visible_chunks_meta:
            print("Warning: No visible chunks found")
            return {}, {}
        
        print(f"time lod0_system_time : {time.time() - lod0_system_time:.6f} seconds")
        
        phase_a_time = time.time()
        # Phase A: Base allocation by distance
        chunk_lod_assignments, total_points, total_vram_mb = self.phase_a_base_allocation(
            visible_chunks_meta, camera_position
        )
        print(f"time Phase A: {time.time() - phase_a_time:.6f} seconds")
        # Phase B: Progressive refinement
        # chunk_lod_assignments is dict {chunk_id: lod_level}
        phase_b_time = time.time()
        # chunk_lod_assignments = self.phase_b_refinement( #FIXME 是否可以取消
        #     chunk_lod_assignments, visible_chunks_meta, camera_position,
        #     total_points, total_vram_mb
        # )
        print(f"time Phase B: {time.time() - phase_b_time:.6f} seconds")
        print(f"time Total LOD Selection: {time.time() - phase_a_time:.6f} seconds")
        # Remove LRU update call
        # self.update_lru_cache(chunk_lod_assignments.keys())
        
        # Group chunks by LOD level
        chunk_lod_map = {} # 用于得到每个LOD的chunk列表
        for lod_level in range(self.num_lods):
            chunk_lod_map[f'lod{lod_level}'] = []
        
        for chunk_id, lod_level in chunk_lod_assignments.items():
            lod_key = f'lod{lod_level}'
            if lod_key in chunk_lod_map:
                chunk_lod_map[lod_key].append(chunk_id)
        
        # Update previous frame state
        self.prev_chunk_lods = chunk_lod_assignments
        
        # Print summary
        for lod_key, chunks in chunk_lod_map.items():
            if chunks:
                print(f"  {lod_key.upper()}: {len(chunks)} chunks")
        
        return chunk_lod_map, chunk_lod_assignments


def create_lod_system(cell_size, bucket_stride, render_sh_degree):
    """
    创建多级LOD系统
    
    Args:
        ply_path: PLY文件路径
        cell_size: 基础cell尺寸
        bucket_stride: 桶步长
        render_sh_degree: 渲染球谐阶数
        use_cache: 是否使用缓存
        output_dir: 输出目录（用于保存LOD1 PLY文件）
    
    Returns:
        lod_systems: 包含不同LOD级别的系统字典
    """
    lod_systems = {}
    
    # LOD 0: 原始分辨率 (0.5, 0.5, 4)
    print("=== Creating LOD 0 (Original Resolution) ===")
    lod0_system = InfoLoDSystem(
        cell_size=cell_size,
        bucket_stride=bucket_stride,
        render_sh_degree=render_sh_degree
    )
    
    # # 确保总是加载原始PLY数据（用于创建LOD1）
    
    ply_path = os.path.join(cfg.output_dirpath, "point_cloud.ply")
    # # 设置LOD 0的空间分区
    # 尝试使用缓存进行空间分区
    used_cache = setup_spatial_partition_with_cache(
        lod0_system, ply_path, cell_size, bucket_stride, True, True
    )
    
    if not used_cache:
        print("Cache failed,please run scripts/build_lod.py to generate the LOD cache...")
        return None

    lod0_system.setup_render_manager()
    lod_systems['lod0'] = lod0_system
    
    if True:
        
        lod_level = 1
        
        while True:
            # 计算当前LOD的cell size
            new_cell_size = ( # 其实用处不大只用来判断是否覆盖整个场景了
                lod0_system.cell_size[0] * (2 ** lod_level),
                lod0_system.cell_size[1] * (2 ** lod_level),
                lod0_system.cell_size[2]  # Z方向保持不变
            )
            print(f"\n=== Load LOD {lod_level} (Downsampled Resolution) ===")
            print(f"Cell size: ({new_cell_size[0]:.2f}, {new_cell_size[1]:.2f}, {new_cell_size[2]:.2f})")  
            
            lod_system = load_lod_cache(
                new_cell_size, bucket_stride,
                render_sh_degree, ply_path=ply_path, lod_level=lod_level
            )
            if lod_system is None or lod_level >= 4:
                break
            
            lod_systems[f'lod{lod_level}'] = lod_system
            lod_level += 1
    else:
        # LOD 1: 更大的cell和降采样 (1.0, 1.0, 4)
        print("=== Load LOD 1 (Downsampled Resolution) ===")
        lod1_cell_size = (cell_size[0] * 2, cell_size[1] * 2, cell_size[2])
        lod1_system = load_lod_cache(
            lod1_cell_size, bucket_stride, 
            render_sh_degree, ply_path=ply_path
        )
        lod_systems['lod1'] = lod1_system
    
    return lod_systems


def load_lod_cache(new_cell_size, bucket_stride, render_sh_degree, ply_path=None,lod_level=1):
    """
    创建降采样的LOD级别，支持缓存加载和保存
    
    Args:
        base_system: 基础LOD系统
        new_cell_size: 新的cell尺寸
        bucket_stride: 桶步长
        render_sh_degree: 渲染球谐阶数
        ply_path: 原始PLY文件路径（用于缓存）
        use_cache: 是否使用缓存
        output_dir: 输出目录（用于保存LOD1 PLY文件）
    
    Returns:
        新的LOD系统
    """
    # 尝试加载LOD1缓存
    cache_data = None

    cache_data = load_lod1_cache(ply_path, new_cell_size, bucket_stride, lod_level=lod_level)
    
    if cache_data is not None:
        print(f"使用LOD{lod_level}缓存数据...")
        
        # 从缓存恢复降采样数据
        # downsampled_data = (
        #     cache_data['downsampled_pos'],
        #     cache_data['downsampled_scale'],
        #     cache_data['downsampled_rot'],
        #     cache_data['downsampled_features_dc'],
        #     cache_data['downsampled_features_rest'],
        #     cache_data['downsampled_opacity']
        # )
        
        # 创建LOD1系统
        lod_system = InfoLoDSystem(
            cell_size=new_cell_size,
            bucket_stride=bucket_stride,
            render_sh_degree=render_sh_degree
        )
        
        # 设置降采样后的数据
        # lod_system.point_data = downsampled_data
        
        # 恢复空间分区结果
        try:
            any_chunk_id = next(iter(cache_data['chunks_meta'].keys()))
            world_origin = cache_data['chunks_meta'][any_chunk_id]["world_origin"]
            cell_size_from_cache = cache_data['chunks_meta'][any_chunk_id]["cell_size"]
            
            lod_system.set_partition_data(
                cache_data['chunks_meta'],
                cache_data['cpu_tensors'],
                cache_data['bucket_members'],
                cache_data['id_mappings'],
                world_origin,
                cell_size_from_cache
            )

            print(f"从缓存恢复LOD{lod_level}系统: {len(cache_data['chunks_meta'])} 个块")

        except Exception as e:
            print(f"恢复空间分区数据失败，重新计算: {e}")
            lod_system.setup_spatial_partition()
        
        lod_system.setup_render_manager()
        
        # downsampled_count = downsampled_data[0].shape[0]
        # print(f"从缓存加载LOD{lod_level}: {downsampled_count} 个点")

    else:
        print("no LOD data...")
        return None
        
    return lod_system

def save_partition_cache(cache_filepath, partition_data):
    """
    保存空间分区结果到缓存文件
    
    Args:
        cache_filepath: 缓存文件路径
        partition_data: 分区数据字典
    """
    try:
        with open(cache_filepath, 'wb') as f:
            pickle.dump(partition_data, f, protocol=pickle.HIGHEST_PROTOCOL)
        print(f"已保存分区缓存到: {cache_filepath}")
    except Exception as e:
        print(f"保存缓存失败: {e}")

def setup_spatial_partition_with_cache(bloom_system, ply_path, cell_size, bucket_stride, exp_scale, z_up, LOD_level=0):
    """
    带缓存功能的空间分区设置
    
    Args:
        bloom_system: InfoLoD系统实例（应该已经加载了PLY数据）
        ply_path: PLY文件路径
        cell_size: 单元格尺寸
        bucket_stride: 桶步长
        exp_scale: 是否进行exp缩放
        z_up: 是否Z轴向上
    
    Returns:
        是否使用了缓存
    """
    # 生成缓存键和文件路径
    cache_key = generate_cache_key(ply_path, cell_size, bucket_stride, exp_scale, z_up, LOD_level)
    cache_filepath = get_cache_filepath(cache_key, os.path.dirname(ply_path))
    print(f"缓存文件路径: {cache_filepath}")
    # 检查缓存是否存在
    if os.path.exists(cache_filepath):
        print("发现空间分区缓存，正在加载...")
        partition_data = load_partition_cache(cache_filepath)
        
        if partition_data is not None:
            try:
                # 恢复分区数据到系统中
                bloom_system.set_partition_data(
                    partition_data['chunks_meta'],
                    partition_data['cpu_tensors'], 
                    partition_data['bucket_members'],
                    partition_data['id_mappings'],
                    partition_data['world_origin'],
                    partition_data['cell_size']
                )
                
                print(f"成功加载缓存: {len(bloom_system.chunks_meta)} 个块, {len(bloom_system.bucket_members)} 个桶")
                print("point_data:", bloom_system.get_cpu_tensors_point_count())
                del partition_data
                return True
            except Exception as e:
                print(f"缓存数据格式错误: {e}")
                print("将重新计算空间分区...")
    return False

def render_views_with_bloom_lod(cfg, scene_gaussian, image_rendered_dirpath, views_info_list, 
                               color_correction=False, render_sh_degree=None):
    """
    使用InfoLoD内存管理的render_views函数（原始单级版本）
    """
    print("=== 使用InfoLoD渲染系统 ===")
    monitor_gpu_memory("初始化前")
    
    cell_size = (0.5, 0.5, 4)
    bucket_stride = 8
    exp_scale = True
    z_up = True

    # 确定球谐系数阶数
    if render_sh_degree is None:
        render_sh_degree = getattr(cfg, 'render_sh_degree', 0)  # 从配置获取，默认为0
    
    print(f"渲染球谐阶数设置为: {render_sh_degree}")

    # 1. 初始化InfoLoD系统
    bloom_system = InfoLoDSystem(        
        cell_size=cell_size,
        bucket_stride=bucket_stride,
        render_sh_degree=render_sh_degree  # 传递球谐阶数
    )
    # monitor_gpu_memory("InfoLoD系统初始化后")
    ply_path = os.path.join(cfg.output_dirpath, "point_cloud_merged.ply")
    used_cache = setup_spatial_partition_with_cache(
            bloom_system, ply_path, cell_size, bucket_stride, exp_scale, z_up
    )
        
    bloom_system.setup_render_manager()
    monitor_gpu_memory("空间分区和渲染管理器设置后")
    
    # 4. 准备渲染
    os.makedirs(image_rendered_dirpath, exist_ok=True)
    
    # 创建性能记录文件
    performance_log_path = os.path.join(os.path.dirname(image_rendered_dirpath), "render_performance.txt")
    perf_log_file = open(performance_log_path, 'w', encoding='utf-8')
    perf_log_file.write("# Rendering Performance Log (Single LOD)\n")
    perf_log_file.write("# Format: frame_id camera_z fps render_time(s)\n")
    perf_log_file.write("# Frame_ID\tCamera_Z(m)\tFPS\tRender_Time(s)\n")
    perf_log_file.flush()
    
    device = torch.device("cuda")
    bg_color = [1, 1, 1] if cfg.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device=device)
    bg = torch.rand((3), dtype=torch.float32, device=device) if cfg.random_background else background
    
    # 使用原始的SceneDataset来处理views_info_list
    dataset = SceneDataset(views_info_list, cfg.image_scale, cfg.scene_scale)
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=False, num_workers=4, drop_last=False)
    
    render_stats = {
        "total_views": len(views_info_list),
        "successful_renders": 0,
        "failed_renders": 0,
        "total_memory_usage": 0,
        "render_times": [],
        "psnr_values": []
    }
    
    print(f"开始渲染 {len(views_info_list)} 个视角...")
    monitor_gpu_memory("渲染开始前")
    max_chunks_ = 80
    # 5. 渲染每个视角
    with torch.no_grad():
        for idx, view_info in enumerate(tqdm(dataloader, desc="InfoLoD渲染")):
            # 临时变量集合，用于清理
            temp_vars = []
            rendering_data = None
            temp_gaussian = None
            render_pkg = None
            
            try:
                import time
                
                # 提取相机参数（与原始render_views.py一致）
                extrinsic = view_info["extrinsic"].squeeze(0).to(device)
                intrinsic = view_info["intrinsic"].squeeze(0).to(device)
                temp_vars.extend([extrinsic, intrinsic])
                
                image_height, image_width = view_info["image_height"].item(), view_info["image_width"].item()
                camera_render = get_render_camera(image_height, image_width, extrinsic, intrinsic)
                
                # 提取相机位置和方向用于InfoLoD
                camera_position = camera_render.camera_center.cpu().numpy().tolist()
                
                # 提取相机Z坐标用于记录
                camera_z = camera_position[2]
                
                # 计算相机前向向量
                camera_forward = (-extrinsic[:3, 2]).cpu().numpy().tolist()  # -Z轴方向
                
                # 根据相机参数估计覆盖范围
                estimated_max_distance = estimate_camera_coverage_distance(
                    intrinsic, extrinsic, image_width, image_height,
                    assumed_scene_depth=None,
                    ground_z=None
                )
                print(f"view {idx} estimated max_distance: {estimated_max_distance:.2f}m")
                
                # 更新InfoLoD中的可见块 FIXME  对于高家沟数据集不准确 可能是前面分块或者是评分函数的问题 点数太少的块有问题
                start_time = time.time()
                visible_chunks = bloom_system._get_visible_chunks_by_distance(#根据可视来进行选取 FIXME  将最新的可见块放入GPU然后 后面讲LRU里面所有的数据进行渲染
                    camera_position, camera_forward, max_distance=estimated_max_distance, max_chunks=max_chunks_
                )
                end_time_ = time.time()
                print(f"view {idx} _get_visible_chunks_by_distance: {end_time_ - start_time:.5f} s")
                
                # print(f"视角 {idx}: 位置 {camera_position}, 前向 {camera_forward}, 可见块数: {len(visible_chunks)}")
                start_time_ = time.time()
                bloom_system.frame_update(visible_chunks, camera_forward, camera_position) # FIXME评分函数
                end_time_ = time.time()
                print(f"view {idx} frame_update: {end_time_ - start_time_:.5f} s")
                
                # monitor_gpu_memory(f"视角{idx} frame_update后")
                
                # 获取当前GPU中的渲染数据
                start_time_ = time.time()
                rendering_data = bloom_system.get_resident_chunks_for_rendering()
                end_time_ = time.time()
                print(f"view {idx} get_resident_chunks_for_rendering: {end_time_ - start_time_:.3f} s")
                
                # monitor_gpu_memory(f"视角{idx} 获得rendering_data后")   
                if not rendering_data:
                    print(f"警告: 视角 {idx} 没有可用的渲染数据")
                    render_stats["failed_renders"] += 1
                    continue
                # monitor_gpu_memory(f"视角{idx} 创建temp_gaussian前")   
                # 创建临时GaussianModel用于渲染
                start_time_ = time.time()
                temp_gaussian = _create_temp_gaussian_model(rendering_data, scene_gaussian, render_sh_degree,idx=idx)
                # monitor_gpu_memory(f"视角{idx} 创建temp_gaussian后")   
                end_time_ = time.time()
                print(f"view {idx} _create_temp_gaussian_model: {end_time_ - start_time_:.3f} s")
                
                # 立即清理渲染数据以释放内存
                if rendering_data:
                    for key in list(rendering_data.keys()):
                        if torch.is_tensor(rendering_data[key]):
                            del rendering_data[key]
                    rendering_data.clear()
                    rendering_data = None
                monitor_gpu_memory(f"视角{idx} 清理rendering_data后")  

                
                # 执行渲染（与原始render_views.py一致）
                render_time = time.time()
                elapsed_time = render_time - start_time
                print(f"begin render time: {elapsed_time:.6f} 秒")
                start_time_ = time.time()
                render_pkg = render(camera_render, temp_gaussian, cfg, bg)
                end_time_ = time.time()
                print(f"view {idx} render: {end_time_ - start_time_:.3f} s") 
                               
                image_rendered = torch.clamp(render_pkg["render"], 0.0, 1.0)   # [3, H, W]
                
                # 立即清理渲染包中的临时数据
                if render_pkg:
                    for key in ["viewspace_points", "visibility_filter", "radii"]:
                        if key in render_pkg and torch.is_tensor(render_pkg[key]):
                            del render_pkg[key]
                    render_pkg = None
                                # monitor_gpu_memory(f"视角{idx} 渲染后")
                                

                
                # # 转换图像到CPU
                image_rendered = image_rendered.permute(1, 2, 0).cpu().numpy()
                
                render_time = time.time() - start_time
                fps = 1.0 / render_time if render_time > 0 else 0.0
                
                print(f"视角 {idx} 渲染时间: {render_time:.3f} 秒, FPS: {fps:.2f}, Camera Z: {camera_z:.2f}m")
                render_stats["render_times"].append(render_time)
                render_stats["successful_renders"] += 1
                
                # 记录到性能日志文件
                perf_log_file.write(f"{idx}\t{camera_z:.4f}\t{fps:.2f}\t{render_time:.4f}\n")
                perf_log_file.flush()
                
                # # 颜色校正
                if color_correction:
                    image_ref = read_image(view_info["image_filepath"][0], image_scale=cfg.image_scale)
                    image_rendered = color_correct(image_rendered, image_ref)
                    del image_ref  # 清理参考图像
                    

                
                # 保存图像（与原始render_views.py一致）
                image_name = os.path.basename(view_info["image_filepath"][0]).replace("jpg", "png").replace("JPG", "png")
                save_image(image_rendered, os.path.join(image_rendered_dirpath, image_name))
                
                # 更新内存统计
                memory_stats = bloom_system.get_memory_stats()
                render_stats["total_memory_usage"] += memory_stats.get('vram_usage_mb', 0)
                
                # 清理临时变量
                del image_rendered
                if temp_gaussian is not None:
                    del temp_gaussian
                    temp_gaussian = None
                
                # 清理所有临时变量
                for var in temp_vars:
                    if torch.is_tensor(var):
                        del var
                temp_vars.clear()
                
                # 强制清理GPU缓存
                clear_cuda_cache_aggressively()
                
                # if idx > 100:
                #     break
                    
            except Exception as e:
                print(f"渲染视角 {idx} 失败: {e}")
                render_stats["failed_renders"] += 1
                
                # 异常情况下的清理
                if rendering_data:
                    for key in list(rendering_data.keys()):
                        if torch.is_tensor(rendering_data[key]):
                            del rendering_data[key]
                    rendering_data.clear()
                
                if temp_gaussian is not None:
                    del temp_gaussian
                
                if render_pkg:
                    for key in list(render_pkg.keys()):
                        if torch.is_tensor(render_pkg[key]):
                            del render_pkg[key]
                    render_pkg.clear()
                
                for var in temp_vars:
                    if torch.is_tensor(var):
                        del var
                temp_vars.clear()
                
                clear_cuda_cache_aggressively()
                break
    
    # 关闭性能日志文件
    perf_log_file.close()
    print(f"\n性能日志已保存到: {performance_log_path}")
    
    # 6. 计算最终统计
    if render_stats["successful_renders"] > 0:
        render_stats["avg_render_time"] = sum(render_stats["render_times"]) / len(render_stats["render_times"])
        render_stats["avg_memory_usage"] = render_stats["total_memory_usage"] / render_stats["successful_renders"]
    
    print(f"\n=== InfoLoD渲染完成 ===")
    print(f"成功: {render_stats['successful_renders']}/{render_stats['total_views']}")
    print(f"平均渲染时间: {render_stats.get('avg_render_time', 0):.3f}s")
    print(f"平均内存使用: {render_stats.get('avg_memory_usage', 0):.1f}MB")
    
    return render_stats


def render_views_with_multilod_bloom(cfg, scene_gaussian, image_rendered_dirpath, views_info_list, 
                                    color_correction=False,  render_sh_degree=None):
    """
    使用多级LOD的InfoLoD内存管理渲染函数 - 每个视角同时渲染LOD0和LOD1
    
    Args:
        cfg: 配置对象
        scene_gaussian: 原始场景高斯模型
        image_rendered_dirpath: 渲染图像输出目录
        views_info_list: 视角信息列表
        color_correction: 是否启用颜色校正
        ply_path: PLY文件路径
        cache_dir: 缓存目录
        render_sh_degree: 渲染球谐系数阶数
    
    Returns:
        Dict: 渲染统计信息
    """
    print("=== Using Multi-LOD InfoLoD Rendering System (Both LOD0 & LOD1 per view) ===")
    
    cell_size = (0.5, 0.5, 4)
    bucket_stride = 8
    
    # 确定球谐系数阶数
    if render_sh_degree is None:
        render_sh_degree = getattr(cfg, 'render_sh_degree', 0)
    
    print(f"Rendering SH degree: {render_sh_degree}")
    
    lod_systems = create_lod_system(
         cell_size, bucket_stride, render_sh_degree
    )

    monitor_gpu_memory("Multi-LOD systems created")
    
    # 准备渲染 - 为每个LOD级别创建单独的输出目录
    lod0_output_dir = os.path.join(image_rendered_dirpath, "lod0")
    lod1_output_dir = os.path.join(image_rendered_dirpath, "lod1")
    os.makedirs(lod0_output_dir, exist_ok=True)
    os.makedirs(lod1_output_dir, exist_ok=True)
    
    device = torch.device("cuda")
    bg_color = [1, 1, 1] if cfg.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device=device)
    bg = torch.rand((3), dtype=torch.float32, device=device) if cfg.random_background else background
    
    dataset = SceneDataset(views_info_list, cfg.image_scale, cfg.scene_scale)
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=False, num_workers=4, drop_last=False)
    
    render_stats = {
        "total_views": len(views_info_list),
        "successful_renders": 0,
        "failed_renders": 0,
        "total_memory_usage": 0,
        "render_times": [],
        "lod0_render_times": [],
        "lod1_render_times": []
    }
    
    print(f"Starting dual-LOD rendering for {len(views_info_list)} views...")
    print(f"LOD0 output: {lod0_output_dir}")
    print(f"LOD1 output: {lod1_output_dir}")
    
    # 渲染每个视角
    with torch.no_grad():
        for idx, view_info in enumerate(tqdm(dataloader, desc="Dual-LOD Rendering")):
            try:
                import time
                frame_start_time = time.time()
                
                # 提取相机参数
                extrinsic = view_info["extrinsic"].squeeze(0).to(device)
                intrinsic = view_info["intrinsic"].squeeze(0).to(device)
                image_height, image_width = view_info["image_height"].item(), view_info["image_width"].item()
                camera_render = get_render_camera(image_height, image_width, extrinsic, intrinsic)
                
                camera_position = camera_render.camera_center.cpu().numpy().tolist()
                camera_forward = (-extrinsic[:3, 2]).cpu().numpy().tolist()
                
                # 根据相机参数估计覆盖范围
                estimated_max_distance = estimate_camera_coverage_distance(
                    intrinsic, extrinsic, image_width, image_height,
                    assumed_scene_depth=None,
                    ground_z=None
                )
                print(f"View {idx}: Estimated max_distance: {estimated_max_distance:.2f}m")
                
                # 准备图像名称
                image_name = os.path.basename(view_info["image_filepath"][0]).replace("jpg", "png").replace("JPG", "png")
                
                # 颜色校正参考图像（如果需要）
                image_ref = None
                if color_correction:
                    image_ref = read_image(view_info["image_filepath"][0], image_scale=cfg.image_scale)
                
                view_success = True
                
                # 渲染LOD0
                print(f"View {idx}: Rendering LOD0...")
                lod0_start_time = time.time()
                try:
                    bloom_system_lod0 = lod_systems['lod0']
                    
                    # 更新可见块
                    visible_chunks_lod0 = bloom_system_lod0._get_visible_chunks_by_distance(
                        camera_position, camera_forward, max_distance=estimated_max_distance, max_chunks=200
                    )
                    bloom_system_lod0.frame_update(visible_chunks_lod0, camera_forward, camera_position)
                    
                    # 获取渲染数据并渲染
                    rendering_data_lod0 = bloom_system_lod0.get_resident_chunks_for_rendering()
                    if rendering_data_lod0:
                        temp_gaussian_lod0 = _create_temp_gaussian_model(rendering_data_lod0, scene_gaussian, render_sh_degree, idx)
                        
                        # 执行渲染
                        render_pkg_lod0 = render(camera_render, temp_gaussian_lod0, cfg, bg)
                        image_rendered_lod0 = torch.clamp(render_pkg_lod0["render"], 0.0, 1.0)
                        
                        # 转换为numpy
                        image_rendered_lod0 = image_rendered_lod0.permute(1, 2, 0).cpu().numpy()
                        
                        # 颜色校正
                        if color_correction and image_ref is not None:
                            image_rendered_lod0 = color_correct(image_rendered_lod0, image_ref)
                            
                        render_stats["lod0_renders"] += 1
                        lod0_time = time.time() - lod0_start_time
                        render_stats["lod0_render_times"].append(lod0_time)
                        print(f"  LOD0 rendered in {lod0_time:.3f}s")
                        # 保存LOD0图像
                        save_image(image_rendered_lod0, os.path.join(lod0_output_dir, image_name))
                        # 清理LOD0资源
                        del temp_gaussian_lod0, render_pkg_lod0, image_rendered_lod0
                        for key in rendering_data_lod0.keys():
                            if torch.is_tensor(rendering_data_lod0[key]):
                                del rendering_data_lod0[key]
                        rendering_data_lod0.clear()
                        

                    else:
                        print(f"  Warning: No LOD0 rendering data for view {idx}")
                        view_success = False
                        
                except Exception as e:
                    print(f"  LOD0 rendering failed for view {idx}: {e}")
                    view_success = False
                
                # 强制清理GPU缓存
                clear_cuda_cache_aggressively()
                
                # 渲染LOD1
                print(f"View {idx}: Rendering LOD1...")
                lod1_start_time = time.time()
                try:
                    bloom_system_lod1 = lod_systems['lod1']
                    
                    # 更新可见块 - 使用相同的估计距离
                    visible_chunks_lod1 = bloom_system_lod1._get_visible_chunks_by_distance(
                        camera_position, camera_forward, max_distance=estimated_max_distance, max_chunks=120
                    )
                    bloom_system_lod1.frame_update(visible_chunks_lod1, camera_forward, camera_position)
                    
                    # 获取渲染数据并渲染
                    rendering_data_lod1 = bloom_system_lod1.get_resident_chunks_for_rendering()
                    if rendering_data_lod1:
                        temp_gaussian_lod1 = _create_temp_gaussian_model(rendering_data_lod1, scene_gaussian, render_sh_degree, idx)
                        
                        # 执行渲染
                        render_pkg_lod1 = render(camera_render, temp_gaussian_lod1, cfg, bg)
                        image_rendered_lod1 = torch.clamp(render_pkg_lod1["render"], 0.0, 1.0)
                        
                        # 转换为numpy
                        image_rendered_lod1 = image_rendered_lod1.permute(1, 2, 0).cpu().numpy()
                        
                        # 颜色校正
                        if color_correction and image_ref is not None:
                            image_rendered_lod1 = color_correct(image_rendered_lod1, image_ref)
                            
                        render_stats["lod1_renders"] += 1
                        lod1_time = time.time() - lod1_start_time
                        render_stats["lod1_render_times"].append(lod1_time)
                        print(f"  LOD1 rendered in {lod1_time:.3f}s")
                        
                        # 保存LOD1图像
                        save_image(image_rendered_lod1, os.path.join(lod1_output_dir, image_name))
                        
                        # 清理LOD1资源
                        del temp_gaussian_lod1, render_pkg_lod1, image_rendered_lod1
                        for key in rendering_data_lod1.keys():
                            if torch.is_tensor(rendering_data_lod1[key]):
                                del rendering_data_lod1[key]
                        rendering_data_lod1.clear()
                        

                    else:
                        print(f"  Warning: No LOD1 rendering data for view {idx}")
                        view_success = False
                        
                except Exception as e:
                    print(f"  LOD1 rendering failed for view {idx}: {e}")
                    view_success = False
                
                # 清理参考图像
                if image_ref is not None:
                    del image_ref
                
                # 清理相机参数
                del extrinsic, intrinsic
                
                # 统计结果
                if view_success:
                    frame_time = time.time() - frame_start_time
                    render_stats["render_times"].append(frame_time)
                    render_stats["successful_renders"] += 1
                    print(f"View {idx}: Total time {frame_time:.3f}s")
                else:
                    render_stats["failed_renders"] += 1
                
                # 强制清理GPU缓存
                clear_cuda_cache_aggressively()
                
            except Exception as e:
                print(f"Failed to render view {idx}: {e}")
                render_stats["failed_renders"] += 1
                clear_cuda_cache_aggressively()
                break
    
    # 计算统计信息
    if render_stats["successful_renders"] > 0:
        render_stats["avg_render_time"] = sum(render_stats["render_times"]) / len(render_stats["render_times"])
    if render_stats["lod0_render_times"]:
        render_stats["avg_lod0_time"] = sum(render_stats["lod0_render_times"]) / len(render_stats["lod0_render_times"])
    if render_stats["lod1_render_times"]:
        render_stats["avg_lod1_time"] = sum(render_stats["lod1_render_times"]) / len(render_stats["lod1_render_times"])
    
    print(f"\n=== Dual-LOD Rendering Complete ===")
    print(f"Success: {render_stats['successful_renders']}/{render_stats['total_views']}")
    print(f"LOD0 renders: {render_stats['lod0_renders']}")
    print(f"LOD1 renders: {render_stats['lod1_renders']}")
    print(f"Average total time: {render_stats.get('avg_render_time', 0):.3f}s")
    print(f"Average LOD0 time: {render_stats.get('avg_lod0_time', 0):.3f}s")
    print(f"Average LOD1 time: {render_stats.get('avg_lod1_time', 0):.3f}s")
    
    return render_stats


import threading
import queue
from torch.utils.data import DataLoader

def render_views_async_pipeline(cfg, scene_gaussian, image_rendered_dirpath, views_info_list, 
                                color_correction=False, render_sh_degree=None):
    """
    异步流水线渲染器：
    - Background Thread: 负责数据准备 (LOD选择, 显存管理, Tensor拼接)
    - Main Thread: 负责 GPU 渲染 (render调用, 图片保存)
    """
    print("=== 启动异步流水线渲染 (Async Pipeline) ===")
    
    # 1. 初始化部分 (与原逻辑相同)
    cell_size = (0.5, 0.5, 4)
    bucket_stride = 8
    if render_sh_degree is None:
        render_sh_degree = getattr(cfg, 'render_sh_degree', 0)
    
    lod_systems = create_lod_system(cell_size, bucket_stride, render_sh_degree)
    if lod_systems is None: return None
    
    budget_config = {
        'max_vram_mb': VRAM_BUDGET_MB,
        'max_points': 10_000_000,
        'max_upload_mb': 60000,
        'point_size_bytes': 256,
    }
    lod_selector = LODSelector(lod_systems, budget_config)
    os.makedirs(image_rendered_dirpath, exist_ok=True)
    
    device = torch.device("cuda")
    bg_color = [1, 1, 1] if cfg.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device=device)
    bg = torch.rand((3), dtype=torch.float32, device=device) if cfg.random_background else background
    
    dataset = SceneDataset(views_info_list, cfg.image_scale, cfg.scene_scale)
    # 注意：num_workers=0 因为我们在自己的线程里跑，避免多进程冲突
    dataloader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0, drop_last=False)

    # ================= 核心流水线定义 =================
    
    # 队列大小决定了预读的帧数，设置为 2 或 3 即可
    # 如果太大，会导致显存积压；太小则起不到缓冲作用
    pipeline_queue = queue.Queue(maxsize=3) 
    
    render_stats = {
        "total_views": len(views_info_list),
        "successful_renders": 0,
        "failed_renders": 0,
        "render_times": []
    }

    # --- 生产者函数 (运行在后台线程) ---
    def data_preparation_worker():
        print("[Worker] 数据准备线程启动")
        
        for idx, view_info in enumerate(tqdm(dataloader, desc="Preparing Data")):
            try:
                # 1. 提取相机参数 (CPU操作)
                extrinsic = view_info["extrinsic"].squeeze(0).to(device)
                intrinsic = view_info["intrinsic"].squeeze(0).to(device)
                image_height = view_info["image_height"].item()
                image_width = view_info["image_width"].item()
                
                # 构建渲染相机对象
                camera_render = get_render_camera(image_height, image_width, extrinsic, intrinsic)
                camera_position = camera_render.camera_center.cpu().numpy().tolist()
                camera_forward = (-extrinsic[:3, 2]).cpu().numpy().tolist()
                
                # 2. 估计距离与LOD选择 (重CPU逻辑)
                estimated_max_distance = estimate_camera_coverage_distance(
                    intrinsic, extrinsic, image_width, image_height,
                    assumed_scene_depth=None, ground_z=2.0
                )
                
                # LOD 选择
                chunk_lod_map, chunk_assignments = lod_selector.select_chunks_with_lod(
                    camera_position, camera_forward, max_distance=estimated_max_distance,
                    extrinsic=extrinsic, intrinsic=intrinsic,
                    image_width=image_width, image_height=image_height,
                    use_frustum_culling=True
                )
                
                if not chunk_assignments:
                    # 如果没有数据，放入一个空标记，让主线程处理跳过
                    pipeline_queue.put({"type": "skip", "idx": idx, "error": "No chunks selected"})
                    continue
                
                # 3. 数据收集与拼接 (Data Gathering)
                # 注意：这里我们直接在 Worker 里把 Tensor 拼好
                # PyTorch 允许跨线程传递 CUDA Tensor
                all_rendering_data = {
                    'positions': [], 'scales': [], 'rotations': [],
                    'features_dc': [], 'features_rest': [], 'opacities': []
                }
                
                # 遍历 LOD 系统收集数据
                for lod_key in sorted(chunk_lod_map.keys()):
                    chunk_ids = chunk_lod_map[lod_key]
                    if not chunk_ids: continue
                    
                    lod_system = lod_systems.get(lod_key)
                    # 更新 LRU (注意：如果 lod_system 内部有线程不安全的操作需要加锁，但通常 set/dict 是原子的)
                    lod_system.frame_update(chunk_ids, camera_forward, camera_position)
                    
                    rendering_data = lod_system.get_chunks_data_by_ids(chunk_ids)
                    if rendering_data:
                        for key in all_rendering_data.keys():
                            if key in rendering_data and rendering_data[key] is not None:
                                all_rendering_data[key].append(rendering_data[key])
                        # 立即清理局部引用
                        del rendering_data

                # 拼接数据
                combined_rendering_data = {}
                for key in all_rendering_data.keys():
                    if all_rendering_data[key]:
                        # torch.cat 是耗时操作，放在这里很合适
                        combined_rendering_data[key] = torch.cat(all_rendering_data[key], dim=0)
                    else:
                        if key == 'features_rest' and render_sh_degree == 0: continue
                        combined_rendering_data[key] = None
                
                # 4. 创建临时 Gaussian 模型
                # 这一步创建了新的对象，包含对 Tensor 的引用
                temp_gaussian = _create_temp_gaussian_model(
                    combined_rendering_data, scene_gaussian, render_sh_degree, idx
                )
                
                # 清理中间变量，防止 Worker 显存占用过高
                del all_rendering_data, combined_rendering_data
                
                # 5. 准备其他主线程需要的数据
                image_name = os.path.basename(view_info["image_filepath"][0]).replace("jpg", "png").replace("JPG", "png")
                
                # 将准备好的数据包放入队列
                # 队列满时会阻塞在这里，实现了"背压"(Backpressure)，防止CPU跑太快把显存撑爆
                render_package = {
                    "type": "render",
                    "idx": idx,
                    "camera_render": camera_render,
                    "temp_gaussian": temp_gaussian,
                    "image_name": image_name,
                    "view_info_path": view_info["image_filepath"][0], # 用于读取Ref图
                    "extrinsic": extrinsic, # 用于清理
                    "intrinsic": intrinsic
                }
                pipeline_queue.put(render_package)
                
            except Exception as e:
                print(f"[Worker] Error preparing view {idx}: {e}")
                pipeline_queue.put({"type": "error", "idx": idx, "error": str(e)})

        # 循环结束，放入结束标记
        pipeline_queue.put(None)
        print("[Worker] 所有数据准备完毕")

    # --- 启动后台线程 ---
    worker_thread = threading.Thread(target=data_preparation_worker)
    worker_thread.start()
    
    # ================= 消费者循环 (主线程) =================
    
    import time
    
    while True:
        # 从队列获取数据
        # 如果 Worker 还没准备好，这里会等待；如果 Worker 很快，这里直接取走
        try:
            item = pipeline_queue.get(timeout=60) # 60秒超时防止死锁
        except queue.Empty:
            if not worker_thread.is_alive():
                print("Worker thread died unexpectedly.")
                break
            continue

        if item is None: # 结束标记
            break
            
        if item["type"] == "skip":
            print(f"Skipping view {item['idx']}: {item['error']}")
            render_stats["failed_renders"] += 1
            continue
            
        if item["type"] == "error":
            print(f"Error in view {item['idx']}: {item['error']}")
            render_stats["failed_renders"] += 1
            continue

        # === 执行渲染 (GPU 密集型) ===
        idx = item["idx"]
        frame_start = time.time()
        
        try:
            temp_gaussian = item["temp_gaussian"]
            camera_render = item["camera_render"]
            
            # 渲染调用
            # 由于数据已经在Worker里准备好并上传到GPU(在_create_temp_gaussian_model里)，这里只有绘制开销
            render_pkg = render(camera_render, temp_gaussian, cfg, bg)
            image_rendered = torch.clamp(render_pkg["render"], 0.0, 1.0)
            
            # 保存图像
            image_rendered = image_rendered.permute(1, 2, 0).cpu().numpy()
            
            # 颜色校正 (如果在主线程做比较安全，因为涉及到磁盘IO读取Ref图)
            if color_correction:
                image_ref = read_image(item["view_info_path"], image_scale=cfg.image_scale)
                image_rendered = color_correct(image_rendered, image_ref)
                del image_ref
            
            save_image(image_rendered, os.path.join(image_rendered_dirpath, item["image_name"]))
            
            # 统计时间
            render_duration = time.time() - frame_start
            print(f"View {idx} Rendered in {render_duration:.3f}s (Async Pipeline)")
            render_stats["render_times"].append(render_duration)
            render_stats["successful_renders"] += 1

            # === 资源清理 ===
            # 非常重要：在主线程渲染完后清理资源
            del temp_gaussian
            del render_pkg
            del image_rendered
            del item["camera_render"]
            del item["extrinsic"]
            del item["intrinsic"]
            
            # 显存清理：在流水线模式下，不要每帧都 aggressively clear
            # 因为 Worker 可能正在后台分配下一帧的内存
            # 建议：每 N 帧清理一次，或者依赖 Python 的引用计数自动回收
            if idx % 10 == 0:
                clear_cuda_cache_aggressively()
                
        except Exception as e:
            print(f"Main thread render failed for view {idx}: {e}")
            render_stats["failed_renders"] += 1
        finally:
            # 标记该任务完成，以便队列计数（如果用了 join）
            pipeline_queue.task_done()

    # 等待线程完全结束
    worker_thread.join()
    
    # 打印最终统计
    if render_stats["successful_renders"] > 0:
        render_stats["avg_render_time"] = sum(render_stats["render_times"]) / len(render_stats["render_times"])
    
    print("\n=== Async Pipeline Rendering Complete ===")
    print(f"Avg Time: {render_stats.get('avg_render_time', 0):.3f}s")
    
    return render_stats

def render_views_with_adaptive_multilod(cfg, scene_gaussian, image_rendered_dirpath, views_info_list, 
                                        color_correction=True, render_sh_degree=None, cell_size=(1.0, 1.0, 1.0)):
    """
    Multi-LOD rendering with adaptive LOD selection strategy
    Uses two-phase allocation: Phase A (distance-based) + Phase B (cost-benefit refinement)
    
    Args:
        cell_size: Cell size for spatial partition (x, y, z), should match the partition settings
    """
    print("=== Multi-LOD InfoLoD Rendering with Adaptive Selection ===")
    monitor_gpu_memory("Multi-LOD initialization")
    
    # cell_size = (1.0, 1.0, 1.0)#要和分块的时候一致
    bucket_stride = 8
    
    # Determine SH degree
    if render_sh_degree is None:
        render_sh_degree = getattr(cfg, 'render_sh_degree', 3)
    
    print(f"Rendering SH degree: {render_sh_degree}")
    low_vram_safe_mode = bool(getattr(cfg, 'low_vram_safe_mode', False))
    low_vram_wait_timeout_s = getattr(cfg, 'low_vram_wait_timeout_s', 0.2)
    frame_pipeline_mode = bool(getattr(cfg, 'frame_pipeline_mode', True))
    print(
        f"Low VRAM safe mode: {'ON' if low_vram_safe_mode else 'OFF'}"
        f" (wait_timeout={low_vram_wait_timeout_s}s)"
    )
    print(f"Frame pipeline mode: {'ON' if frame_pipeline_mode else 'OFF'}")
    
    # Create LOD systems
    lod_systems = create_lod_system(cell_size, bucket_stride, render_sh_degree)
    # print(f" total {len(lod_systems)} LOD systems ")
    
    if lod_systems is None:
        print("Error: Failed to create LOD systems")
        return None
    
    monitor_gpu_memory("Multi-LOD systems created")
    
    # Initialize LOD selector with budget configuration
    budget_config = {
        'max_vram_mb': VRAM_BUDGET_MB,
        'max_points': 10_000_00000,
        'max_upload_mb': 6000,
        'point_size_bytes': 200*(render_sh_degree+1),
    }
    
    lod_selector = LODSelector(lod_systems, budget_config)
    
    # Prepare rendering - single output directory with adaptive LOD
    os.makedirs(image_rendered_dirpath, exist_ok=True)
    
    # 创建性能记录文件
    performance_log_path = os.path.join(os.path.dirname(image_rendered_dirpath), "render_performance.txt")
    fps_path = os.path.dirname(image_rendered_dirpath)
    
    perf_log_file = open(performance_log_path, 'w', encoding='utf-8')
    perf_log_file.write(
        "Frame_ID\tCamera_Z\tFrame_FPS\tFrame_Time(s)\tCPU_Prep(ms)\tGPU_Render(ms)\tGPU_Wait(ms)\tSave(ms)\n"
    )
    perf_log_file.flush()
    
    device = torch.device("cuda")
    bg_color = [1, 1, 1] if cfg.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device=device)
    bg = torch.rand((3), dtype=torch.float32, device=device) if cfg.random_background else background
    
    dataset = SceneDataset(views_info_list, cfg.image_scale, cfg.scene_scale)
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=False, num_workers=4, drop_last=False)
    
    render_stats = {
        "total_views": len(views_info_list),
        "successful_renders": 0,
        "failed_renders": 0,
        "timed_successful_renders": 0,
        "render_times": [],
        "cpu_prep_times": [],
        "gpu_render_times_ms": [],
        "gpu_wait_times_ms": [],
        "save_times_ms": [],
        "frame_e2e_times": [],
        "frame_interval_times": [],
        "lod_distribution": {f'lod{i}': 0 for i in range(len(lod_systems))},
        "avg_chunks_per_lod": {f'lod{i}': [] for i in range(len(lod_systems))},
    }
    
    print(f"Starting adaptive multi-LOD rendering for {len(views_info_list)} views...")
    warmup_frames = 5
    print(f"Timing warmup frames: first {warmup_frames} frames are excluded from all timing statistics")
    
    reuse_gaussian = GaussianModel(render_sh_degree)
    reuse_gaussian_buffers = [GaussianModel(render_sh_degree), GaussianModel(render_sh_degree)]
    empty_rest_cache = {}  # (N, device) -> empty (N,0,3)

    def bind_reuse(reuse_gaussian, combined, render_sh_degree):
        reuse_gaussian._xyz = combined["positions"]
        reuse_gaussian._features_dc = combined["features_dc"]
        reuse_gaussian._opacity = combined["opacities"]
        reuse_gaussian._scaling = combined.get("scales", reuse_gaussian._scaling)
        reuse_gaussian._rotation = combined.get("rotations", reuse_gaussian._rotation)

        if render_sh_degree == 0:
            n = reuse_gaussian._xyz.shape[0]
            dev = reuse_gaussian._xyz.device
            key = (n, dev)
            if key not in empty_rest_cache:
                empty_rest_cache[key] = torch.empty((n, 0, 3), device=dev, dtype=torch.float32)
            reuse_gaussian._features_rest = empty_rest_cache[key]
        else:
            reuse_gaussian._features_rest = combined["features_rest"]
            # print(f"  Features_rest : {reuse_gaussian._features_rest}")

        return reuse_gaussian
    
    def bind_reuse0(reuse_gaussian, combined, render_sh_degree):
        # 1. 获取所有需要的 Tensor 引用
        xyz = combined["positions"]
        features_dc = combined["features_dc"]
        opacities = combined["opacities"]
        # 注意：如果 combined 里没有 scales，就用原来的，但前提是长度必须对齐
        scales = combined.get("scales", reuse_gaussian._scaling)
        rotations = combined.get("rotations", reuse_gaussian._rotation)
        print(f"  Original points count: {xyz.shape[0]}")
        # -----------------------------------------------------------
        # [优化核心]：过滤逻辑开始
        # -----------------------------------------------------------
        
        # 参数设置 (根据 Matrix City 场景调整)
        # 1. 不透明度阈值 (Opacity Threshold)
        # 标准 3DGS 即使是 0.05 以下也会剔除。
        # sigmoid(x) > 0.05  <==>  x > log(0.05 / 0.95) ≈ -2.944
        min_opacity_logit = -2.944

        # 2. 尺寸阈值 (Scale Threshold)
        # 动态根据场景大小设置，为场景最大维度的10%
        # exp(x) < max_scale_world  <==>  x < log(max_scale_world)
        max_scale_world = 0.2  # 使用外部计算的动态值
        max_scale_log = math.log(max_scale_world)
        
        # 打印过滤参数（仅第一次）
        if not hasattr(bind_reuse, '_params_printed'):
            print(f"  [Filter] Opacity threshold: {min_opacity_logit:.3f}")
            print(f"  [Filter] Max scale (world): {max_scale_world:.2f} (log: {max_scale_log:.3f})")
            bind_reuse._params_printed = True

        with torch.no_grad():
            # A. 透明度过滤：保留不透明度足够大的点
            # opacities 通常是 [N, 1]
            mask_opacity = opacities.squeeze() > min_opacity_logit

            # B. 尺寸过滤：剔除巨大的高斯球 (防止填爆 MX450)
            # scales 通常是 [N, 3] 的 Log 形式
            # 只要 xyz 三个轴里最大的那个轴超过了阈值，就认为它太大了
            # torch.max(scales, dim=1).values 拿到每个点最大的轴长(log)
            mask_scale = torch.max(scales, dim=1).values < max_scale_log

            # C. 组合掩码 (且的关系)
            valid_mask = mask_opacity & mask_scale

            # D. [可选] 如果你想更激进，可以随机丢弃 20% 的点来测试 FPS
            # mask_random = torch.rand_like(opacities.squeeze()) > 0.2
            # valid_mask = valid_mask & mask_random

        # 3. 应用过滤：只保留 valid_mask 为 True 的数据
        # 注意：所有属性必须同时 slice，保证索引对齐
        reuse_gaussian._xyz = xyz[valid_mask]
        reuse_gaussian._features_dc = features_dc[valid_mask]
        reuse_gaussian._opacity = opacities[valid_mask]
        reuse_gaussian._scaling = scales[valid_mask]
        reuse_gaussian._rotation = rotations[valid_mask]
        print(f"  Filtered points count: {reuse_gaussian._xyz.shape[0]}")
        # -----------------------------------------------------------
        # [优化结束]
        # -----------------------------------------------------------

        # 处理 features_rest (SH 高阶系数)
        if render_sh_degree == 0:
            # 这里 n 已经是过滤后的大小了
            n = reuse_gaussian._xyz.shape[0]
            dev = reuse_gaussian._xyz.device
            key = (n, dev)
            if key not in empty_rest_cache:
                empty_rest_cache[key] = torch.empty((n, 0, 3), device=dev, dtype=torch.float32)
            reuse_gaussian._features_rest = empty_rest_cache[key]
        else:
            # 如果需要高阶 SH，也要记得过滤！
            reuse_gaussian._features_rest = combined["features_rest"][valid_mask]

        return reuse_gaussian    
    
    
    def prepare_frame(idx, view_info):
        is_timed_frame = idx >= warmup_frames

        extrinsic = view_info["extrinsic"].squeeze(0).to(device)
        intrinsic = view_info["intrinsic"].squeeze(0).to(device)
        image_height = view_info["image_height"].item()
        image_width = view_info["image_width"].item()
        camera_render = get_render_camera(image_height, image_width, extrinsic, intrinsic)

        camera_position = camera_render.camera_center.cpu().numpy().tolist()
        camera_forward = (-extrinsic[:3, 2]).cpu().numpy().tolist()
        camera_z = camera_position[2]

        print(f"\n--- View {idx} ---")
        print(f"  Camera Z: {camera_z:.2f}m")

        estimated_max_distance = estimate_camera_coverage_distance(
            intrinsic, extrinsic, image_width, image_height,
            assumed_scene_depth=None,
            ground_z=2.0
        )
        print(f"  Estimated max_distance: {estimated_max_distance:.2f}m")

        if not frame_pipeline_mode:
            torch.cuda.synchronize()
        frame_start_time = time.time()
        tmp_time = time.time()

        chunk_lod_map, chunk_assignments = lod_selector.select_chunks_with_lod(
            camera_position, camera_forward, max_distance=estimated_max_distance,
            extrinsic=extrinsic, intrinsic=intrinsic,
            image_width=image_width, image_height=image_height,
            use_frustum_culling=True
        )
        count_time = time.time()
        print(f"time select_chunks_with_lod : {count_time - tmp_time:.6f}")

        if not chunk_assignments:
            print(f"Warning: No chunks selected for view {idx}")
            render_stats["failed_renders"] += 1
            return None

        data_collection_start = time.time()
        all_rendering_data = {
            'positions': [],
            'scales': [],
            'rotations': [],
            'features_dc': [],
            'features_rest': [],
            'opacities': []
        }
        total_chunks_loaded = 0
        gather_start = time.time()

        for lod_key in sorted(chunk_lod_map.keys()):
            lod_iter_start = time.time()
            chunk_ids = chunk_lod_map[lod_key]
            if not chunk_ids:
                continue

            lod_system = lod_systems.get(lod_key)
            if lod_system is None:
                print(f"  Warning: LOD system '{lod_key}' not found, skipping")
                continue

            frame_update_start = time.time()
            lod_system.frame_update(chunk_ids, camera_forward, camera_position)
            frame_update_time = (time.time() - frame_update_start) * 1000
            print(f"  [{lod_key}] frame_update: {frame_update_time:.2f}ms")

            get_data_start = time.time()
            rendering_data = lod_system.get_chunks_data_by_ids_safe(
                chunk_ids,
                wait_for_ready=low_vram_safe_mode,
                timeout_s=low_vram_wait_timeout_s,
            )
            get_data_time = (time.time() - get_data_start)
            print(f"  [{lod_key}] get_chunks_data_by_ids: {get_data_time:.2f}ms")

            if rendering_data:
                append_start = time.time()
                for key in all_rendering_data.keys():
                    if key in rendering_data and rendering_data[key] is not None:
                        all_rendering_data[key].append(rendering_data[key])
                append_time = (time.time() - append_start)
                print(f"  [{lod_key}] data append: {append_time:.2f}ms")

                total_chunks_loaded += len(chunk_ids)
                render_stats["avg_chunks_per_lod"][lod_key].append(len(chunk_ids))

                cleanup_start = time.time()
                for key in list(rendering_data.keys()):
                    if torch.is_tensor(rendering_data[key]):
                        del rendering_data[key]
                rendering_data.clear()
                cleanup_time = (time.time() - cleanup_start)
                print(f"  [{lod_key}] cleanup: {cleanup_time:.2f}ms")

                lod_iter_time = (time.time() - lod_iter_start)
                print(f"  [{lod_key}] total iteration: {lod_iter_time:.2f}ms, chunks: {len(chunk_ids)}")
            else:
                print(f"  Warning: No rendering data for LOD '{lod_key}' in view {idx}")

        gather_time = (time.time() - gather_start)
        print(f"  [Data Collection] Step1 (gather from all LODs): {gather_time:.2f}ms")

        concat_start = time.time()
        combined_rendering_data = {}
        for key in all_rendering_data.keys():
            if all_rendering_data[key]:
                combined_rendering_data[key] = torch.cat(all_rendering_data[key], dim=0)
            else:
                if key == 'features_rest' and render_sh_degree == 0:
                    continue
                combined_rendering_data[key] = None

        concat_time = (time.time() - concat_start) * 1000
        print(f"  [Data Collection] Step2 (concatenate): {concat_time:.2f}ms")

        data_collection_time = (time.time() - data_collection_start) * 1000
        print(f"  [Data Collection] Total: {data_collection_time:.2f}ms")

        if combined_rendering_data.get('positions') is None:
            print(f"Warning: No rendering data for view {idx}")
            render_stats["failed_renders"] += 1
            return None

        print(f"  Combined: {combined_rendering_data['positions'].shape[0]} points from {total_chunks_loaded} chunks")
        point_filter_start = time.time()
        num_points_before_filter = combined_rendering_data["positions"].shape[0]
        combined_rendering_data, point_frustum_mask = filter_points_by_frustum(
            combined_rendering_data,
            extrinsic,
            intrinsic,
            image_width,
            image_height,
            margin=0.1,
        )
        num_points_after_filter = combined_rendering_data["positions"].shape[0]
        point_filter_ratio = (
            num_points_after_filter / num_points_before_filter * 100.0
            if num_points_before_filter > 0 else 0.0
        )
        print(
            f"  [Point Frustum] kept {num_points_after_filter:,}/{num_points_before_filter:,} "
            f"points ({point_filter_ratio:.1f}%) in {(time.time() - point_filter_start) * 1000:.2f}ms"
        )
        del point_frustum_mask

        if num_points_after_filter == 0:
            print(f"Warning: Point frustum filter removed all points for view {idx}")
            render_stats["failed_renders"] += 1
            return None

        count_time = time.time()
        print("pre_data_time :", count_time - tmp_time)

        image_name = os.path.basename(view_info["image_filepath"][0]).replace("jpg", "png").replace("JPG", "png")
        return {
            "idx": idx,
            "is_timed_frame": is_timed_frame,
            "frame_start_time": frame_start_time,
            "camera_z": camera_z,
            "camera_render": camera_render,
            "camera_position": camera_position,
            "camera_forward": camera_forward,
            "extrinsic": extrinsic,
            "intrinsic": intrinsic,
            "image_height": image_height,
            "image_width": image_width,
            "image_name": image_name,
            "image_filepath": view_info["image_filepath"][0],
            "combined_rendering_data": combined_rendering_data,
        }

    def submit_frame(prepared, gaussian_buffer):
        submit_start = time.time()
        temp_gaussian = bind_reuse(gaussian_buffer, prepared["combined_rendering_data"], render_sh_degree)
        temp_gaussian.active_sh_degree = render_sh_degree
        monitor_gpu_memory("created temp_gaussian ")
        print("create_model_time :", time.time() - submit_start)

        num_gaussians_in_memory = temp_gaussian.get_xyz.shape[0]
        print(f"  [Gaussians] In memory: {num_gaussians_in_memory:,} points")

        cpu_prep_time = time.time() - prepared["frame_start_time"]
        start_evt = torch.cuda.Event(enable_timing=True)
        end_evt = torch.cuda.Event(enable_timing=True)
        start_evt.record()
        t0 = time.time()
        render_pkg = render(prepared["camera_render"], temp_gaussian, cfg, bg, need_grad=False)
        end_evt.record()
        t1 = time.time()
        cpu_launch_time = t1 - t0
        t_list.append(cpu_launch_time)
        fps_list.append(1.0 / cpu_launch_time if cpu_launch_time > 0 else 0.0)

        return {
            "prepared": prepared,
            "temp_gaussian": temp_gaussian,
            "render_pkg": render_pkg,
            "num_gaussians_in_memory": num_gaussians_in_memory,
            "cpu_prep_time": cpu_prep_time,
            "cpu_launch_time": cpu_launch_time,
            "start_evt": start_evt,
            "end_evt": end_evt,
        }

    def finalize_frame(submitted, last_finalize_time):
        prepared = submitted["prepared"]
        render_pkg = submitted["render_pkg"]

        gpu_wait_start = time.time()
        torch.cuda.synchronize()
        gpu_wait_time = time.time() - gpu_wait_start
        gpu_render_ms = submitted["start_evt"].elapsed_time(submitted["end_evt"])
        finalize_time = time.time()
        frame_latency = finalize_time - prepared["frame_start_time"]

        if prepared["is_timed_frame"]:
            t_e2e_list.append(frame_latency)

        print(f"  Frame latency (E2E): {frame_latency*1000:.2f}ms, FPS: {1/frame_latency:.2f}")
        print(
            f"  [Timing] CPU prep: {submitted['cpu_prep_time']*1000:.2f}ms | "
            f"GPU render: {gpu_render_ms:.2f}ms | "
            f"GPU wait: {gpu_wait_time*1000:.2f}ms | "
            f"CPU launch: {submitted['cpu_launch_time']*1000:.2f}ms"
        )

        frame_fps = 1.0 / frame_latency if frame_latency > 0 else 0.0
        render_stats["successful_renders"] += 1
        if prepared["is_timed_frame"]:
            render_stats["timed_successful_renders"] += 1
            render_stats["render_times"].append(submitted["cpu_launch_time"])
            render_stats["cpu_prep_times"].append(submitted["cpu_prep_time"])
            render_stats["gpu_render_times_ms"].append(gpu_render_ms)
            render_stats["gpu_wait_times_ms"].append(gpu_wait_time * 1000.0)
            render_stats["frame_e2e_times"].append(frame_latency)
            if last_finalize_time is not None:
                render_stats["frame_interval_times"].append(finalize_time - last_finalize_time)
            perf_log_file.write(
                f"{prepared['idx']}\t{abs(prepared['camera_z']):.4f}\t{frame_fps:.4f}\t{frame_latency:.4f}\t"
                f"{submitted['cpu_prep_time']*1000:.3f}\t{gpu_render_ms:.3f}\t{gpu_wait_time*1000:.3f}\t"
            )
            perf_log_file.flush()

        print(f"  Render time: {frame_latency:.3f}s, FPS: {frame_fps:.4f}")

        if "visibility_filter" in render_pkg:
            num_visible_gaussians = render_pkg["visibility_filter"].sum().item()
            visibility_ratio = (
                num_visible_gaussians / submitted["num_gaussians_in_memory"] * 100
                if submitted["num_gaussians_in_memory"] > 0 else 0
            )
            print(f"  [Gaussians] Visible: {num_visible_gaussians:,} points ({visibility_ratio:.1f}% of loaded)")
        else:
            print(f"  [Gaussians] Visible: N/A (visibility_filter not available)")

        image_rendered = torch.clamp(render_pkg["render"], 0.0, 1.0)
        monitor_gpu_memory(f"\n--- View {prepared['idx']} --- monitor_gpu_memory ")

        for key in ["viewspace_points", "visibility_filter", "radii"]:
            if key in render_pkg and torch.is_tensor(render_pkg[key]):
                del render_pkg[key]
        render_pkg.clear()

        image_rendered = image_rendered.permute(1, 2, 0).cpu().numpy()

        # Temporarily disable color correction and image saving while validating
        # the pipeline timing metrics; this keeps E2E latency focused on prepare
        # and render behavior instead of post-processing / disk I/O.
        # if color_correction:
        #     image_ref = read_image(prepared["image_filepath"], image_scale=cfg.image_scale)
        #     image_rendered = color_correct(image_rendered, image_ref)
        #     del image_ref
        #
        # save_start = time.time()
        # save_path = os.path.join(image_rendered_dirpath, prepared["image_name"])
        # save_image(image_rendered, save_path)
        # save_time_ms = (time.time() - save_start) * 1000.0
        # if prepared["is_timed_frame"]:
        #     render_stats["save_times_ms"].append(save_time_ms)
        #     perf_log_file.write(f"{save_time_ms:.3f}\n")
        #     perf_log_file.flush()
        # print(f"  Saved rendered image: {save_path}", "idx ", prepared["idx"])
        # print(f"  [Timing] Save image: {save_time_ms:.2f}ms")
        save_time_ms = 0.0
        if prepared["is_timed_frame"]:
            render_stats["save_times_ms"].append(save_time_ms)
            perf_log_file.write(f"{save_time_ms:.3f}\n")
            perf_log_file.flush()

        del submitted["temp_gaussian"], image_rendered
        del prepared["combined_rendering_data"], prepared["extrinsic"], prepared["intrinsic"]
        if (not frame_pipeline_mode) or (prepared["idx"] % 10 == 0):
            clear_cuda_cache_aggressively()
        monitor_gpu_memory("del variables and cleared cache ")
        return finalize_time

    t_list = []
    fps_list = []
    t_e2e_list = []
    total_render_loop_start = None
    last_finalize_time = None
    monitor_gpu_memory("lod_systems finish  ")

    with torch.no_grad():
        progress_iter = iter(enumerate(tqdm(dataloader, desc="Adaptive Multi-LOD Rendering")))

        def next_prepared_frame():
            nonlocal total_render_loop_start
            while True:
                try:
                    next_idx, next_view_info = next(progress_iter)
                except StopIteration:
                    return None
                if next_idx >= warmup_frames and total_render_loop_start is None:
                    total_render_loop_start = time.time()
                prepared = prepare_frame(next_idx, next_view_info)
                if prepared is not None:
                    return prepared

        prepared_current = next_prepared_frame()
        while prepared_current is not None:
            gaussian_buffer = (
                reuse_gaussian_buffers[prepared_current["idx"] % 2]
                if frame_pipeline_mode else reuse_gaussian
            )
            submitted = submit_frame(prepared_current, gaussian_buffer)
            prepared_next = None
            if frame_pipeline_mode:
                prepared_next = next_prepared_frame()
            finalize_time = finalize_frame(submitted, last_finalize_time)
            last_finalize_time = finalize_time
            if not frame_pipeline_mode:
                prepared_next = next_prepared_frame()
            prepared_current = prepared_next
            
    if total_render_loop_start is None:
        total_render_loop_time = 0.0
    else:
        total_render_loop_time = time.time() - total_render_loop_start
    t = np.array(t_list[warmup_frames:])
    fps = 1.0 / t.mean() if t.size > 0 else 0.0
    t_e2e_list_np = np.array(t_e2e_list)
    print(f'Test FPS: \033[1;35m {fps:.5f}\033[0m')
    print("mean frame latency ", t_e2e_list_np.mean() if t_e2e_list_np.size > 0 else 0.0)
    # 关闭性能日志文件
    perf_log_file.close()
    print(f"\n性能日志已保存到: {performance_log_path}")
    
    fps_file_path = os.path.join(fps_path, "fps_timing.txt")
    with open(fps_file_path, 'w') as f:
        f.write("Frame\tTime(s)\tFPS\n")
        f.write("-" * 40 + "\n")
        for idx, (t, fps) in enumerate(zip(t_list, fps_list)):
            if idx >= warmup_frames:
                f.write(f"{idx}\t{t:.6f}\t{fps:.2f}\n")
        f.write("-" * 40 + "\n")
        f.write(f"\nStatistics (excluding first {warmup_frames} frames):\n")
        if len(t_list) > warmup_frames:
            t_array = np.array(t_list[warmup_frames:])
            fps_array = np.array(fps_list[warmup_frames:])
            f.write(f"Average Time: {t_array.mean():.6f}s\n")
            f.write(f"Average FPS: {fps_array.mean():.2f}\n")
            f.write(f"Min FPS: {fps_array.min():.2f}\n")
            f.write(f"Max FPS: {fps_array.max():.2f}\n")
        else:
            f.write("Not enough timed frames.\n")
    
    # Compute statistics
    if render_stats["timed_successful_renders"] > 0:
        render_stats["avg_render_time"] = sum(render_stats["render_times"]) / len(render_stats["render_times"])
    if render_stats["cpu_prep_times"]:
        render_stats["avg_cpu_prep_time"] = sum(render_stats["cpu_prep_times"]) / len(render_stats["cpu_prep_times"])
    if render_stats["gpu_render_times_ms"]:
        render_stats["avg_gpu_render_time_ms"] = sum(render_stats["gpu_render_times_ms"]) / len(render_stats["gpu_render_times_ms"])
    if render_stats["gpu_wait_times_ms"]:
        render_stats["avg_gpu_wait_time_ms"] = sum(render_stats["gpu_wait_times_ms"]) / len(render_stats["gpu_wait_times_ms"])
    if render_stats["save_times_ms"]:
        render_stats["avg_save_time_ms"] = sum(render_stats["save_times_ms"]) / len(render_stats["save_times_ms"])
    if render_stats["frame_e2e_times"]:
        render_stats["avg_frame_e2e_time"] = sum(render_stats["frame_e2e_times"]) / len(render_stats["frame_e2e_times"])
        render_stats["avg_frame_fps"] = 1.0 / render_stats["avg_frame_e2e_time"]
    if render_stats["frame_interval_times"]:
        render_stats["avg_frame_interval_time"] = sum(render_stats["frame_interval_times"]) / len(render_stats["frame_interval_times"])
        render_stats["avg_frame_interval_fps"] = 1.0 / render_stats["avg_frame_interval_time"]
    if render_stats["timed_successful_renders"] > 0 and total_render_loop_time > 0:
        render_stats["throughput_fps"] = render_stats["timed_successful_renders"] / total_render_loop_time
    render_stats["total_render_loop_time"] = total_render_loop_time

    print("\n=== Timing Summary ===")
    print(f"Total render loop time (from frame {warmup_frames}): {total_render_loop_time:.3f}s")
    if "avg_frame_e2e_time" in render_stats:
        print(
            f"Average frame E2E latency: {render_stats['avg_frame_e2e_time']*1000:.2f}ms "
            f"({render_stats['avg_frame_fps']:.2f} FPS)"
        )
    if "avg_frame_interval_time" in render_stats:
        print(
            f"Average frame interval (throughput): {render_stats['avg_frame_interval_time']*1000:.2f}ms "
            f"({render_stats['avg_frame_interval_fps']:.2f} FPS)"
        )
    if "throughput_fps" in render_stats:
        print(f"Overall throughput: {render_stats['throughput_fps']:.2f} views/s")
    if "avg_cpu_prep_time" in render_stats:
        print(f"Average CPU prep: {render_stats['avg_cpu_prep_time']*1000:.2f}ms")
    if "avg_gpu_render_time_ms" in render_stats:
        print(f"Average GPU render: {render_stats['avg_gpu_render_time_ms']:.2f}ms")
    if "avg_gpu_wait_time_ms" in render_stats:
        print(f"Average GPU wait: {render_stats['avg_gpu_wait_time_ms']:.2f}ms")
    if "avg_save_time_ms" in render_stats:
        print(f"Average save time: {render_stats['avg_save_time_ms']:.2f}ms")
        
        # Average chunks per LOD
        for lod_key in render_stats["avg_chunks_per_lod"]:
            chunks_list = render_stats["avg_chunks_per_lod"][lod_key]
            if chunks_list:
                render_stats["avg_chunks_per_lod"][lod_key] = sum(chunks_list) / len(chunks_list)
            else:
                render_stats["avg_chunks_per_lod"][lod_key] = 0
    
    print(f"\n=== Adaptive Multi-LOD Rendering Complete ===")
    print(f"Success: {render_stats['successful_renders']}/{render_stats['total_views']}")
    print(f"Timed Success: {render_stats['timed_successful_renders']}/{max(render_stats['total_views'] - warmup_frames, 0)}")
    print(f"Average render time: {render_stats.get('avg_render_time', 0):.3f}s")
    print(f"\nAverage chunks per LOD:")
    # for lod_key, avg_chunks in render_stats["avg_chunks_per_lod"].items():
    #     if avg_chunks > 0:
    #         print(f"  {lod_key.upper()}: {avg_chunks:.1f} chunks")

    
    
    return render_stats


def select_lod_level(camera_position, lod_systems, view_idx=0):
    """
    选择合适的LOD级别
    
    Args:
        camera_position: 相机位置
        lod_systems: LOD系统字典
        view_idx: 视角索引
    
    Returns:
        selected_lod: 选定的LOD级别字符串
        reason: 选择原因
    """
    # 简单的LOD选择策略
    # 可以根据相机距离、视角变化速度、GPU内存使用情况等进行选择
    
    # 示例策略：根据视角索引交替使用不同LOD（用于测试）
    if view_idx % 3 == 0:  # 每3帧使用一次LOD1
        return 'lod1', 'periodic_downsampling'
    else:
        return 'lod0', 'default_quality'
    
    # 更复杂的策略可以基于：
    # 1. 相机移动速度
    # 2. 场景复杂度
    # 3. GPU内存压力
    # 4. 帧率要求


def estimate_camera_coverage_distance(intrinsic, extrinsic, image_width, image_height, 
                                      assumed_scene_depth=None, ground_z=None):
    """
    根据相机内外参估计相机的拍摄覆盖范围（max_distance）
    
    Args:
        intrinsic: 相机内参矩阵 (3x3) - [fx, 0, cx; 0, fy, cy; 0, 0, 1]
        extrinsic: 相机外参矩阵 (4x4) - world to camera transform
        image_width: 图像宽度（像素）
        image_height: 图像高度（像素）
        assumed_scene_depth: 假设的场景深度（米），如果为None则根据相机高度估计
        ground_z: 地面Z坐标，如果为None则假设为0
    
    Returns:
        max_distance: 估计的最大可见距离（米）
    """
    if isinstance(intrinsic, torch.Tensor):
        intrinsic = intrinsic.cpu().numpy()
    if isinstance(extrinsic, torch.Tensor):
        extrinsic = extrinsic.cpu().numpy()
    
    # 从内参提取焦距和主点
    fx = intrinsic[0, 0]
    fy = intrinsic[1, 1]
    cx = intrinsic[0, 2]
    cy = intrinsic[1, 2]
    
    # 从外参提取相机位置（C = -R^T * t）
    R = extrinsic[:3, :3]
    t = extrinsic[:3, 3]
    camera_position = -R.T @ t
    camera_height = camera_position[2]
    print(f"Camera height (Z): {camera_height:.2f}m")
    # 如果未指定地面高度，假设为0
    if ground_z is None:
        ground_z = 0.0
    
    height_above_ground = ground_z - camera_height# 因为z的方向是向下的
    print(f"Height above ground: {height_above_ground:.2f}m")
    # 如果未指定场景深度，根据相机高度估计
    if assumed_scene_depth is None:
        # 对于俯视相机，场景深度约等于相机高度
        assumed_scene_depth = max(abs(height_above_ground), 0.5)  # 至少0.5米

    # 计算视场角（FOV）
    fov_horizontal = 2 * np.arctan(image_width / (2 * fx))
    fov_vertical = 2 * np.arctan(image_height / (2 * fy))
    
    # 接近水平视角，使用假设深度
    ground_distance = assumed_scene_depth
    print(f"Assumed ground distance: {ground_distance:.2f}m")
    
    # 考虑视场角，计算视锥最远点的距离
    half_fov = max(fov_horizontal, fov_vertical) / 2
    
    # 视锥边缘到中心的额外距离
    fov_extension = ground_distance * np.tan(half_fov)
    
    # 最大覆盖距离 = 地面距离 + 视场扩展 + 安全余量
    max_distance = ground_distance + fov_extension * 2.0  # 2.0为安全系数
    
    # 额外考虑对角线方向
    diagonal_fov = np.sqrt(fov_horizontal**2 + fov_vertical**2)
    diagonal_distance = ground_distance * np.tan(diagonal_fov / 2)
    max_distance = max(max_distance, diagonal_distance)
    
    return float(max_distance)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="InfoLoD Rendering Script")
    parser.add_argument("--optimized_path", "-o", type=str, default="./output/scene", help="Optimized scene directory path")
    parser.add_argument("--train_eval_split", action="store_true", help="Separate train and eval data storage")
    parser.add_argument("--eval_only", action="store_true", help="Only compute metrics for evaluation views")
    parser.add_argument("--use_cache", action="store_true", help="Use spatial partition cache")
    parser.add_argument("--cache_dir", type=str, default=None, help="Cache directory path")
    parser.add_argument("--render_sh_degree", type=int, default=0, help="Rendering SH degree (0: DC only, 1-3: include higher orders)")
    parser.add_argument("--use_multilod", action="store_true", help="Use multi-LOD rendering")
    parser.add_argument("--use_adaptive", action="store_true", help="Use adaptive LOD selection strategy")
    parser.add_argument("--cell_size_x", type=float, default=1.0, help="Cell size in X direction")
    parser.add_argument("--cell_size_y", type=float, default=1.0, help="Cell size in Y direction")
    parser.add_argument("--cell_size_z", type=float, default=1.0, help="Cell size in Z direction")
    args = parser.parse_args()
    
    
    config_filepath = os.path.join(args.optimized_path, "config.yaml")
    with open(config_filepath, "rb") as f:
        cfg = yaml.load(f, Loader=yaml.FullLoader)
    cfg = easydict.EasyDict(cfg)
    cfg.output_dirpath = args.optimized_path
    
    # Set rendering SH degree
    cfg.render_sh_degree = args.render_sh_degree
    
    #低显存安全模式设置 等待上传完成
    cfg.low_vram_safe_mode = True 
    cfg.low_vram_wait_timeout_s = 0.01
    
    print("=== InfoLoD Rendering System ===")
    print(f"SH rendering degree: {args.render_sh_degree} ({'DC only' if args.render_sh_degree == 0 else f'includes {args.render_sh_degree} order'})")
    
    if args.use_adaptive:
        print("Adaptive LOD: Enabled - Two-phase allocation with cost-benefit optimization")
        render_mode = "adaptive"
    elif args.use_multilod:
        print("Multi-LOD: Enabled - Dual LOD0 and LOD1 rendering per view")
        render_mode = "dual_lod"
    else:
        print("Multi-LOD: Disabled - Single LOD rendering")
        render_mode = "single_lod"

    # Load scene Gaussian model
    from scene.gaussian_model import GaussianModel
    scene_gaussian = GaussianModel(sh_degree = cfg.render_sh_degree)

    postfix_pcd_dirpath = os.path.join(cfg.output_dirpath, "point_cloud.ply")
    pcd_plypath = os.path.join(cfg.output_dirpath, "point_cloud_merged.ply")
    
    # Determine PLY path
    ply_path = None
    if os.path.exists(pcd_plypath):
        ply_path = pcd_plypath
        print(f"Loading merged PLY file: {pcd_plypath}")
    elif os.path.exists(postfix_pcd_dirpath):
        # scene_gaussian.load_blocks_ply(postfix_pcd_dirpath)
        print(f"Loading block PLY files: {postfix_pcd_dirpath}")
    else:
        raise ValueError("Both postfix_pcd_dirpath and merged_pcd_plypath do not exist.")
    
    # print("Num Gaussian points:", scene_gaussian.get_xyz.shape[0])

    # Construct cell_size from command line arguments
    cell_size = (args.cell_size_x, args.cell_size_y, args.cell_size_z)
    print(f"Cell size: ({cell_size[0]}, {cell_size[1]}, {cell_size[2]})")

    # Set cache directory
    cache_dir = args.cache_dir if args.use_cache else None
    if args.use_cache and cache_dir is None:
        cache_dir = os.path.join(cfg.output_dirpath, "bloom_lod_cache")

    # Select rendering function
    if args.use_adaptive:
        render_function = render_views_with_adaptive_multilod
        render_suffix = "adaptive_lod"
    elif args.use_multilod:
        render_function = render_views_with_multilod_bloom
        render_suffix = "dual_lod"
    else:
        render_function = render_views_with_bloom_lod
        render_suffix = "bloom_lod"

    if args.train_eval_split:
        # Render evaluation views
        eval_views_info, _, __ = read_colmap_views_info(
            cfg.scene_dirpath.replace("train", "val"), 
            evaluate=False, 
            scene_scale=cfg.scene_scale
        )
        eval_views_info_list = list(eval_views_info.values())
        eval_rendered_dirpath = os.path.join(cfg.output_dirpath, "render", "eval", f"rendered")
        
        print(f"\nRendering evaluation views (using {render_suffix})...")
        if args.use_adaptive:
            eval_stats = render_function(
                cfg, scene_gaussian, eval_rendered_dirpath, eval_views_info_list, 
                color_correction=True, render_sh_degree=args.render_sh_degree, cell_size=cell_size
            )
        else:
            eval_stats = render_function(
                cfg, scene_gaussian, eval_rendered_dirpath, eval_views_info_list, 
                color_correction=True, render_sh_degree=args.render_sh_degree
            )
        
        if not args.eval_only:
            # Render training views
            scene_train = Scene(cfg.scene_dirpath, evaluate=cfg.evaluate, scene_scale=cfg.scene_scale)
            train_views_info_list = list(scene_train.views_info.values())
            train_rendered_dirpath = os.path.join(cfg.output_dirpath, "render", "train", f"rendered")
            
            print(f"\nRendering training views (using {render_suffix})...")
            if args.use_adaptive:
                train_stats = render_function(
                    cfg, scene_gaussian, train_rendered_dirpath, train_views_info_list,
                    color_correction=False, render_sh_degree=args.render_sh_degree, cell_size=cell_size
                )
            else:
                train_stats = render_function(
                    cfg, scene_gaussian, train_rendered_dirpath, train_views_info_list,
                    color_correction=True, render_sh_degree=args.render_sh_degree
                )
    else: 
        if not args.eval_only:
            # Render training views
            scene = Scene(cfg.scene_dirpath, evaluate=cfg.evaluate, scene_scale=cfg.scene_scale)
            train_views_info_list = [scene.views_info[view_id] for view_id in scene.train_views_id]
            train_rendered_dirpath = os.path.join(cfg.output_dirpath, "render", "train", f"rendered")
            
            print(f"\nRendering training views (using {render_suffix})...")
            if args.use_adaptive:
                train_stats = render_function(
                    cfg, scene_gaussian, train_rendered_dirpath, train_views_info_list,
                    color_correction=False, render_sh_degree=args.render_sh_degree, cell_size=cell_size
                )
            else:
                train_stats = render_function(
                    cfg, scene_gaussian, train_rendered_dirpath, train_views_info_list,
                    color_correction=True, render_sh_degree=args.render_sh_degree
                )

    print(f"\n=== InfoLoD Rendering Complete ===")
    print(f"Rendering results saved in *_{render_suffix} directory")
    
    if args.use_adaptive:
        print("Adaptive LOD rendering results:")
        print("  - Two-phase allocation: distance-based + cost-benefit refinement")
        print("  - Bandwidth-aware chunk upload")
        print("  - LRU-based tie-breaking")
    elif args.use_multilod:
        print("Dual-LOD rendering results:")
        print("  - LOD0 images saved in: rendered_dual_lod/lod0/")
        print("  - LOD1 images saved in: rendered_dual_lod/lod1/")
    
    if cache_dir:
        print(f"Spatial partition cache saved in: {cache_dir}")
    
    if args.use_adaptive:
        print("Adaptive LOD statistics included in output")

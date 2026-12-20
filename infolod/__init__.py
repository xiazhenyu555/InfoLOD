"""
InfoLoD: 3D高斯点云的空间分区和内存管理系统

主要功能：
- PLY文件加载和解析
- 3D高斯点云的空间分区
- GPU内存池管理和LRU缓存
- 渲染循环管理

使用示例：
    from infolod import InfoLoDSystem
    
    system = InfoLoDSystem()
    system.load_ply("path/to/point_cloud.ply")
    system.setup_spatial_partition(cell_size=(0.5, 0.5, 0.5))
    
    # 在渲染循环中
    visible_ids = get_visible_chunks()  # 用户实现
    system.frame_update(visible_ids, camera_forward, camera_pos, world_to_grid_fn)
"""

from .config import *
from .ply_loader import load_3dgs_ply, save_3dgs_ply, create_gaussian_model_from_tensors
from .spatial_partition import SpatialPartitioner, make_world_to_grid_fn
from .memory_pool import MemoryPool, ChunkScorer
from .render_manager import RenderManager
from .morton_utils import morton3_encode, morton3_decode, get_neighbor_buckets
import torch
import gc

__version__ = "1.0.0"
__all__ = [
    "load_3dgs_ply",
    "save_3dgs_ply",
    "create_gaussian_model_from_tensors",
    "SpatialPartitioner", 
    "make_world_to_grid_fn",
    "MemoryPool",
    "ChunkScorer", 
    "RenderManager",
    "morton3_encode",
    "morton3_decode",
    "get_neighbor_buckets",
    "InfoLoDSystem"
]


class InfoLoDSystem:
    """
    InfoLoD系统的主要接口类
    
    整合了PLY加载、空间分区、内存管理等功能
    """
    
    def __init__(self, cell_size=(0.5, 0.5, 0.5), bucket_stride=8, render_sh_degree=None):
        self.cell_size = cell_size
        self.bucket_stride = bucket_stride
        self.render_sh_degree = render_sh_degree if render_sh_degree is not None else DEFAULT_RENDER_SH_DEGREE
        
        # 数据存储
        self.point_data = None
        self.chunks_meta = None
        self.cpu_tensors = None
        self.bucket_members = None
        self.id_mappings = None
        
        # 管理器
        self.partitioner = None
        self.render_manager = None
        self.world_to_grid_fn = None
        
        print(f"InfoLoD系统初始化: 渲染球谐阶数={self.render_sh_degree}")
    
    def set_render_sh_degree(self, sh_degree):
        """
        设置渲染时使用的球谐系数阶数
        
        Args:
            sh_degree: 球谐阶数 (0: 只使用DC分量, 1-3: 包含对应阶数的系数)
        """
        old_degree = self.render_sh_degree
        self.render_sh_degree = sh_degree
        print(f"球谐渲染阶数从 {old_degree} 更新为 {sh_degree}")
        
        # 如果已有渲染管理器，需要更新其配置
        if self.render_manager is not None:
            self.render_manager.set_render_sh_degree(sh_degree)
    
    def load_ply(self, ply_path: str, exp_scale: bool = True, z_up: bool = True, max_sh_degree: int = 3):
        """加载PLY文件"""
        self.point_data = load_3dgs_ply(ply_path, max_sh_degree=max_sh_degree, exp_scale=exp_scale, z_up=z_up)
        print(f"已加载 {self.point_data[0].shape[0]} 个点")
    
    def setup_spatial_partition(self, origin=None, pack_dtype=None, pin_memory=True):
        """设置空间分区"""
        if self.point_data is None:
            raise ValueError("请先加载PLY文件")
        
        self.partitioner = SpatialPartitioner(
            cell_size=self.cell_size,
            bucket_stride=self.bucket_stride,
            pack_dtype=pack_dtype or DEFAULT_PACK_DTYPE,
            pin_memory=pin_memory,
            use_fixed_aabb=True
        )
        
        pos, scale, rot, features_dc, features_rest, opacity = self.point_data
        
        result = self.partitioner.partition(
            pos, scale, rot, features_dc, features_rest, opacity, origin=origin
        )
        
        self.chunks_meta, self.cpu_tensors, id2grid, grid2id, self.bucket_members = result
        self.id_mappings = (id2grid, grid2id)
        
        # 创建世界到网格的转换函数
        any_chunk_id = next(iter(self.chunks_meta.keys()))
        world_origin = self.chunks_meta[any_chunk_id]["world_origin"]
        cell_size = self.chunks_meta[any_chunk_id]["cell_size"]
        self.world_to_grid_fn = make_world_to_grid_fn(world_origin, cell_size)
        
        print(f"空间分区完成: {len(self.chunks_meta)} 个块, {len(self.bucket_members)} 个桶")
    
    def set_partition_data(self, chunks_meta, cpu_tensors, bucket_members, id_mappings, world_origin, cell_size):
        """
        直接设置空间分区数据（用于从缓存加载）
        
        Args:
            chunks_meta: 块元数据
            cpu_tensors: CPU张量数据  
            bucket_members: 桶成员列表
            id_mappings: ID映射关系
            world_to_grid_fn: 世界到网格的转换函数
        """
        self.chunks_meta = chunks_meta
        self.cpu_tensors = cpu_tensors
        self.bucket_members = bucket_members
        self.id_mappings = id_mappings
        self.cell_size = cell_size
        self.world_to_grid_fn = make_world_to_grid_fn(world_origin, cell_size)
        # self.world_to_grid_fn = world_to_grid_fn
        
        print(f"已设置分区数据: {len(self.chunks_meta)} 个块, {len(self.bucket_members)} 个桶")
    
    def setup_render_manager(self):
        """设置渲染管理器"""
        if self.chunks_meta is None:
            raise ValueError("请先设置空间分区")
        
        self.render_manager = RenderManager(
            self.chunks_meta,
            self.cpu_tensors,
            self.bucket_members,
            self.bucket_stride,
            self.render_sh_degree  # 传递球谐阶数
        )

        # 让系统和渲染管理器共享同一份 CPU 张量，避免初始化后仍保留旧引用。
        self.cpu_tensors = self.render_manager.cpu_tensors
        
        print(f"渲染管理器初始化完成，球谐渲染阶数: {self.render_sh_degree}")
    
    def frame_update(self, visible_chunk_ids, camera_forward, camera_position):
        """每帧更新"""
        if self.render_manager is None:
            raise ValueError("请先设置渲染管理器")
        
        self.render_manager.frame_update(
            visible_chunk_ids,
            camera_forward, 
            camera_position,
            self.world_to_grid_fn
        )
    
    def get_gpu_data(self):
        """获取GPU中的数据"""
        if self.render_manager is None:
            return {}
        return self.render_manager.get_resident_gpu_data()
    
    def get_memory_stats(self):
        """获取内存统计信息"""
        if self.render_manager is None:
            return {}
        return self.render_manager.get_memory_stats()

    def get_chunks_data_by_ids_safe(self, chunk_ids, wait_for_ready=False, timeout_s=None):
        """
        可选等待目标 chunks 上传完成后，再获取这些 chunks 的渲染数据。
        用于低显存模式下减少“当前帧只渲染到部分 resident chunks”的问题。
        """
        if self.render_manager is None:
            return {}

        if wait_for_ready:
            self.render_manager.wait_for_chunks_ready(chunk_ids, timeout_s=timeout_s)

        return self.get_chunks_data_by_ids(chunk_ids)
    
    def get_resident_chunks_for_rendering(self):
        """
        获取当前在GPU中的块数据，格式化为适合渲染的形式
        根据render_sh_degree控制球谐系数的导入
        优化版本：减少显存拷贝，直接返回引用
        
        Returns:
            Dict: 包含渲染所需的所有GPU张量数据
        """
        if self.render_manager is None:
            return {}
        
        # allocated = torch.cuda.memory_allocated() / (1024 * 1024) * 3.
        # print(f"当前GPU内存使用情况1: {allocated:.1f}MB")
        
        resident_data = self.render_manager.get_resident_gpu_data()
        
        # allocated = torch.cuda.memory_allocated() / (1024 * 1024) * 3.
        # print(f"当前GPU内存使用情况2: {allocated:.1f}MB")
        if not resident_data:
            return {}
        
        # 收集所有GPU张量的引用（不拷贝数据）
        positions_list = []
        scales_list = []
        rotations_list = []
        features_dc_list = []
        features_rest_list = []
        opacities_list = []
        chunk_count = 0
        
        try:
            for chunk_id, chunk_info in resident_data.items():
                chunk_count += 1
                gpu_tensors = chunk_info["gpu"]
                
                if gpu_tensors["pos"] is not None:
                    positions_list.append(gpu_tensors["pos"])
                if gpu_tensors["scale"] is not None:
                    scales_list.append(gpu_tensors["scale"])
                if gpu_tensors["rot"] is not None:
                    rotations_list.append(gpu_tensors["rot"])
                if gpu_tensors["features_dc"] is not None:
                    features_dc_list.append(gpu_tensors["features_dc"])
                    
                # 根据render_sh_degree决定是否包含高阶球谐系数
                if self.render_sh_degree > 0 and gpu_tensors["features_rest"] is not None:
                    features_rest = gpu_tensors["features_rest"]
                    # 计算需要的系数数量
                    max_coeffs = (self.render_sh_degree + 1) ** 2 - 1  # 排除DC分量
                    
                    if features_rest.shape[1] > max_coeffs:
                        # 只截取需要的系数（这里会创建视图，不是拷贝）
                        features_rest = features_rest[:, :max_coeffs, :]
                    
                    features_rest_list.append(features_rest)
                    
                if gpu_tensors["opacity"] is not None:
                    opacities_list.append(gpu_tensors["opacity"])
            print(f"准备渲染数据: {chunk_count} 个块")        
            # allocated = torch.cuda.memory_allocated() / (1024 * 1024) * 3.
            # print(f"当前GPU内存使用情况3: {allocated:.1f}MB")
            
            # 构建渲染数据（延迟拼接，只在需要时进行）
            rendering_data = {}
            
            # 使用lambda函数延迟执行拼接操作，减少内存峰值
            if positions_list:
                if len(positions_list) == 1:
                    # 只有一个chunk，直接使用引用
                    rendering_data["positions"] = positions_list[0].float()
                else:
                    # 多个chunk，必须拼接
                    rendering_data["positions"] = torch.cat(positions_list, dim=0).float()
                
            if scales_list:
                if len(scales_list) == 1:
                    rendering_data["scales"] = scales_list[0].float()
                else:
                    rendering_data["scales"] = torch.cat(scales_list, dim=0).float()
                
            if rotations_list:
                if len(rotations_list) == 1:
                    rendering_data["rotations"] = rotations_list[0].float()
                else:
                    rendering_data["rotations"] = torch.cat(rotations_list, dim=0).float()
                
            if features_dc_list:
                if len(features_dc_list) == 1:
                    rendering_data["features_dc"] = features_dc_list[0].float()
                else:
                    rendering_data["features_dc"] = torch.cat(features_dc_list, dim=0).float()
                
            if features_rest_list and self.render_sh_degree > 0:
                if len(features_rest_list) == 1:
                    rendering_data["features_rest"] = features_rest_list[0].float()
                else:
                    rendering_data["features_rest"] = torch.cat(features_rest_list, dim=0).float()
                # print(f"使用球谐阶数 {self.render_sh_degree}，features_rest形状: {rendering_data['features_rest'].shape}")
            # else:
                # 如果render_sh_degree=0，不创建features_rest，完全节省显存
                # 在后续处理中检查这个键是否存在
                # print(f"球谐阶数为0，跳过features_rest创建，节省显存")
                # print(f"使用球谐阶数 {self.render_sh_degree}，仅使用DC分量，创建空features_rest")
                
            if opacities_list:
                if len(opacities_list) == 1:
                    rendering_data["opacities"] = opacities_list[0].float()
                else:
                    rendering_data["opacities"] = torch.cat(opacities_list, dim=0).float()
                    
            allocated = torch.cuda.memory_allocated() / (1024 * 1024) * 3.
            # print(f"当前GPU内存使用情况4: {allocated:.1f}MB")
            
            return rendering_data
            
        except Exception as e:
            # 异常情况下的清理
            torch.cuda.empty_cache()
            raise e
    
    def get_chunks_data_by_ids(self, chunk_ids):
        """
        根据指定的chunk IDs获取这些chunks的渲染数据
        
        Args:
            chunk_ids: List[int] - 要获取数据的chunk ID列表
        
        Returns:
            Dict: 包含指定chunks的渲染数据，格式与get_resident_chunks_for_rendering相同
                {
                    'positions': torch.Tensor,
                    'scales': torch.Tensor,
                    'rotations': torch.Tensor,
                    'features_dc': torch.Tensor,
                    'features_rest': torch.Tensor (如果render_sh_degree > 0),
                    'opacities': torch.Tensor
                }
        """
        if self.render_manager is None:
            return {}
        
        if not chunk_ids:
            return {}
        
        # 获取所有GPU中的常驻数据
        resident_data = self.render_manager.get_resident_gpu_data()
        
        if not resident_data:
            return {}
        
        # 过滤出指定chunk_ids的数据
        positions_list = []
        scales_list = []
        rotations_list = []
        features_dc_list = []
        features_rest_list = []
        opacities_list = []
        found_chunks = 0
        
        # 将chunk_ids转换为set以加速查找
        chunk_ids_set = set(chunk_ids)
        
        try:
            for chunk_id, chunk_info in resident_data.items():
                # 只处理指定的chunk IDs
                if chunk_id not in chunk_ids_set:
                    continue
                
                found_chunks += 1
                gpu_tensors = chunk_info["gpu"]
                
                if gpu_tensors["pos"] is not None:
                    positions_list.append(gpu_tensors["pos"])
                if gpu_tensors["scale"] is not None:
                    scales_list.append(gpu_tensors["scale"])
                if gpu_tensors["rot"] is not None:
                    rotations_list.append(gpu_tensors["rot"])
                if gpu_tensors["features_dc"] is not None:
                    features_dc_list.append(gpu_tensors["features_dc"])
                    
                # 根据render_sh_degree决定是否包含高阶球谐系数
                if self.render_sh_degree > 0 and gpu_tensors["features_rest"] is not None:
                    features_rest = gpu_tensors["features_rest"]
                    # 计算需要的系数数量
                    max_coeffs = (self.render_sh_degree + 1) ** 2 - 1  # 排除DC分量
                    
                    if features_rest.shape[1] > max_coeffs:
                        # 只截取需要的系数（这里会创建视图，不是拷贝）
                        features_rest = features_rest[:, :max_coeffs, :]
                    
                    features_rest_list.append(features_rest)
                    
                if gpu_tensors["opacity"] is not None:
                    opacities_list.append(gpu_tensors["opacity"])
            
            # print(f"从 {len(chunk_ids)} 个请求的chunks中找到 {found_chunks} 个在GPU中")
            
            # 如果没有找到任何数据，返回空字典
            if found_chunks == 0:
                print(f"警告: 请求的 {len(chunk_ids)} 个chunks都不在GPU中")
                return {}
            
            # 构建渲染数据
            rendering_data = {}
            
            if positions_list:
                if len(positions_list) == 1:
                    rendering_data["positions"] = positions_list[0]
                else:
                    rendering_data["positions"] = torch.cat(positions_list, dim=0)
                
            if scales_list:
                if len(scales_list) == 1:
                    rendering_data["scales"] = scales_list[0]
                else:
                    rendering_data["scales"] = torch.cat(scales_list, dim=0)
                
            if rotations_list:
                if len(rotations_list) == 1:
                    rendering_data["rotations"] = rotations_list[0]
                else:
                    rendering_data["rotations"] = torch.cat(rotations_list, dim=0)
                
            if features_dc_list:
                if len(features_dc_list) == 1:
                    rendering_data["features_dc"] = features_dc_list[0]
                else:
                    rendering_data["features_dc"] = torch.cat(features_dc_list, dim=0)
                
            if features_rest_list and self.render_sh_degree > 0:
                if len(features_rest_list) == 1:
                    rendering_data["features_rest"] = features_rest_list[0]
                else:
                    rendering_data["features_rest"] = torch.cat(features_rest_list, dim=0)
                # print(f"使用球谐阶数 {self.render_sh_degree}，features_rest形状: {rendering_data['features_rest'].shape}")
                
            if opacities_list:
                if len(opacities_list) == 1:
                    rendering_data["opacities"] = opacities_list[0].float()
                else:
                    rendering_data["opacities"] = torch.cat(opacities_list, dim=0).float()
            
            # 打印数据统计
            # if "positions" in rendering_data:
            #     print(f"返回数据: {rendering_data['positions'].shape[0]} 个点，来自 {found_chunks} 个chunks")
            
            return rendering_data
            
        except Exception as e:
            # 异常情况下的清理
            print(f"获取chunks数据时出错: {e}")
            torch.cuda.empty_cache()
            raise e
    
    def update_chunks_for_camera(self, camera_position, camera_forward, frustum_chunks=None):
        """
        根据相机位置和视锥体更新块的可见性
        
        Args:
            camera_position: 相机位置 (x, y, z)
            camera_forward: 相机前向向量 (x, y, z)
            frustum_chunks: 可选的视锥体裁剪结果，如果为None则使用距离启发式
        
        Returns:
            bool: 是否有新的块被加载
        """
        if frustum_chunks is not None:
            visible_ids = frustum_chunks
        else:
            # 使用距离启发式选择可见块
            visible_ids = self._get_visible_chunks_by_distance(camera_position, camera_forward)
        
        # 更新内存管理
        self.frame_update(visible_ids, camera_forward, camera_position)
        
        # 检查是否有新数据可用
        resident_data = self.get_resident_chunks_for_rendering()
        return len(resident_data) > 0
    
    # FIXME 布隆过滤器没用用到 大的桶先进行筛选一边 然后再使用小桶
    def _get_visible_chunks_by_distance(self, camera_position, camera_forward, max_distance=50.0, max_chunks=50):
        """
        基于距离和前向角度的简单可见性判断
        
        Args:
            camera_position: 相机位置
            camera_forward: 相机前向向量
            max_distance: 最大可见距离
            max_chunks: 最大块数量
        
        Returns:
            List[int]: 可见块ID列表
        """
        if self.chunks_meta is None:
            return []
        
        chunk_scores = []
        
        for chunk_id, meta in self.chunks_meta.items():
            # 计算块中心
            aabb_min, aabb_max = meta["aabb"]
            center = [
                (aabb_min[0] + aabb_max[0]) * 0.5,
                (aabb_min[1] + aabb_max[1]) * 0.5,
                (aabb_min[2] + aabb_max[2]) * 0.5
            ]
            
            # 计算距离
            dx = center[0] - camera_position[0]
            dy = center[1] - camera_position[1]
            dz = center[2] - camera_position[2]
            distance = (dx*dx + dy*dy) ** 0.5
            # distance = (dx*dx + dy*dy + dz*dz) ** 0.5
            
            if distance > max_distance:
                continue
            
            # 计算前向余弦相似度
            if distance > 1e-6:
                # dot_product = (dx * camera_forward[0] + dy * camera_forward[1] + dz * camera_forward[2])
                dot_product = (dx * camera_forward[0] + dy * camera_forward[1] )
                forward_alignment = max(0.0, dot_product / distance)
            else:
                forward_alignment = 1.0
            
            # 组合评分：距离倒数 + 前向对齐
            # score = (1.0 / (distance + 1e-6)) * 0.7 + forward_alignment * 0.3
            score = (1.0 / (distance + 1e-6)) 
            chunk_scores.append((chunk_id, score))
        # 按评分排序并返回top-k
        chunk_scores.sort(key=lambda x: x[1], reverse=True)
        return [chunk_id for chunk_id, _ in chunk_scores[:max_chunks]]
    
    def run_realistic_rendering(self, camera_views, output_dir, render_function=None):
        """
        运行真实的渲染循环，与render_views.py兼容
        
        Args:
            camera_views: 相机视角列表，每个包含position, forward, intrinsic等信息
            output_dir: 输出目录
            render_function: 自定义渲染函数，如果为None则使用内置渲染
        
        Returns:
            Dict: 渲染统计信息
        """
        if self.render_manager is None:
            self.setup_render_manager()
        
        import os
        os.makedirs(output_dir, exist_ok=True)
        
        stats = {
            "total_frames": len(camera_views),
            "successful_renders": 0,
            "total_chunks_loaded": 0,
            "avg_vram_usage": 0.0,
            "render_times": []
        }
        
        print(f"开始真实渲染循环，共 {len(camera_views)} 个视角...")
        
        for view_idx, view_info in enumerate(camera_views):
            import time
            start_time = time.time()
            
            # 提取相机参数
            camera_position = view_info.get("position", (0.0, 0.0, 0.0))
            camera_forward = view_info.get("forward", (0.0, 0.0, -1.0))
            frustum_chunks = view_info.get("visible_chunks", None)
            
            print(f"渲染视角 {view_idx + 1}/{len(camera_views)} - 相机位置: {camera_position}")
            
            # 更新块的可见性和内存管理
            has_data = self.update_chunks_for_camera(camera_position, camera_forward, frustum_chunks)
            
            if not has_data:
                print(f"  警告: 视角 {view_idx + 1} 没有可用的渲染数据")
                continue
            
            # 获取渲染数据
            rendering_data = self.get_resident_chunks_for_rendering()
            
            if render_function is not None:
                # 使用自定义渲染函数
                try:
                    image = render_function(rendering_data, view_info)
                    if image is not None:
                        # 保存图像
                        image_path = os.path.join(output_dir, f"frame_{view_idx:06d}.png")
                        self._save_rendered_image(image, image_path)
                        stats["successful_renders"] += 1
                except Exception as e:
                    print(f"  渲染失败: {e}")
            else:
                # 使用内置的简单渲染（仅统计）
                print(f"  渲染数据: {len(rendering_data.get('positions', []))} 个点")
                stats["successful_renders"] += 1
            
            # 统计信息
            memory_stats = self.get_memory_stats()
            current_vram = memory_stats.get('vram_usage_mb', 0)
            stats["avg_vram_usage"] += current_vram
            stats["total_chunks_loaded"] += len(self.render_manager.get_resident_gpu_data())
            
            render_time = time.time() - start_time
            stats["render_times"].append(render_time)
            
            print(f"  完成耗时: {render_time:.3f}s, VRAM: {current_vram:.1f}MB")
            
            # 每10帧同步一次
            if (view_idx + 1) % 10 == 0:
                torch.cuda.synchronize()
        
        # 计算平均值
        if stats["total_frames"] > 0:
            stats["avg_vram_usage"] /= stats["total_frames"]
            stats["avg_render_time"] = sum(stats["render_times"]) / len(stats["render_times"])
        
        print(f"\n渲染完成!")
        print(f"成功渲染: {stats['successful_renders']}/{stats['total_frames']} 帧")
        print(f"平均VRAM使用: {stats['avg_vram_usage']:.1f}MB")
        print(f"平均渲染时间: {stats.get('avg_render_time', 0):.3f}s")
        
        return stats
    
    def _save_rendered_image(self, image, image_path):
        """保存渲染的图像"""
        try:
            if hasattr(image, 'cpu'):
                image = image.cpu()
            if hasattr(image, 'numpy'):
                image = image.numpy()
            
            # 这里可以集成真实的图像保存逻辑
            import numpy as np
            if isinstance(image, np.ndarray):
                # 简单的占位符保存逻辑
                np.save(image_path.replace('.png', '.npy'), image)
                print(f"    已保存渲染结果到: {image_path}")
        except Exception as e:
            print(f"    保存图像失败: {e}")
    
    def run_example_loop(self, num_frames=3):
        """运行示例渲染循环（兼容旧版本）"""
        if self.render_manager is None:
            self.setup_render_manager()
        
        print(f"运行 {num_frames} 帧示例循环...")
        print("注意: 这是简化的示例，使用 run_realistic_rendering() 进行真实渲染")
        
        # 生成示例相机视角
        example_views = []
        for i in range(num_frames):
            # 简单的圆形相机路径
            import math
            angle = (i / max(1, num_frames - 1)) * 2 * math.pi
            radius = 10.0
            
            camera_position = (
                radius * math.cos(angle),
                radius * math.sin(angle), 
                5.0
            )
            camera_forward = (-math.cos(angle), -math.sin(angle), -0.2)
            
            example_views.append({
                "position": camera_position,
                "forward": camera_forward,
                "intrinsic": None  # 示例中暂不使用
            })
        
        # 运行真实渲染
        stats = self.run_realistic_rendering(
            example_views, 
            "./output/bloom_lod_renders"
        )
        
        print(f"示例循环完成 - 渲染了 {stats['successful_renders']} 帧")

    def dummy_visible_ids(self, max_count=200):
        """生成虚拟的可见块ID列表（用于测试）"""
        if self.chunks_meta is None:
            return []
        return list(list(self.chunks_meta.keys())[:max_count])
    
    def run_example_loop(self, num_frames=3):
        """运行示例渲染循环"""
        if self.render_manager is None:
            self.setup_render_manager()
        
        # 示例相机参数
        cam_pos = (0.0, 0.0, 10.0)
        cam_forward = (1.0, 0.0, 0.0)
        
        print(f"运行 {num_frames} 帧示例循环...")
        
        for frame_idx in range(num_frames):
            visible_ids = self.dummy_visible_ids()
            self.frame_update(visible_ids, cam_forward, cam_pos)
            
            # 获取统计信息
            stats = self.get_memory_stats()
            print(f"帧 {frame_idx + 1}: VRAM使用 {stats.get('vram_usage_mb', 0):.1f}MB "
                  f"({stats.get('usage_ratio', 0)*100:.1f}%)")
            
            # 同步（仅用于演示）
            torch.cuda.synchronize()
        
        print("示例循环完成")
    
    def integrate_with_render_views(self, cfg, scene_gaussian, views_info_list, 
                                   image_rendered_dirpath, color_correction=True):
        """
        与render_views.py的render_views()函数集成的方法
        
        Args:
            cfg: 配置对象
            scene_gaussian: 场景高斯模型对象
            views_info_list: 视角信息列表
            image_rendered_dirpath: 渲染图像输出目录
            color_correction: 是否启用颜色校正
        
        Returns:
            渲染结果
        """
        print("正在与render_views.py集成...")
        
        # 准备相机视角数据
        camera_views = []
        for view_info in views_info_list:
            # 从view_info中提取相机参数
            camera_data = {
                "position": getattr(view_info, 'camera_center', (0, 0, 0)),
                "forward": getattr(view_info, 'camera_direction', (0, 0, -1)),
                "view_info": view_info,  # 保留原始view_info用于渲染
                "intrinsic": getattr(view_info, 'K', None)
            }
            camera_views.append(camera_data)
        
        # 定义与render_views兼容的渲染函数
        def render_views_compatible(rendering_data, view_info):
            """与render_views.py兼容的渲染函数"""
            try:
                # 导入必要的模块
                import sys
                import os
                current_dir = os.path.dirname(os.path.abspath(__file__))
                parent_dir = os.path.dirname(current_dir)
                if parent_dir not in sys.path:
                    sys.path.append(parent_dir)
                
                from gaussian_renderer import render
                from scene.gaussian_model import GaussianModel
                
                # 创建临时的GaussianModel来承载当前的渲染数据
                temp_gaussian = GaussianModel(sh_degree=0)
                
                # 将渲染数据设置到临时模型中
                if "positions" in rendering_data:
                    temp_gaussian._xyz = rendering_data["positions"]
                if "features_dc" in rendering_data:
                    temp_gaussian._features_dc = rendering_data["features_dc"]
                if "features_rest" in rendering_data:
                    temp_gaussian._features_rest = rendering_data["features_rest"]
                if "opacities" in rendering_data:
                    temp_gaussian._opacity = rendering_data["opacities"]
                if "scales" in rendering_data:
                    temp_gaussian._scaling = rendering_data["scales"]
                if "rotations" in rendering_data:
                    temp_gaussian._rotation = rendering_data["rotations"]
                print(f"  使用 {temp_gaussian._xyz.shape[0]} 个高斯进行渲染")
                # temp_gaussian.save_ply(os.path.join(image_rendered_dirpath, "temp_render_gaussians.ply"))
                # 执行渲染
                original_view_info = view_info["view_info"]
                rendered_image = render(original_view_info, temp_gaussian, cfg, None)
                
                return rendered_image.get("render", None)
            except Exception as e:
                print(f"渲染失败: {e}")
                return None
        
        # 运行真实渲染
        return self.run_realistic_rendering(
            camera_views,
            image_rendered_dirpath,
            render_function=render_views_compatible
        )
    
    def get_cpu_tensors_point_count(self):
        """
        统计 self.cpu_tensors 中的总点数
        
        Returns:
            int: CPU张量中的总点数
            如果 cpu_tensors 为空或未初始化，返回 0
        """
        if self.cpu_tensors is None:
            print("cpu_tensors 未初始化")
            return 0
        
        total_points = 0
        chunk_count = len(self.cpu_tensors)
        
        # 遍历所有chunk的CPU张量
        for chunk_id, tensors in self.cpu_tensors.items():
            # 从位置张量获取点数（所有张量的第一维度应该相同）
            if "pos" in tensors and tensors["pos"] is not None:
                num_points = tensors["pos"].shape[0]
                total_points += num_points
        
        print(f"CPU张量统计: {chunk_count} 个块, 共 {total_points:,} 个点")
        return total_points
    
    def get_cpu_tensors_detailed_stats(self):
        """
        获取 self.cpu_tensors 的详细统计信息
        
        Returns:
            dict: 包含详细统计信息的字典
                {
                    'total_points': int,
                    'total_chunks': int,
                    'points_per_chunk': list,
                    'avg_points_per_chunk': float,
                    'max_points_chunk': (chunk_id, num_points),
                    'min_points_chunk': (chunk_id, num_points)
                }
        """
        if self.cpu_tensors is None:
            return {
                'total_points': 0,
                'total_chunks': 0,
                'points_per_chunk': [],
                'avg_points_per_chunk': 0.0,
                'max_points_chunk': (None, 0),
                'min_points_chunk': (None, 0)
            }
        
        points_per_chunk = []
        
        for chunk_id, tensors in self.cpu_tensors.items():
            if "pos" in tensors and tensors["pos"] is not None:
                num_points = tensors["pos"].shape[0]
                points_per_chunk.append((chunk_id, num_points))
        
        if not points_per_chunk:
            return {
                'total_points': 0,
                'total_chunks': 0,
                'points_per_chunk': [],
                'avg_points_per_chunk': 0.0,
                'max_points_chunk': (None, 0),
                'min_points_chunk': (None, 0)
            }
        
        total_points = sum(count for _, count in points_per_chunk)
        total_chunks = len(points_per_chunk)
        avg_points = total_points / total_chunks if total_chunks > 0 else 0
        max_chunk = max(points_per_chunk, key=lambda x: x[1])
        min_chunk = min(points_per_chunk, key=lambda x: x[1])
        
        stats = {
            'total_points': total_points,
            'total_chunks': total_chunks,
            'points_per_chunk': [count for _, count in points_per_chunk],
            'avg_points_per_chunk': avg_points,
            'max_points_chunk': max_chunk,
            'min_points_chunk': min_chunk
        }
        
        # 打印详细信息
        print(f"\n=== CPU张量详细统计 ===")
        print(f"总块数: {total_chunks}")
        print(f"总点数: {total_points:,}")
        print(f"平均每块点数: {avg_points:.1f}")
        print(f"最大块: ID={max_chunk[0]}, 点数={max_chunk[1]:,}")
        print(f"最小块: ID={min_chunk[0]}, 点数={min_chunk[1]:,}")
        print(f"========================\n")
        
        return stats
    
    def save_cpu_tensors_to_ply(self, output_path, merge_all=True):
        """
        将 self.cpu_tensors 中的所有数据保存为 PLY 文件
        
        Args:
            output_path: 输出PLY文件路径
                - 如果 merge_all=True，这是单个文件的路径
                - 如果 merge_all=False，这是输出目录路径
            merge_all: 是否合并所有块到一个PLY文件
                - True: 合并所有块保存为单个PLY文件
                - False: 每个块保存为单独的PLY文件
        
        Returns:
            保存的文件路径（str）或文件列表（list）
        """
        if self.cpu_tensors is None:
            print("错误: cpu_tensors 未初始化")
            return None
        
        import os
        
        if merge_all:
            # 合并所有块到一个PLY文件
            print(f"正在合并 {len(self.cpu_tensors)} 个块到单个PLY文件...")
            
            all_pos = []
            all_scale = []
            all_rot = []
            all_features_dc = []
            all_features_rest = []
            all_opacity = []
            
            total_points = 0
            for chunk_id, tensors in self.cpu_tensors.items():
                if "pos" in tensors and tensors["pos"] is not None:
                    all_pos.append(tensors["pos"])
                    total_points += tensors["pos"].shape[0]
                if "scale" in tensors and tensors["scale"] is not None:
                    all_scale.append(tensors["scale"])
                if "rot" in tensors and tensors["rot"] is not None:
                    all_rot.append(tensors["rot"])
                if "features_dc" in tensors and tensors["features_dc"] is not None:
                    all_features_dc.append(tensors["features_dc"])
                if "features_rest" in tensors and tensors["features_rest"] is not None:
                    all_features_rest.append(tensors["features_rest"])
                if "opacity" in tensors and tensors["opacity"] is not None:
                    all_opacity.append(tensors["opacity"])
            
            # 拼接所有张量
            merged_pos = torch.cat(all_pos, dim=0) if all_pos else None
            merged_scale = torch.cat(all_scale, dim=0) if all_scale else None
            merged_rot = torch.cat(all_rot, dim=0) if all_rot else None
            merged_features_dc = torch.cat(all_features_dc, dim=0) if all_features_dc else None
            merged_features_rest = torch.cat(all_features_rest, dim=0) if all_features_rest else None
            merged_opacity = torch.cat(all_opacity, dim=0) if all_opacity else None
            
            print(f"合并完成: 共 {total_points:,} 个点")
            
            # 保存PLY文件
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            save_3dgs_ply(
                output_path,
                merged_pos,
                merged_scale,
                merged_rot,
                merged_features_dc,
                merged_features_rest,
                merged_opacity
            )
            
            print(f"已保存合并的PLY文件到: {output_path}")
            return output_path
        
        else:
            # 每个块保存为单独的PLY文件
            os.makedirs(output_path, exist_ok=True)
            saved_files = []
            
            print(f"正在保存 {len(self.cpu_tensors)} 个块为独立PLY文件...")
            
            for chunk_id, tensors in self.cpu_tensors.items():
                chunk_output_path = os.path.join(output_path, f"chunk_{chunk_id:06d}.ply")
                
                # 从字典中提取张量
                pos = tensors.get("pos", None)
                scale = tensors.get("scale", None)
                rot = tensors.get("rot", None)
                features_dc = tensors.get("features_dc", None)
                features_rest = tensors.get("features_rest", None)
                opacity = tensors.get("opacity", None)
                
                if pos is not None:
                    num_points = pos.shape[0]
                    save_3dgs_ply(
                        chunk_output_path,
                        pos,
                        scale,
                        rot,
                        features_dc,
                        features_rest,
                        opacity
                    )
                    saved_files.append(chunk_output_path)
                    print(f"  已保存块 {chunk_id}: {num_points:,} 个点 -> {chunk_output_path}")
            
            print(f"保存完成: {len(saved_files)} 个PLY文件")
            return saved_files
    
    def save_specific_chunks_to_ply(self, chunk_ids, output_path):
        """
        将指定的chunks保存为PLY文件
        
        Args:
            chunk_ids: List[int] - 要保存的chunk ID列表
            output_path: 输出PLY文件路径
        
        Returns:
            保存的文件路径
        """
        if self.cpu_tensors is None:
            print("错误: cpu_tensors 未初始化")
            return None
        
        import os
        
        print(f"正在保存 {len(chunk_ids)} 个指定块到PLY文件...")
        
        all_pos = []
        all_scale = []
        all_rot = []
        all_features_dc = []
        all_features_rest = []
        all_opacity = []
        
        total_points = 0
        found_chunks = 0
        
        for chunk_id in chunk_ids:
            if chunk_id not in self.cpu_tensors:
                print(f"  警告: 块 {chunk_id} 不存在于 cpu_tensors 中")
                continue
            
            found_chunks += 1
            tensors = self.cpu_tensors[chunk_id]
            
            if "pos" in tensors and tensors["pos"] is not None:
                all_pos.append(tensors["pos"])
                total_points += tensors["pos"].shape[0]
            if "scale" in tensors and tensors["scale"] is not None:
                all_scale.append(tensors["scale"])
            if "rot" in tensors and tensors["rot"] is not None:
                all_rot.append(tensors["rot"])
            if "features_dc" in tensors and tensors["features_dc"] is not None:
                all_features_dc.append(tensors["features_dc"])
            if "features_rest" in tensors and tensors["features_rest"] is not None:
                all_features_rest.append(tensors["features_rest"])
            if "opacity" in tensors and tensors["opacity"] is not None:
                all_opacity.append(tensors["opacity"])
        
        if found_chunks == 0:
            print("错误: 没有找到任何有效的块")
            return None
        
        # 拼接所有张量
        merged_pos = torch.cat(all_pos, dim=0) if all_pos else None
        merged_scale = torch.cat(all_scale, dim=0) if all_scale else None
        merged_rot = torch.cat(all_rot, dim=0) if all_rot else None
        merged_features_dc = torch.cat(all_features_dc, dim=0) if all_features_dc else None
        merged_features_rest = torch.cat(all_features_rest, dim=0) if all_features_rest else None
        merged_opacity = torch.cat(all_opacity, dim=0) if all_opacity else None
        
        print(f"合并完成: {found_chunks} 个块, 共 {total_points:,} 个点")
        
        # 保存PLY文件
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        save_3dgs_ply(
            output_path,
            merged_pos,
            merged_scale,
            merged_rot,
            merged_features_dc,
            merged_features_rest,
            merged_opacity
        )
        
        print(f"已保存到: {output_path}")
        return output_path

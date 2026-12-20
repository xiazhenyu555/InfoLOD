"""
InfoLoD 工具函数模块
包含缓存管理、内存监控、降采样等通用工具函数
"""

import os
import pickle
import hashlib
import numpy as np
import torch


def monitor_gpu_memory(prefix=""):
    """
    监控GPU内存使用情况
    
    Args:
        prefix: 输出前缀
    
    Returns:
        Dict: 内存统计信息
    """
    if torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated("cuda") / 1024 / 1024 *3.
        reserved = torch.cuda.memory_reserved("cuda") / 1024 / 1024 
        max_allocated = torch.cuda.max_memory_allocated("cuda") / 1024 / 1024
        
        stats = {
            "allocated_mb": allocated,
            "reserved_mb": reserved,
            "max_allocated_mb": max_allocated
        }
        
        if prefix:
            print(f"{prefix} - GPU内存: 已分配={allocated:.1f}MB, 保留={reserved:.1f}MB, 峰值={max_allocated:.1f}MB")
        
        return stats
    return {"allocated_mb": 0, "reserved_mb": 0, "max_allocated_mb": 0}


def clear_cuda_cache_aggressively():
    """
    积极清理CUDA缓存
    """
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        # 强制Python垃圾回收
        import gc
        gc.collect()



def generate_cache_key(ply_path, cell_size, bucket_stride, exp_scale, z_up, lod_level=None):
    """
    生成缓存键

    Args:
        ply_path: PLY文件路径
        cell_size: 单元格尺寸
        bucket_stride: 桶步长
        exp_scale: 是否进行exp缩放
        z_up: 是否Z轴向上
        lod_level: LOD级别 (0: 原始, 1: 降采样)

    Returns:
        缓存键字符串
    """
    key = f"{ply_path}_{cell_size}_{bucket_stride}_{exp_scale}_{z_up}_lod{lod_level}"
    return hashlib.md5(key.encode()).hexdigest()


def get_cache_filepath(cache_key,file_dir):
    """
    获取缓存文件路径

    Args:
        cache_key: 缓存键

    Returns:
        缓存文件路径
    """
    cache_dir = os.path.join(file_dir, "cache")
    os.makedirs(cache_dir, exist_ok=True)
    return os.path.join(cache_dir, f"{cache_key}.pkl")


def save_partition_cache(cache_filepath, partition_data):
    """
    保存空间分区缓存
    
    Args:
        cache_filepath: 缓存文件路径
        partition_data: 要保存的分区数据
    """
    try:
        with open(cache_filepath, 'wb') as f:
            pickle.dump(partition_data, f)
        print(f"分区缓存已保存: {cache_filepath}")
    except Exception as e:
        print(f"保存分区缓存失败: {e}")


def load_partition_cache(cache_filepath):
    """
    加载空间分区缓存
    
    Args:
        cache_filepath: 缓存文件路径
    
    Returns:
        dict or None: 加载的分区数据，失败则返回None
    """
    try:
        if not os.path.exists(cache_filepath):
            print(f"缓存文件不存在: {cache_filepath}")
            return None
        
        with open(cache_filepath, 'rb') as f:
            partition_data = pickle.load(f)
        
        print(f"成功从缓存加载分区数据: {cache_filepath}")
        return partition_data
    except Exception as e:
        print(f"加载缓存失败: {e}")
        return None


def save_lod1_cache(ply_path, cell_size, bucket_stride, downsampled_data, lod1_system,lod_level=None):
    """
    保存LOD1的缓存数据，包括降采样的点云和空间分区结果
    
    Args:
        ply_path: 原始PLY文件路径
        cell_size: LOD1的cell尺寸
        bucket_stride: 桶步长
        downsampled_data: 降采样后的点云数据
        lod1_system: LOD1系统实例
    """
    try:
        print(f"Save LOD{lod_level} cache")
        # 生成LOD1缓存键和路径
        cache_key = generate_cache_key(ply_path, cell_size, bucket_stride, True, True, lod_level=lod_level)
        cache_filepath = get_cache_filepath(cache_key, os.path.dirname(ply_path))
        
        # 准备缓存数据
        cache_data = {
            # 降采样的点云数据
            # 'downsampled_pos': downsampled_data[0],
            # 'downsampled_scale': downsampled_data[1], 
            # 'downsampled_rot': downsampled_data[2],
            # 'downsampled_features_dc': downsampled_data[3],
            # 'downsampled_features_rest': downsampled_data[4],
            # 'downsampled_opacity': downsampled_data[5],
            
            # 空间分区结果
            'chunks_meta': lod1_system.chunks_meta,
            'cpu_tensors': lod1_system.cpu_tensors,
            'bucket_members': lod1_system.bucket_members,
            'id_mappings': lod1_system.id_mappings,
            
            # 元数据
            'lod_level': lod_level,
            'original_cell_size': (0.5, 0.5, 4),  # LOD0的cell尺寸
            'lod1_cell_size': cell_size,
            'cache_version': '1.1',
            'created_time': os.path.getmtime(ply_path) if os.path.exists(ply_path) else 0
        }
        
        # 保存缓存文件
        with open(cache_filepath, 'wb') as f:
            pickle.dump(cache_data, f, protocol=pickle.HIGHEST_PROTOCOL)
        
        print(f"LOD{lod_level}缓存已保存: {cache_filepath}")
        print(f"缓存包含: {downsampled_data[0].shape[0]} 个降采样点")
        
    except Exception as e:
        print(f"保存LOD{lod_level}缓存失败: {e}")


def load_lod1_cache(ply_path, cell_size, bucket_stride, lod_level=1):
    """
    加载LOD1缓存数据
    
    Args:
        ply_path: 原始PLY文件路径
        cell_size: LOD1的cell尺寸
        bucket_stride: 桶步长
    
    Returns:
        缓存数据字典或None
    """
    print(f"Load LOD{lod_level} cache")
    # try:
    cache_key = generate_cache_key(ply_path, cell_size, bucket_stride, True, True, lod_level=lod_level)
    cache_filepath = get_cache_filepath(cache_key, os.path.dirname(ply_path))
    
    print(f"LOD{lod_level}缓存路径: {cache_filepath}")
    
    if not os.path.exists(cache_filepath):
        print(f"LOD{lod_level}缓存文件不存在: {cache_filepath}")
        return None
    
    # 检查缓存文件时间戳
    if os.path.exists(ply_path):
        cache_time = os.path.getmtime(cache_filepath)
        ply_time = os.path.getmtime(ply_path)
        if cache_time < ply_time:
            print(f"LOD{lod_level}缓存文件过期，需要重新生成")
            return None
    
    with open(cache_filepath, 'rb') as f:
        cache_data = pickle.load(f)
    
    # 验证缓存版本和结构
    if cache_data.get('cache_version') != '1.1':
        print(f"LOD{lod_level}缓存版本不匹配，需要重新生成")
        return None

    if cache_data.get('lod_level') != lod_level:
        print(f"缓存LOD级别不匹配",f"{cache_data.get('lod_level')} != {lod_level} ")
        return None

    # print(f"成功加载LOD{lod_level}缓存: {cache_data['downsampled_pos'].shape[0]} 个点")
    return cache_data
        
    # except Exception as e:
    #     print(f"加载LOD1缓存失败: {e}")
    #     return None



def spatial_downsample_gaussians(pos, scale, rot, features_dc, features_rest, opacity,
                                original_cell_size, new_cell_size, lod_level=1,
                                pruning_ratio=None, scale_dilation_factor=None):
    """
    空间降采样高斯点：使用向量化操作，基于LOD0的分区策略
    
    Args:
        pos, scale, rot, features_dc, features_rest, opacity: 原始高斯数据
        original_cell_size: 原始cell尺寸 
        new_cell_size: 新的cell尺寸
    
    Returns:
        降采样后的高斯数据
    """
    print("Starting vectorized spatial downsampling...")
    
    # 计算世界坐标范围
    pos_min = torch.min(pos, dim=0).values
    pos_max = torch.max(pos, dim=0).values
    world_origin = pos_min
    
    print(f"Processing {pos.shape[0]} points...")
    
    # 向量化计算所有点的网格坐标
    relative_pos = pos - world_origin.unsqueeze(0)  # [N, 3]
    cell_size_tensor = torch.tensor(new_cell_size, dtype=pos.dtype, device=pos.device)
    
    # 计算网格坐标 [N, 3]
    grid_coords = torch.floor(relative_pos / cell_size_tensor.unsqueeze(0)).int()
    
    # 将3D网格坐标转换为唯一的1D索引
    # 使用简单的线性组合而不是Morton编码以提高速度
    max_coord = torch.max(grid_coords, dim=0).values
    min_coord = torch.min(grid_coords, dim=0).values
    
    # 计算网格范围
    grid_range = max_coord - min_coord + 1
    print(f"Grid range: {grid_range.tolist()}")
    
    # 调整网格坐标为非负值
    adjusted_coords = grid_coords - min_coord.unsqueeze(0)  # [N, 3]
    
    # 计算1D索引: x + y*width + z*width*height
    cell_indices = (adjusted_coords[:, 0] + 
                   adjusted_coords[:, 1] * grid_range[0] + 
                   adjusted_coords[:, 2] * grid_range[0] * grid_range[1])
    
    print(f"Points distributed into grid space: {grid_range[0]}×{grid_range[1]}×{grid_range[2]}")
    
    # 对每个cell进行降采样
    unique_cells, inverse_indices = torch.unique(cell_indices, return_inverse=True)
    selected_indices = []
    
    scale_factor_multiplier = new_cell_size[0] / original_cell_size[0]# 根据LOD扩大
    if scale_dilation_factor is None:
        effective_scale_dilation = 1.2 ** scale_factor_multiplier
    else:
        effective_scale_dilation = float(scale_dilation_factor)
        effective_scale_dilation = effective_scale_dilation ** scale_factor_multiplier
        if effective_scale_dilation <= 0:
            raise ValueError("scale_dilation_factor must be positive")

    if scale_dilation_factor is not None:
        print(f"Applying user-defined scale dilation factor: {scale_dilation_factor} (effective {effective_scale_dilation:.3f} after adjustment)","scale_factor_multiplier ",scale_factor_multiplier)
    else:
        print("effective_scale_dilation ", effective_scale_dilation)
    
    scale_factor = torch.tensor(effective_scale_dilation, dtype=pos.dtype, device=pos.device)
    scale_factor = torch.log(scale_factor)
    scale_factor = scale_factor.to(device=pos.device)

    for cell_idx in range(len(unique_cells)):
        # 找到属于当前cell的所有点
        mask = (inverse_indices == cell_idx)
        point_indices = torch.where(mask)[0]
        
        if len(point_indices) <= 1:
            # 如果cell内只有1个或0个点，保留所有点
            selected_indices.extend(point_indices.tolist())
            continue
        
        # 计算每个点的"规模 × 透明度"乘积
        cell_scales = torch.exp(scale[point_indices])
        cell_opacities = torch.sigmoid(opacity[point_indices])
        # cell_scales = scale[point_indices]
        # cell_opacities = opacity[point_indices]       
        # 计算规模的综合值（使用几何平均）
        if cell_scales.shape[1] == 3:
            scale_magnitude = torch.prod(cell_scales, dim=1) ** (1/3)
        else:
            scale_magnitude = cell_scales.flatten()
        
        # 计算重要性分数：规模 × 透明度
        importance_scores = scale_magnitude * cell_opacities.flatten()
        
        # 选择分数较高的前若干点。默认保持旧逻辑，也支持实验脚本显式覆盖。
        if pruning_ratio is None:
            num_to_keep = max(1, len(point_indices) // (2**lod_level))
        else:
            effective_pruning_ratio = float(pruning_ratio)
            if not (0 < effective_pruning_ratio <= 1.0):
                raise ValueError("pruning_ratio must be in (0, 1]")
            num_to_keep = max(1, int(np.ceil(len(point_indices) * effective_pruning_ratio**lod_level)))
        _, top_indices = torch.topk(importance_scores, num_to_keep)
        
        # 记录选中的全局索引
        selected_global_indices = point_indices[top_indices]
        selected_indices.extend(selected_global_indices.tolist())
    
    print(f"Selected {len(selected_indices)} points out of {pos.shape[0]} "
          f"(keeping {100*len(selected_indices)/pos.shape[0]:.1f}%)")
    
    # 提取选中的点数据
    selected_indices = torch.tensor(selected_indices, dtype=torch.long,device=pos.device)
    
    downsampled_pos = pos[selected_indices]
    downsampled_rot = rot[selected_indices] if rot is not None else None
    downsampled_features_dc = features_dc[selected_indices] if features_dc is not None else None
    downsampled_features_rest = features_rest[selected_indices] if features_rest is not None else None
    downsampled_opacity = opacity[selected_indices] if opacity is not None else None
    
    # 对保留的高斯点进行规模放大
    # print("selected_indices = ",selected_indices)
    # print("scale[selected_indices]" ,scale[selected_indices])
    # downsampled_scale = scale[selected_indices]
    downsampled_scale = scale[selected_indices] + scale_factor
    
    # print("2 downsampled_scale ",downsampled_scale)
    
    # print(f"Applied scale factor {scale_factor} to compensate for reduced point density")
    
    return (downsampled_pos, downsampled_scale, downsampled_rot, 
            downsampled_features_dc, downsampled_features_rest, downsampled_opacity)


def color_correct(img: np.ndarray, ref: np.ndarray, num_iters: int = 5, eps: float = 0.5 / 255):
    """Warp `img` to match the colors in `ref_img`. (从render_views.py复制)"""
    if img.shape[-1] != ref.shape[-1]:
        raise ValueError(
            f'img\'s {img.shape[-1]} and ref\'s {ref.shape[-1]} channels must match'
        )
    num_channels = img.shape[-1]
    img_mat = img.reshape([-1, num_channels])
    ref_mat = ref.reshape([-1, num_channels])
    is_unclipped = lambda z: (z >= eps) & (z <= (1 - eps))  # z \in [eps, 1-eps].
    mask0 = is_unclipped(img_mat)

    # Because the set of saturated pixels may change after solving for a
    # transformation, we repeatedly solve a system `num_iters` times and update
    # our estimate of which pixels are saturated.
    for _ in range(num_iters):
        # Construct the left hand side of a linear system that contains a quadratic
        # expansion of each pixel of `img`.
        a_mat = []
        for c in range(num_channels):
            a_mat.append(img_mat[:, c:(c + 1)] * img_mat[:, c:])  # Quadratic term.
        a_mat.append(img_mat)  # Linear term.
        a_mat.append(np.ones_like(img_mat[:, :1]))  # Bias term.
        a_mat = np.concatenate(a_mat, axis=-1)
        warp = []
        for c in range(num_channels):
            # Construct the right hand side of a linear system containing each color
            # of `ref`.
            b = ref_mat[:, c]
            # Ignore rows of the linear system that were saturated in the input or are
            # saturated in the current corrected color estimate.
            mask = mask0[:, c] & is_unclipped(img_mat[:, c]) & is_unclipped(b)
            ma_mat = np.where(mask[:, None], a_mat, 0)
            mb = np.where(mask, b, 0) # pylint: disable=C0103
            # Solve the linear system. We're using the np.lstsq instead of np because
            # it's significantly more stable in this case, for some reason.
            w = np.linalg.lstsq(ma_mat, mb, rcond=-1)[0]
            assert np.all(np.isfinite(w))
            warp.append(w)
        warp = np.stack(warp, axis=-1)
        # Apply the warp to update img_mat.
        img_mat = np.clip(np.matmul(a_mat, warp), 0, 1)
    corrected_img = np.reshape(img_mat, img.shape)

    return corrected_img



def save_downsampled_data_as_ply(downsampled_data, ply_path):
    """
    将降采样数据保存为PLY文件，使用GaussianModel的save_ply方法
    
    Args:
        downsampled_data: 降采样后的点云数据 (pos, scale, rot, features_dc, features_rest, opacity)
        ply_path: PLY文件路径
    """
    try:
        pos, scale, rot, features_dc, features_rest, opacity = downsampled_data
        
        # 使用GaussianModel的save_ply方法保存
        from scene.gaussian_model import GaussianModel
        temp_gaussian = GaussianModel(3)  # sh_degree=3
        temp_gaussian._xyz = pos.detach() if torch.is_tensor(pos) else pos
        temp_gaussian._scaling = scale.detach() if torch.is_tensor(scale) else scale
        temp_gaussian._rotation = rot.detach() if torch.is_tensor(rot) else rot
        temp_gaussian._features_dc = features_dc.detach() if torch.is_tensor(features_dc) else features_dc
        temp_gaussian._features_rest = features_rest.detach() if torch.is_tensor(features_rest) else features_rest
        temp_gaussian._opacity = opacity.detach() if torch.is_tensor(opacity) else opacity
        
        # 保存PLY文件
        temp_gaussian.save_ply(ply_path)
        print(f"✅ 降采样数据已保存到PLY文件: {ply_path}")
        print(f"   包含 {pos.shape[0]} 个点")
        
        # 清理临时对象
        del temp_gaussian
        
    except Exception as e:
        print(f"❌ 保存降采样数据为PLY失败: {e}")
        import traceback
        traceback.print_exc()


def save_lod1_ply(downsampled_data, LOD_name, output_dir =None):
    """
    保存LOD1降采样后的点云为PLY文件
    
    Args:
        downsampled_data: 降采样后的点云数据
        ply_path: 原始PLY文件路径
        output_dir: 输出目录
    """
    try:
        pos, scale, rot, features_dc, features_rest, opacity = downsampled_data
        
        # 构建输出文件名
        lod1_ply_path = os.path.join(output_dir, f"{LOD_name}.ply")
        
        if os.path.exists(lod1_ply_path):
            print(f"have saved {lod1_ply_path}")
            return lod1_ply_path
    
        os.makedirs(output_dir, exist_ok=True)
        
        
        from scene.gaussian_model import GaussianModel
        temp_gaussian = GaussianModel(3)
        temp_gaussian._xyz = pos
        temp_gaussian._scaling = scale
        temp_gaussian._rotation = rot
        temp_gaussian._features_dc = features_dc
        temp_gaussian._features_rest = features_rest
        temp_gaussian._opacity = opacity
        
        temp_gaussian.save_ply(lod1_ply_path)
        print(f"LOD PLY文件已保存: {lod1_ply_path}")
        
        return lod1_ply_path
        
    except Exception as e:
        print(f"保存LOD1 PLY文件失败: {e}")
        return None
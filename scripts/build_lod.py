#!/usr/bin/env python3
"""
InfoLoD render_views 集成模块
提供与原始render_views.py相同接口的渲染函数，但使用InfoLoD的内存管理
"""

import os
import sys
import json
import torch
import yaml
import argparse
import easydict
import numpy as np
import random
from collections import deque
from scipy.spatial import KDTree
from tqdm import tqdm

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from infolod import InfoLoDSystem
from infolod.fisher import find_next_best_view
from gaussian_renderer import render
from scene.cameras import get_render_camera
from scene.scene_loader import SceneDataset
from utils.image_utils import  read_image, save_image

from infolod.utils import (
    monitor_gpu_memory,
    generate_cache_key,
    get_cache_filepath,
    save_partition_cache,
    load_lod1_cache,
    save_lod1_cache,
    spatial_downsample_gaussians,
    color_correct,
    load_partition_cache,
    save_downsampled_data_as_ply,
    save_lod1_ply,
)
from infolod.render_utils import (
    render_ground_truth_image_fast,
    create_gt_gaussian_model
)


def _format_experiment_tag(experiment_tag=None, pruning_ratio=None, scale_dilation_factor=None):
    if experiment_tag:
        return experiment_tag

    tag_parts = []
    if pruning_ratio is not None:
        tag_parts.append(f"pr{float(pruning_ratio):.3f}".replace('.', 'p'))
    if scale_dilation_factor is not None:
        tag_parts.append(f"sd{float(scale_dilation_factor):.3f}".replace('.', 'p'))
    return "_".join(tag_parts) if tag_parts else None


def _write_experiment_metadata(output_dir, experiment_tag=None, pruning_ratio=None,
                               scale_dilation_factor=None, lod_level=None,
                               base_cell_size=None, new_cell_size=None):
    if experiment_tag is None and pruning_ratio is None and scale_dilation_factor is None:
        return

    metadata_path = os.path.join(output_dir, "experiment_info.txt")
    with open(metadata_path, "w", encoding="utf-8") as file_obj:
        file_obj.write("InfoLoD sensitivity experiment metadata\n")
        file_obj.write("=" * 60 + "\n")
        file_obj.write(f"experiment_tag: {experiment_tag or '-'}\n")
        file_obj.write(f"pruning_ratio: {pruning_ratio}\n")
        file_obj.write(f"scale_dilation_factor: {scale_dilation_factor}\n")
        file_obj.write(f"lod_level: {lod_level}\n")
        file_obj.write(f"base_cell_size: {base_cell_size}\n")
        file_obj.write(f"new_cell_size: {new_cell_size}\n")

def generate_bfs_coverage_based_cameras(base_system, gaussians, cfg, bg, 
                                       num_candidates=64, top_k=6, 
                                       radius=2.0, d_threshold=1.0,
                                       image_size=(512, 512), max_iterations=1000,
                                       save_poses=True, output_dir=None,
                                       z_min_offset=0.5, z_max_offset=3.0,
                                       xy_margin=0.1, poses_filename="camera_poses_bfs.txt"):
    """
    基于空间覆盖率饱和约束的自监督LOD视角主动生成策略（BFS架构）
    
    该方法采用广度优先搜索，从场景中心的垂直向下视角开始，通过以下迭代闭环自动扩散与优选视角：
    1. 几何受限采样：在父视角周围半径r的球面上生成64个候选视角，使用拒绝采样确保光轴与Z轴夹角<90°
    2. 质量评估与优选：使用Fisher信息评分，截取Top-6高分视角
    3. 空间去重与饱和判定：使用KD-Tree检测空间冗余，若距离<d_threshold则剔除
    4. 自适应终止：队列排空时自动结束
    5. 位置约束：XY平面ROI限制 + Z轴高度夹层限制
    
    Args:
        base_system: 原始的LOD0系统
        gaussians: 高斯模型（用于Fisher信息计算）
        cfg: 配置对象
        bg: 背景颜色
        num_candidates: 每个父视角周围生成的候选视角数量（默认64）
        top_k: 从候选中选择的高分视角数量（默认6）
        radius: 候选视角生成的球面半径（默认2.0）
        d_threshold: 空间去重的最小间距阈值（默认1.0）
        image_size: 图像尺寸
        max_iterations: 最大迭代次数（防止无限循环）
        save_poses: 是否保存相机位姿到文件
        output_dir: 输出目录
        z_min_offset: 最低飞行高度相对于场景底部的偏移（默认0.5m）
        z_max_offset: 最高飞行高度相对于场景顶部的偏移（默认3.0m）
        xy_margin: XY平面边界收缩比例（默认0.1，即缩小10%作为安全边界）
    
    Returns:
        selected_cameras: 最终选中的相机列表
    """
    print("=== 基于空间覆盖率饱和的BFS视角生成策略 ===")
    print(f"参数: num_candidates={num_candidates}, top_k={top_k}, radius={radius}, d_threshold={d_threshold}")
    
    # 获取场景边界
    if base_system.point_data is not None:
        pos = base_system.point_data[0]
        min_bounds = torch.min(pos, dim=0).values.cpu()
        max_bounds = torch.max(pos, dim=0).values.cpu()
    else:
        min_bounds = torch.tensor([-5, -5, -2], dtype=torch.float32)
        max_bounds = torch.tensor([5, 5, 3], dtype=torch.float32)
    
    scene_center = (min_bounds + max_bounds) / 2
    scene_size = max_bounds - min_bounds
    
    print(f"场景中心: {scene_center.tolist()}")
    print(f"场景尺寸: {scene_size.tolist()}")
    
    # 计算位置约束边界
    # XY平面ROI：缩小xy_margin比例作为安全边界
    x_min = min_bounds[0] + scene_size[0] * xy_margin
    x_max = max_bounds[0] - scene_size[0] * xy_margin
    y_min = min_bounds[1] + scene_size[1] * xy_margin
    y_max = max_bounds[1] - scene_size[1] * xy_margin
    
    # Z轴高度夹层
    z_min = 0 - min_bounds[2] # 场景底部上方z_min_offset
    z_max = min_bounds[2] * 0.3 # 场景顶部上方z_max_offset

    print(f"位置约束:")
    print(f"  XY ROI: X[{x_min:.3f}, {x_max:.3f}], Y[{y_min:.3f}, {y_max:.3f}]")
    print(f"  Z高度夹层: [{z_min:.3f}, {z_max:.3f}]")
    
    device = "cpu"
    
    # 初始化：创建8个均匀分布在场景上方的种子节点
    # 在XY平面上使用3x3网格（去除中心点后为8个点）
    seed_z = - scene_size[2] * 0.3  # 种子高度：在场景上方
    seed_positions = []
    seed_cameras = []
    
    # 创建3x3网格的8个位置（去除中心位置）
    grid_offsets = [
        (-0.33, -0.33), (0, -0.33), (0.33, -0.33),  # 底部3个
             (0.0, 0.0),      (0.33, 0),      # 中间2个（去除中心点）
        (-0.33, 0.33),  (0, 0.33),  (0.33, 0.33), (-0.33, 0)    # 顶部3个
    ]
    
    print(f"创建8个种子相机，均匀分布在场景上方...")
    for idx, (x_ratio, y_ratio) in enumerate(grid_offsets):
        seed_pos = torch.tensor([
            scene_center[0] + x_ratio * scene_size[0] * 0.6,  # 在场景40%范围内分布
            scene_center[1] + y_ratio * scene_size[1] * 0.6,
            seed_z
        ])
        
        # 每个种子相机看向其正下方
        look_at = torch.tensor([
            seed_pos[0],
            seed_pos[1],
            scene_center[2]
        ])
        
        seed_camera = create_downward_camera(seed_pos, look_at, image_size, device)
        seed_positions.append(seed_pos.numpy())
        seed_cameras.append(seed_camera)
        
        print(f"  种子{idx+1}: 位置=({seed_pos[0]:.2f}, {seed_pos[1]:.2f}, {seed_pos[2]:.2f})")
    
    # BFS队列和最终数据集（初始化包含所有8个种子）
    queue = deque(seed_cameras)
    final_cameras = seed_cameras.copy()
    final_positions = seed_positions.copy()
    
    # 用于空间去重的KD-Tree（动态更新）
    kdtree = KDTree(final_positions)
    
    iteration = 0
    
    print("开始BFS视角扩散...")
    progress_bar = tqdm(desc="BFS视角生成", total=max_iterations)
    
    while queue and iteration < max_iterations:
        iteration += 1
        progress_bar.update(1)
        progress_bar.set_postfix({
            "Queue": len(queue),
            "Total": len(final_cameras),
            "Iter": iteration
        })
        
        # 从队列取出父视角
        parent_camera = queue.popleft()
        parent_pos = extract_camera_position(parent_camera)
        print(f"当前父视角: 位置={parent_pos.numpy()}")
        # 步骤1: 几何受限采样 - 在球面上生成候选视角
        candidate_cameras = []
        attempts = 0
        max_attempts = num_candidates * 10  # 防止拒绝采样陷入死循环
        
        if iteration%5 == 0:
            d_threshold+=0.03
            print("inscreas d d_threshold to ",d_threshold)
        if d_threshold > radius:
            break
        
        while len(candidate_cameras) < num_candidates and attempts < max_attempts:
            attempts += 1
            
            # 在球上随机采样位置
            theta = np.random.uniform(0, 2 * np.pi)
            phi = np.random.uniform(0, np.pi)
            
            # 采样半径（球内均匀）
            u = np.random.uniform(0, 1)
            radius_sampled = radius * (u ** (1/3))
            # print("radius_sampled ",radius_sampled)
            # 构造偏移
            offset = torch.tensor([
                radius_sampled * np.sin(phi) * np.cos(theta),
                radius_sampled * np.sin(phi) * np.sin(theta),
                radius_sampled * np.cos(phi)
            ])
            
            candidate_pos = parent_pos + offset
            
            # 位置约束检查：XY平面ROI + Z轴高度夹层
            if not (x_min <= candidate_pos[0] <= x_max and
                    y_min <= candidate_pos[1] <= y_max and
                    z_min <= candidate_pos[2] <= z_max):
                continue  # 超出边界，拒绝该候选
            
            # 随机生成一个look_at点，确保与z轴的夹角不大于90度
            # 可以通过在x,y方向上添加一个小的随机偏移，在z方向上保持略微向下
            look_at_offset_x = np.random.uniform(-0.1, 0.1)  # x方向上的小偏移
            look_at_offset_y = np.random.uniform(-0.1, 0.1)  # y方向上的小偏移
            look_at_offset_z = np.random.uniform(0.01, 0.05)  # z方向稍微向下，保证视角向下

            look_at = torch.tensor([
                candidate_pos[0].item() + look_at_offset_x,
                candidate_pos[1].item() + look_at_offset_y,
                candidate_pos[2].item() + look_at_offset_z  # 确保略微向下看
            ])
                       
            forward = look_at - candidate_pos
            forward_norm = forward / torch.norm(forward)
            
            # print("forward_norm ",forward_norm) 
            # 计算与Z轴（垂直向下，即[0, 0, -1]）的夹角
            z_axis = torch.tensor([0.0, 0.0, 1.0],dtype=forward.dtype, device=forward.device)
            cos_angle = torch.dot(forward_norm, z_axis)
            angle = torch.acos(torch.clamp(cos_angle, -1.0, 1.0))
            # print("angle ",angle)
            # 严格要求夹角 < 90度（俯视或斜视）
            # if angle < np.pi / 2:
            cam_pos_np = candidate_pos.numpy()
            distance, _ = kdtree.query(cam_pos_np)
            
            if distance <= d_threshold:
                continue
                
            if True:
                # print("angle ",angle)
                cam = create_downward_camera(candidate_pos, look_at, image_size, device, if_vertical=True)
                candidate_cameras.append((cam, candidate_pos))
                # print("cam ",cam.world_view_transform.T)
                # print("Accepted candidate:", candidate_pos)
            else:
                print("Rejected candidate due to angle constraint")        
        if len(candidate_cameras) == 0:
            continue
        
        # 步骤2: 质量评估与优选 - 使用Fisher信息评分
        camera_scores = []
        for cam, cam_pos in candidate_cameras: 
            best_idx, score, info_gain = find_next_best_view([cam], gaussians, cfg, bg)
            score_value = score.item() if isinstance(score, torch.Tensor) else score
            camera_scores.append((score_value, cam, cam_pos))
        
        # 按评分降序排序，选择Top-K
        camera_scores.sort(key=lambda x: x[0], reverse=True)
        top_candidates = camera_scores[:top_k]
        
        # 步骤3: 空间去重与饱和判定
        new_cameras_added = 0
        for score, cam, cam_pos in top_candidates:
            cam_pos_np = cam_pos.numpy()
            
            # 使用KD-Tree查询最近邻距离
            distance, _ = kdtree.query(cam_pos_np)
            # print("distance ",distance)
            # 如果距离大于阈值，说明这是"新鲜"区域
            if distance >= d_threshold:
                    
                queue.append(cam)
                final_cameras.append(cam)
                final_positions.append(cam_pos_np)
                new_cameras_added += 1
            
            # 更新KD-Tree
            kdtree = KDTree(final_positions)
        print(f"迭代 {iteration}: 新增视角 {new_cameras_added}, 队列长度 {len(queue)}, 总视角数 {len(final_cameras)}")

    
    progress_bar.close()
    
    # 步骤4: 自适应终止
    if len(queue) == 0:
        print(f"\n✅ BFS队列排空，算法自动终止")
    else:
        print(f"\n⚠️ 达到最大迭代次数 {max_iterations}，强制终止")
    
    print(f"最终生成 {len(final_cameras)} 个虚拟相机")
    print(f"空间密度: 平均间距 {d_threshold}m")
    
    # 统计位置分布
    if len(final_positions) > 0:
        positions_array = np.array(final_positions)
        print(f"位置统计:")
        print(f"  X范围: [{positions_array[:, 0].min():.3f}, {positions_array[:, 0].max():.3f}]")
        print(f"  Y范围: [{positions_array[:, 1].min():.3f}, {positions_array[:, 1].max():.3f}]")
        print(f"  Z范围: [{positions_array[:, 2].min():.3f}, {positions_array[:, 2].max():.3f}]")
    
    # 保存相机位姿到文件
    if save_poses and output_dir is not None:
        os.makedirs(output_dir, exist_ok=True)
        poses_file = os.path.join(output_dir, poses_filename)
        
        with open(poses_file, 'w') as f:
            f.write("# BFS Generated Camera Poses\n")
            f.write(f"# Total cameras: {len(final_cameras)}\n")
            f.write(f"# Position Constraints:\n")
            f.write(f"#   XY ROI: X[{x_min:.3f}, {x_max:.3f}], Y[{y_min:.3f}, {y_max:.3f}]\n")
            f.write(f"#   Z Layer: [{z_min:.3f}, {z_max:.3f}]\n")
            f.write(f"# Format: camera_id x y z qw qx qy qz\n")
            f.write("# Position (x,y,z) and Quaternion (qw,qx,qy,qz)\n")
            
            for idx, (camera, pos) in enumerate(zip(final_cameras, final_positions)):
                W2C = camera.world_view_transform.T
                R = W2C[:3, :3].cpu().numpy()
                # print("R ",R)
                # 从旋转矩阵转换为四元数
                from scipy.spatial.transform import Rotation
                rot = Rotation.from_matrix(R)
                quat = rot.as_quat()  # [qx, qy, qz, qw]
                
                # 写入格式: id x y z qw qx qy qz
                f.write(f"{idx} {pos[0]:.6f} {pos[1]:.6f} {pos[2]:.6f} "
                       f"{quat[3]:.6f} {quat[0]:.6f} {quat[1]:.6f} {quat[2]:.6f}\n")
        
        print(f"相机位姿已保存到: {poses_file}")
    
    return final_cameras


def load_cameras_from_poses_file(poses_file, image_size=(512, 512), device="cpu"):
    """
    从txt文件加载相机位姿并创建RenderCamera对象
    
    Args:
        poses_file: 位姿文件路径（格式: camera_id x y z qw qx qy qz）
        image_size: 图像尺寸 (H, W)
        device: 设备
        
    Returns:
        cameras: RenderCamera对象列表
    """
    from scipy.spatial.transform import Rotation
    
    print(f"从文件加载相机位姿: {poses_file}")
    
    cameras = []
    positions = []
    
    with open(poses_file, 'r') as f:
        for line in f:
            line = line.strip()
            if line.startswith('#') or len(line) == 0:
                continue
            
            parts = line.split()
            if len(parts) != 8:
                continue
            
            cam_id = int(parts[0])
            x, y, z = float(parts[1]), float(parts[2]), float(parts[3])
            qw, qx, qy, qz = float(parts[4]), float(parts[5]), float(parts[6]), float(parts[7])
            
            # colmap_to_custom.py 导出的 txt 约定为：
            # 位置是世界坐标下的相机中心 C，四元数是 W2C 旋转。
            camera_center = torch.tensor([x, y, z], dtype=torch.float32, device=device)
            positions.append(camera_center.cpu().numpy())

            rot = Rotation.from_quat([qx, qy, qz, qw])
            R = torch.from_numpy(rot.as_matrix()).float().to(device)
            t = -R @ camera_center

            extrinsic = torch.eye(4, device=device)
            extrinsic[:3, :3] = R
            extrinsic[:3, 3] = t
            
            # 内参矩阵 
            focal_length = image_size[1] * 0.65 #focal_length = image_size[1] * 1.03 0.65
            intrinsic = torch.tensor([
                [focal_length, 0, image_size[1] / 2],
                [0, focal_length, image_size[0] / 2],
                [0, 0, 1]
            ], device=device, dtype=torch.float32)
            
            camera = get_render_camera(image_size[0], image_size[1], extrinsic, intrinsic)
            cameras.append(camera)
    
    print(f"✅ 加载了 {len(cameras)} 个相机")
    if len(positions) > 0:
        positions = np.array(positions)
        print(f"位置范围:")
        print(f"  X: [{positions[:, 0].min():.3f}, {positions[:, 0].max():.3f}]")
        print(f"  Y: [{positions[:, 1].min():.3f}, {positions[:, 1].max():.3f}]")
        print(f"  Z: [{positions[:, 2].min():.3f}, {positions[:, 2].max():.3f}]")
    
    return cameras


def create_downward_camera(camera_pos, look_at, image_size, device, if_vertical=False):
    """
    创建垂直向下（俯视）的相机
    
    Args:
        camera_pos: 相机位置 [x, y, z]
        look_at: 观察目标位置 [x, y, z]
        image_size: 图像尺寸 (H, W)
        device: 设备
    
    Returns:
        RenderCamera对象
    """
    up_vector = torch.tensor([1.0, 0, 0.0],dtype=camera_pos.dtype, device=device)
    # print("look_at ",look_at," camera_pos ",camera_pos)
    # 构建相机坐标系
    forward = (look_at - camera_pos)
    forward = forward / torch.norm(forward)
    if if_vertical:
        forward = torch.tensor([0.0, 0.0, 1.0],dtype=camera_pos.dtype, device=device)
    # print("forward ",forward)
    right = torch.linalg.cross(forward, up_vector)
    if torch.norm(right) > 1e-6:
        right = right / torch.norm(right)
    else:
        right = torch.tensor([1.0, 0.0, 0.0])
    
    up = torch.linalg.cross(right, forward)
    up = up / torch.norm(up)
    
    R = torch.stack([right, up, forward], dim=0)
    # 构建外参矩阵 [R|t]
    extrinsic = torch.eye(4, device=device)
    extrinsic[:3, :3] = R
    extrinsic[:3, 3] = camera_pos.to(device)

    W2C = torch.linalg.inv(extrinsic)
    extrinsic[:3, 3] = W2C[:3, 3]
    extrinsic[3, 3] = 1.0
    
    # 内参矩阵
    focal_length = image_size[0] * 0.7
    intrinsic = torch.tensor([
        [focal_length, 0, image_size[1] / 2],
        [0, focal_length, image_size[0] / 2],
        [0, 0, 1]
    ], device=device, dtype=torch.float32)
    
    camera = get_render_camera(image_size[0], image_size[1], extrinsic, intrinsic)
    return camera


def extract_camera_position(camera):
    """
    从RenderCamera对象中提取相机位置
    
    Args:
        camera: RenderCamera对象
    
    Returns:
        position: 相机位置 [x, y, z]
    """
    # 从world_view_transform（W2C）中提取相机位置
    # C = -R^T * t
    W2C = camera.world_view_transform.T  # [4, 4]
    R = W2C[:3, :3]
    t = W2C[:3, 3]
    
    camera_pos = -R.T @ t
    return camera_pos.cpu()


# 根据Fisher信息选择最佳的前k个虚拟视角
def select_best_virtual_cameras(virtual_cameras, gaussians, k=20,cfg=None,bg=None):
    """
    使用Fisher信息选择最佳的k个虚拟视角
    
    Args:
        virtual_cameras: 生成的虚拟相机列表
        gaussians: 高斯模型
        k: 要选择的相机数量
    
    Returns:
        selected_cameras: 选中的最佳k个相机
    """
    camera_scores = []
    
    for idx, cam in enumerate(virtual_cameras):
        # 使用Fisher信息计算相机评分 - 注意find_next_best_view返回(best_idx, best_score, best_info_gain)
        best_idx, score, info_gain = find_next_best_view([cam], gaussians, cfg, bg)
        # score是torch.Tensor，需要转换为Python数值
        score_value = score.item() if isinstance(score, torch.Tensor) else score
        camera_scores.append((score_value, idx, cam))
         # 按评分降序排序，选择前k个
         
    camera_scores.sort(key=lambda x: x[0], reverse=True)
    selected_cameras = [cam for _, _, cam in camera_scores[:k]]
    
    print(f"Selected top {len(selected_cameras)} cameras based on Fisher information")
    for i, (score, idx, _) in enumerate(camera_scores[:k]):  # Print top k scores
        print(f"Rank {i+1}: Camera {idx}, Fisher Score: {score:.6f}")
    
    return selected_cameras       

def train_downsampled_data_with_virtual_views(base_system, downsampled_ply_path, render_sh_degree, cfg=None, 
                                              view_selection_strategy='bfs_coverage',
                                              camera_poses_type='bfs',lod_level = 1):
    """
    使用虚拟视角训练降采样数据，通过load_ply从PLY文件导入训练
    
    Args:
        base_system: 原始的LOD0系统（用于生成ground truth）
        downsampled_ply_path: 降采样PLY文件路径
        render_sh_degree: 渲染球谐阶数
        cfg: 可选的配置对象
        view_selection_strategy: 视角选择策略
            - 'random': 随机生成固定数量的视角
            - 'fisher': 生成大量视角后使用Fisher信息选择最佳子集
            - 'bfs_coverage': 基于BFS和空间覆盖率饱和的自适应生成（推荐）
    
    Returns:
        优化后的降采样数据
    """
    print("=== 开始基于虚拟视角的降采样数据训练 (从PLY文件加载) ===")
    
    # 训练配置 - 参考train.py的设置
    training_config = {
        'iterations': 5000,           # 训练迭代次数 (参考train.py)
        'batch_size': 1,              # 批大小
        'position_lr_init':  0.00000,  # 位置学习率 (参考train.py)0.000006
        'position_lr_final': 0.00000, # 位置学习率最终值0.000006
        'feature_lr': 0.0025,         # 特征学习率
        'opacity_lr': 0.05,           # 透明度学习率
        'scaling_lr': 0.001,          # 缩放学习率
        'rotation_lr': 0.0005,         # 旋转学习率
        'lambda_dssim': 0.2,          # SSIM损失权重 (参考train.py)
        'image_size': (864, 1153),     # 图像尺寸 'image_size': (864, 1153), (1066, 1600),
        'log_interval': 500,           # 日志打印间隔
        'eval_interval': 500,         # 评估间隔
        'white_background': False,    # 背景设置
        'random_background': False,
    }
    
    device = torch.device("cuda")
    
    # 背景设置 - 参考train.py
    bg_color = [1, 1, 1] if training_config['white_background'] else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device=device)
    bg = torch.rand((3), device=device) if training_config['random_background'] else background
       
    # 第一步：创建GaussianModel并通过load_ply加载数据
    from scene.gaussian_model import GaussianModel
    local_gaussian = GaussianModel(sh_degree=3)
    monitor_gpu_memory("before local_gaussian.load_ply")
    # print(f"通过load_ply加载降采样数据: {downsampled_ply_path}")
    local_gaussian.load_ply(downsampled_ply_path, device="cuda")
    # print(f"✅ 已通过load_ply加载 {local_gaussian.get_xyz.shape[0]} 个点")
    
    # # 对高斯的尺度应用缩放因子
    scale_factor_multiplier = lod_level  # 可以根据需要调整这个值
    scale_factor = torch.tensor((1.1**scale_factor_multiplier), dtype=local_gaussian._scaling.dtype, device=local_gaussian._scaling.device)
    scale_factor = torch.log(scale_factor)
    
    # 应用到scaling参数（在log空间）
    # with torch.no_grad():
    #     local_gaussian._scaling.data = local_gaussian._scaling.data - scale_factor
    
    # print(f"已对高斯尺度应用缩放因子: 1.2^{scale_factor_multiplier} = {torch.exp(scale_factor).item():.4f}")
    
    # 第二步：设置训练参数和优化器
    training_args = type('TrainingArgs', (), {
        'position_lr_init': training_config['position_lr_init'],
        'position_lr_final': training_config['position_lr_final'],
        'position_lr_delay_mult': 0.01,
        'position_lr_max_steps': training_config['iterations'],
        'feature_lr': training_config['feature_lr'],
        'opacity_lr': training_config['opacity_lr'],
        'scaling_lr': training_config['scaling_lr'],
        'rotation_lr': training_config['rotation_lr'],
        'percent_dense': 0.01, #usless but keep it
        'appearance_network_lr': 0.001, #usless but keep it
        'appearance_embeddings_lr': 0.001 #usless but keep it
    })()
    
    local_gaussian.training_setup(training_args)
    
    # # 验证加载成功
    # print("验证参数加载:")
    # print(f"  _xyz: shape={local_gaussian._xyz.shape}, requires_grad={local_gaussian._xyz.requires_grad}")
    # print(f"  _scaling: shape={local_gaussian._scaling.shape}, requires_grad={local_gaussian._scaling.requires_grad}")
    # print(f"  _rotation: shape={local_gaussian._rotation.shape}, requires_grad={local_gaussian._rotation.requires_grad}")
    # print(f"  _features_dc: shape={local_gaussian._features_dc.shape}, requires_grad={local_gaussian._features_dc.requires_grad}")
    # print(f"  _opacity: shape={local_gaussian._opacity.shape}, requires_grad={local_gaussian._opacity.requires_grad}")
    
    # 生成虚拟相机视角 - 根据策略选择
    print(f"生成虚拟相机视角... (策略: {view_selection_strategy})")
    monitor_gpu_memory("before virtual camera generation")
    
    # 检查是否存在预生成的相机位姿文件
    poses_file = None
    if cfg is not None and hasattr(cfg, 'output_dirpath'):
        # 根据 camera_poses_type 参数选择对应的文件
        poses_filename = f"camera_poses_{camera_poses_type}.txt"
        poses_file_path = os.path.join(cfg.output_dirpath, poses_filename)
        if os.path.exists(poses_file_path):
            poses_file = poses_file_path
            print(f"使用相机位姿类型: {camera_poses_type}")
        else:
            print(f"未找到指定的相机位姿文件: {poses_file_path}")
    
    if poses_file is not None:
        # 从txt文件加载预生成的相机位姿
        print(f"发现预生成的相机位姿文件，直接加载...")
        virtual_cameras = load_cameras_from_poses_file(
            poses_file, 
            image_size=training_config['image_size'],
            device="cpu"
        )
        print(f"从文件加载了 {len(virtual_cameras)} 个虚拟视角")
        
    # 预创建GT高斯模型以避免每次迭代时重复创建 - 性能优化
    # print("预创建Ground Truth高斯模型...")
    monitor_gpu_memory("before create_gt_gaussian_model")
    # gt_gaussian = create_gt_gaussian_model(base_system, render_sh_degree)
    gt_gaussian = GaussianModel(sh_degree=3)
    gt_gaussian.load_ply(os.path.join(cfg.output_dirpath, "point_cloud.ply"), device="cuda")
    
    if gt_gaussian is None:
        print("❌ 无法创建GT高斯模型，训练终止")
        # 返回未经训练的数据
        return (
            local_gaussian.get_xyz.detach(),
            local_gaussian.get_scaling.detach(), 
            local_gaussian.get_rotation.detach(),
            local_gaussian.get_features_dc.detach(),
            local_gaussian.get_features_rest.detach(),
            local_gaussian.get_opacity.detach()
        )
    monitor_gpu_memory("after create_gt_gaussian_model")
    
    # 创建虚拟视角数据集 - 模拟train.py的SceneDataset
    virtual_views_info = []
    for i, camera in enumerate(virtual_cameras):
        # 构造view_info格式
        view_info = {
            'view_id': i,
            'camera': camera,
            'extrinsic': camera.world_view_transform.T,  # [4, 4]
            'intrinsic': camera.intrinsic,  # [3, 3]
            'image_height': training_config['image_size'][0],
            'image_width': training_config['image_size'][1],
        }
        virtual_views_info.append(view_info)
    
    # 准备渲染配置 - 参考train.py
    render_cfg = create_render_config_for_training(training_config)
    
    # 损失函数设置 - 参考train.py
    from utils.loss_utils import l1_loss, ssim
    try:
        from fused_ssim import fused_ssim
        FUSED_SSIM_AVAILABLE = True
    except:
        FUSED_SSIM_AVAILABLE = False
    
    # 训练循环 - 参考train.py的主训练循环
    print("开始训练循环...")
    loss_history = []
    ema_loss_for_log = 0.0
    
    progress_bar = tqdm(range(training_config['iterations']), desc="训练降采样数据")
    
    # local_gaussian._xyz.requires_grad = False #debug
    # local_gaussian._opacity.requires_grad = False #debug
    
    for iteration in progress_bar:
        iter_idx = iteration + 1
        
        # 更新学习率 - 参考train.py
        local_gaussian.update_learning_rate(iter_idx)
        
        # 每1000次迭代提升SH度数 - 参考train.py
        if iter_idx % 10000 == 0:
            local_gaussian.oneupSHdegree()
        
        # 随机选择虚拟视角 - 模拟train.py的数据加载
        view_idx = torch.randint(0, len(virtual_views_info), (1,)).item()
        view_info = virtual_views_info[view_idx]
        camera_render = view_info['camera']
        

        # 渲染当前降采样数据 - 参考train.py的渲染流程
        if cfg is not None:
            render_pkg = render(camera_render, local_gaussian, cfg, bg)
        else:
            render_pkg = render(camera_render, local_gaussian, render_cfg, bg)
        image_rendered = render_pkg["render"]   # [3, H, W]
        
        # 生成ground truth图像 - 使用预创建的GT模型
        with torch.no_grad():
            if cfg is not None:
                gt_image = render_ground_truth_image_fast(gt_gaussian, camera_render, cfg, background)
            else:
                gt_image = render_ground_truth_image_fast(gt_gaussian, camera_render, render_cfg, background)
            if gt_image is None:
                print("the gt_image is None, skipping this view")
                continue  # 跳过无法渲染的视角
        
        # 计算损失 - 参考train.py的损失计算
        l1_loss_photo = l1_loss(image_rendered, gt_image)
        
        if FUSED_SSIM_AVAILABLE:
            ssim_value = fused_ssim(image_rendered.unsqueeze(0), gt_image.unsqueeze(0))
        else:
            ssim_value = ssim(image_rendered, gt_image)
        
        # 组合损失 - 参考train.py
        loss_photo = (1.0 - training_config['lambda_dssim']) * l1_loss_photo + training_config['lambda_dssim'] * (1.0 - ssim_value)
        
        # 添加scaling正则化 - 参考train.py
        loss_scaling = local_gaussian.get_scaling.prod(dim=1).mean()
        loss = loss_photo + 0.01 * loss_scaling
        
        # 反向传播
        loss.backward()
        
        # 记录损失历史
        loss_history.append(loss.item())
        
        # EMA损失记录 - 参考train.py
        ema_loss_for_log = 0.4 * loss.item() + 0.6 * ema_loss_for_log
        
        # 更新进度条
        if iter_idx % 10 == 0:
            progress_bar.set_postfix({"Loss": f"{ema_loss_for_log:.7f}"})
        
        # 详细日志输出
        if iter_idx % training_config['log_interval'] == 0:
            print(f"Iteration {iter_idx}/{training_config['iterations']}: Loss = {loss.item():.6f}")
            print(f"  L1: {l1_loss_photo.item():.6f}, SSIM: {ssim_value.item():.6f}")
            print(f"  Scaling reg: {loss_scaling.item():.6f}")
            print(f"  Learning rate: {local_gaussian.optimizer.param_groups[0]['lr']:.8f}")
            
            # 保存渲染图像和GT图像
            try:
                from utils.image_utils import save_image
                
                # 创建图像保存目录
                
                img_save_dir = os.path.join(cfg.output_dirpath, "training_images")
                
                os.makedirs(img_save_dir, exist_ok=True)
                
                # 保存降采样模型渲染的图像
                rendered_img_path = os.path.join(img_save_dir, f"iter_{iter_idx:05d}_rendered.png")
                image_rendered = torch.clamp(image_rendered, 0.0, 1.0)
                image_rendered = image_rendered.permute(1, 2, 0).cpu().detach().numpy()
                save_image(image_rendered, rendered_img_path)
                
                # 保存Ground Truth图像
                gt_img_path = os.path.join(img_save_dir, f"iter_{iter_idx:05d}_gt.png")
                gt_image = torch.clamp(gt_image, 0.0, 1.0)
                gt_image = gt_image.permute(1, 2, 0).cpu().detach().numpy()
                save_image(gt_image, gt_img_path)
                
                # print(f"  保存图像: {rendered_img_path} 和 {gt_img_path}")
            except Exception as e:
                print(f"  保存图像失败: {e}")
        
        # *** 关键修改：禁用稠密化和透明度重置 ***
        # 原train.py中的稠密化逻辑被注释掉
        # if iteration < cfg.densify_until_iter:
        #     local_gaussian.densify_and_prune(...)
        # if iteration % cfg.opacity_reset_interval == 0:
        #     local_gaussian.reset_opacity()
        
        # 但保留梯度统计用于监控（不实际执行稠密化）
        # with torch.no_grad():
        #     viewspace_point_tensor = render_pkg["viewspace_points"]
        #     visibility_filter = render_pkg["visibility_filter"]
        #     radii = render_pkg["radii"]
            
        #     # 记录统计信息但不执行稠密化
        #     local_gaussian.max_radii2D[visibility_filter] = torch.max(
        #         local_gaussian.max_radii2D[visibility_filter], radii[visibility_filter]
        #     )
        #     local_gaussian.add_densification_stats(viewspace_point_tensor, visibility_filter)
        
        # 优化器步骤 - 参考train.py
        local_gaussian.optimizer.step()
        local_gaussian.optimizer.zero_grad(set_to_none=True)
        
        # 评估间隔 - 参考train.py的评估逻辑
        if iter_idx % training_config['eval_interval'] == 0 and iter_idx > 0:
            print(f"  评估: 当前点数 {local_gaussian.get_xyz.shape[0]} (稠密化被禁用)")
            
            # # 简单的训练质量评估
            # with torch.no_grad():
            #     from utils.image_utils import psnr
            #     psnr_value = psnr(image_rendered, gt_image).mean()
            #     print(f"  当前PSNR: {psnr_value.item():.2f}")

    
    # 训练完成统计
    if loss_history:
        # 计算LOD等级（从downsampled_ply_path中提取）
        lod_level = 0
        if "lod" in downsampled_ply_path.lower():
            import re
            match = re.search(r'lod(\d+)', downsampled_ply_path.lower())
            if match:
                lod_level = int(match.group(1))
        
        training_info = (
            f"训练完成! 最终损失: {loss_history[-1]:.6f}\n"
            f"损失改进: {loss_history[0]:.6f} -> {loss_history[-1]:.6f} "
            f"({((loss_history[0]-loss_history[-1])/loss_history[0]*100):.1f}%)\n"
            f"训练后点数: {local_gaussian.get_xyz.shape[0]} (与训练前一致，无稠密化)\n"
        )
        
        print(training_info.strip())
        
        # 增量写入训练日志到txt文件
        if cfg is not None and hasattr(cfg, 'output_dirpath'):
            log_file = os.path.join(cfg.output_dirpath, "lod_training_log.txt")
            try:
                with open(log_file, 'a', encoding='utf-8') as f:
                    f.write(f"\n{'='*60}\n")
                    f.write(f"LOD等级: {lod_level}\n")
                    f.write(f"训练时间: {os.path.basename(downsampled_ply_path)}\n")
                    f.write(f"视角选择策略: {view_selection_strategy}\n")
                    f.write(training_info)
                    f.write(f"训练迭代次数: {training_config['iterations']}\n")
                    f.write(f"虚拟视角数量: {len(virtual_cameras)}\n")
                    f.write(f"{'='*60}\n")
                print(f"✅ 训练日志已追加到: {log_file}")
            except Exception as e:
                print(f"❌ 写入训练日志失败: {e}")
    else:
        print("训练过程中没有成功的迭代")
    
    
    pos = local_gaussian._xyz.detach().cpu()
    scale = local_gaussian._scaling.detach().cpu()  
    rot = local_gaussian._rotation.detach().cpu()  
    features_dc = local_gaussian._features_dc.detach().cpu()
    features_rest = local_gaussian._features_rest.detach().cpu()
    opacity = local_gaussian._opacity.detach().cpu()  
    
    # 返回优化后的数据
    optimized_downsampled_data = (
        pos, scale, rot, features_dc, features_rest, opacity
    )
    del virtual_views_info,virtual_cameras
    del gt_image,image_rendered,render_pkg
    del local_gaussian,gt_gaussian
    # 强制清理显存
    torch.cuda.empty_cache()
    print("✅ 训练资源已清理，显存已释放")
    monitor_gpu_memory("after train_downsampled_data_with_virtual_views")
    
    return optimized_downsampled_data




def generate_virtual_cameras_around_scene(base_system, num_views=30, image_size=(512, 512)):
    """
    在场景Z方向上生成虚拟相机视角，垂直向下看（俯视）
    """
    print("分析场景边界...")
    
    # 从点云数据获取边界
    if base_system.point_data is not None:
        pos = base_system.point_data[0]
        min_bounds = torch.min(pos, dim=0).values.cpu()
        max_bounds = torch.max(pos, dim=0).values.cpu()
    else:
        min_bounds = torch.tensor([-5, -5, -2], dtype=torch.float32)
        max_bounds = torch.tensor([5, 5, 3], dtype=torch.float32)
    
    # 计算场景中心和范围
    scene_center = (min_bounds + max_bounds) / 2
    scene_size = max_bounds - min_bounds
    
    print(f"场景中心: {scene_center.tolist()}")
    print(f"场景尺寸: {scene_size.tolist()}")
    print(f"Z范围: [{min_bounds[2]:.3f}, {max_bounds[2]:.3f}]")
    
    virtual_cameras = []
    # device = torch.device("cuda" if torch.cuda.is_available() else "cpu")、
    device = "cpu"
    
    # 计算Z方向的高度范围（在场景上方）
    z_min = max_bounds[2]  # 从场景顶部开始
    z_max = max_bounds[2] + scene_size[2] * 0.5  # 到场景顶部上方1.0倍高度

    for i in range(num_views):
        # 在Z方向上均匀或随机分布相机高度
        # 使用均匀分布使相机在不同高度覆盖场景
        z_ratio = (i / max(num_views - 1, 1))  # 0到1的均匀分布
        camera_z = 0 + z_ratio 
        
        # 在XY平面上随机分布相机位置
        # 让相机覆盖场景的不同XY位置
        x_offset = (torch.rand(1) - 0.5) * scene_size[0] * 0.8  # 在场景X范围的80%内
        y_offset = (torch.rand(1) - 0.5) * scene_size[1] * 0.8  # 在场景Y范围的80%内
        
        camera_pos = torch.tensor([
            scene_center[0] + x_offset.item(),
            scene_center[1] + y_offset.item(),
            camera_z
        ])
        
        # 相机垂直向下看（朝向场景中心在XY平面上的投影）
        look_at = torch.tensor([
            scene_center[0] + x_offset.item(),   # 稍微偏向相机下方
            scene_center[1] + y_offset.item(),
            scene_center[2]  # 看向场景中心高度
        ])
        
        # 
        up_vector = torch.tensor([1.0, 0, 0.0])
        
        # 构建相机坐标系
        forward = (look_at - camera_pos)
        forward = forward / torch.norm(forward)
        
        right = torch.linalg.cross(forward, up_vector)
        if torch.norm(right) > 1e-6:
            right = right / torch.norm(right)
        else:
            right = torch.tensor([1.0, 0.0, 0.0])
        
        up = torch.linalg.cross(right, forward)
        up = up / torch.norm(up)
        
        # 构建外参矩阵 [R|t]
        extrinsic = torch.eye(4, device=device)
        extrinsic[:3, 0] = torch.tensor([1,0,0]).to(device)  # 调整X轴方向以适应图像坐标系
        extrinsic[:3, 1] = torch.tensor([0,1,0]).to(device) 
        extrinsic[:3, 2] = torch.tensor([0,0,1]).to(device) 
        extrinsic[:3, 3] = camera_pos.to(device)
        # print("extrinsic ",extrinsic)
        W2C = torch.linalg.inv(extrinsic)
        # print("W2C ",W2C)
        extrinsic[:3, 3] = W2C[:3, 3]
        extrinsic[3, 3] = 1.0 
        # 内参矩阵
        focal_length = image_size[0] * 0.7  # 合理的焦距
        intrinsic = torch.tensor([
            [focal_length, 0, image_size[1] / 2],
            [0, focal_length, image_size[0] / 2], 
            [0, 0, 1]
        ], device=device, dtype=torch.float32)
        
        # 创建相机对象
        try:
            camera_render = get_render_camera(image_size[0], image_size[1], extrinsic, intrinsic)
            virtual_cameras.append(camera_render)
            
            # if (i + 1) % 10 == 0:
            #     print(f"  创建相机 {i+1}/{num_views}: 高度={camera_z:.3f}, 位置=({camera_pos[0]:.2f}, {camera_pos[1]:.2f}, {camera_pos[2]:.2f})")
        except Exception as e:
            print(f"创建相机 {i} 失败: {e}")
            continue
    
    # print(f"成功创建 {len(virtual_cameras)} 个垂直俯视虚拟相机")
    # print(f"相机高度范围: [{z_min:.3f}, {z_max:.3f}]")
    return virtual_cameras


def create_render_config_for_training(training_config):
    """
    创建用于训练的渲染配置对象，参考train.py的设置
    """
    import easydict
    
    render_cfg = easydict.EasyDict({
        'white_background': training_config.get('white_background', False),
        'random_background': training_config.get('random_background', False),
        'convert_SHs_python': False,
        'compute_cov3D_python': False,
        'debug': False,
        
        # train.py中的其他相关配置
        'lambda_dssim': training_config.get('lambda_dssim', 0.2),
        'depth_inv_loss': False,  # 禁用深度损失
        'pesudo_loss': False,     # 禁用伪损失
    })
    
    return render_cfg





def create_lod_system(cell_size, bucket_stride, render_sh_degree, cfg=None,
                     view_selection_strategy='bfs_coverage', camera_poses_type='bfs',
                     pruning_ratio=None, scale_dilation_factor=None, experiment_tag=None):
    """
    创建多级LOD系统
    
    Args:
        cell_size: 基础cell尺寸
        bucket_stride: 桶步长
        render_sh_degree: 渲染球谐阶数
        cfg: 配置对象
        view_selection_strategy: 视角选择策略
            - 'random': 随机生成固定数量的视角
            - 'fisher': 生成大量视角后使用Fisher信息选择最佳子集
            - 'bfs_coverage': 基于BFS和空间覆盖率饱和的自适应生成（推荐）
        camera_poses_type: 相机位姿类型 ('bfs', 'uniform', 'random')
    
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
    
    ply_path = os.path.join(cfg.output_dirpath, "point_cloud.ply")
    # # 确保总是加载原始PLY数据（用于创建LOD1）
    print(f"Loading PLY data from: {ply_path}")
    lod0_system.load_ply(ply_path, max_sh_degree=3)
    
    # 尝试使用缓存进行空间分区
    used_cache = setup_spatial_partition_with_cache(
        lod0_system, ply_path, cell_size, bucket_stride, True, True
    )
    if not used_cache:
        print("load cache failed, performing normal spatial partition...")
        lod0_system.setup_spatial_partition()
        
    lod0_system.setup_render_manager()
    lod_systems['lod0'] = lod0_system
    
    # 计算场景边界，确定需要多少个LOD层级
    if lod0_system.point_data is not None:
        pos = lod0_system.point_data[0]
        min_bounds = torch.min(pos, dim=0).values.cpu()
        max_bounds = torch.max(pos, dim=0).values.cpu()
        scene_size = max_bounds - min_bounds
        
        print(f"\n场景尺寸: X={scene_size[0]:.2f}, Y={scene_size[1]:.2f}, Z={scene_size[2]:.2f}")
        
        # 计算需要多少层LOD才能让一个cell覆盖整个场景
        # 取XY方向的最大值作为参考
        max_scene_extent = max(scene_size[0].item(), scene_size[1].item())
        
        lod_level = 1
        
        # 循环创建LOD层级，直到cell size可以覆盖整个场景
        while True:
            # 计算当前LOD的cell size
            new_cell_size = ( # 其实用处不大只用来判断是否覆盖整个场景了
                cell_size[0] * (2 ** lod_level),
                cell_size[1] * (2 ** lod_level),
                cell_size[2]  # Z方向保持不变
            )
            
            # 检查是否已经可以覆盖整个场景
            if new_cell_size[0] >= max_scene_extent and new_cell_size[1] >= max_scene_extent:
                print(f"\nLOD{lod_level} cell size ({new_cell_size[0]:.2f}, {new_cell_size[1]:.2f}, {new_cell_size[2]:.2f}) "
                      f"已可覆盖场景 (extent={max_scene_extent:.2f})")
                print(f"创建LOD{lod_level}后停止")
                # 创建最后一个LOD
                print(f"\n=== Creating LOD {lod_level} (Downsampled Resolution) ===")
                lod_system = create_downsampled_lod(
                    lod0_system, new_cell_size, bucket_stride, render_sh_degree,
                    ply_path=ply_path, cfg=cfg, lod_level=lod_level,
                    view_selection_strategy=view_selection_strategy,
                    pruning_ratio=pruning_ratio,
                    scale_dilation_factor=scale_dilation_factor,
                    experiment_tag=experiment_tag
                )
                lod_systems[f'lod{lod_level}'] = lod_system
                break
            
            # 创建当前LOD层级
            print(f"\n=== Creating LOD {lod_level} (Downsampled Resolution) ===")
            print(f"Cell size: ({new_cell_size[0]:.2f}, {new_cell_size[1]:.2f}, {new_cell_size[2]:.2f})")
            
            lod_system = create_downsampled_lod(
                lod0_system, new_cell_size, bucket_stride, render_sh_degree,
                ply_path=ply_path, cfg=cfg, lod_level=lod_level,
                view_selection_strategy=view_selection_strategy,
                camera_poses_type=camera_poses_type,
                pruning_ratio=pruning_ratio,
                scale_dilation_factor=scale_dilation_factor,
                experiment_tag=experiment_tag
            )
            lod_systems[f'lod{lod_level}'] = lod_system
            
            lod_level += 1
            
            # 安全检查：防止无限循环（最多创建3层LOD）
            if lod_level > 2:
                print(f"\n警告：已创建{lod_level}层LOD，达到最大限制，停止创建")
                break
        
        print(f"\n✅ 总共创建了 {len(lod_systems)} 个LOD层级 (LOD0 到 LOD{lod_level-1})")
    else:
        # 如果无法获取场景边界，使用默认的单层LOD1
        print("\n警告：无法获取场景边界，使用默认的单层LOD1")
        lod1_cell_size = (cell_size[0] * 2, cell_size[1] * 2, cell_size[2])
        lod1_system = create_downsampled_lod(
            lod0_system, lod1_cell_size, bucket_stride, render_sh_degree,
            ply_path=ply_path, cfg=cfg,
            view_selection_strategy=view_selection_strategy,
            pruning_ratio=pruning_ratio,
            scale_dilation_factor=scale_dilation_factor,
            experiment_tag=experiment_tag
        )
        lod_systems['lod1'] = lod1_system
    
    return lod_systems


def create_downsampled_lod(base_system, new_cell_size, bucket_stride, 
                           render_sh_degree, ply_path=None, cfg=None, lod_level=1,
                           view_selection_strategy='bfs_coverage', camera_poses_type='bfs',
                           pruning_ratio=None, scale_dilation_factor=None,
                           experiment_tag=None): 
    """
    创建降采样的LOD级别，支持缓存加载和保存
    
    Args:
        base_system: 基础LOD系统
        new_cell_size: 新的cell尺寸
        bucket_stride: 桶步长
        render_sh_degree: 渲染球谐阶数
        ply_path: 原始PLY文件路径（用于缓存）
        cfg: 配置对象
        lod_level: LOD层级（1, 2, 3...）
        view_selection_strategy: 视角选择策略 ('random', 'fisher', 'bfs_coverage')
    
    Returns:
        新的LOD系统
    """
    print(f"Creating LOD{lod_level} with cell size: {new_cell_size}")
    lod_output_root = os.path.join(cfg.output_dirpath, "lod_data")
    run_tag = _format_experiment_tag(
        experiment_tag=experiment_tag,
        pruning_ratio=pruning_ratio,
        scale_dilation_factor=scale_dilation_factor
    )
    output_dir = lod_output_root if run_tag is None else os.path.join(lod_output_root, run_tag)
    os.makedirs(output_dir, exist_ok=True)
    _write_experiment_metadata(
        output_dir,
        experiment_tag=run_tag,
        pruning_ratio=pruning_ratio,
        scale_dilation_factor=scale_dilation_factor,
        lod_level=lod_level,
        base_cell_size=base_system.cell_size,
        new_cell_size=new_cell_size,
    )
    
    # 尝试加载对应LOD层级的缓存
    cache_data = None
    cache_data = load_lod1_cache(ply_path, new_cell_size, bucket_stride, lod_level=lod_level)

    # if cache_data is not None:
    if False:
        print(f"使用LOD{lod_level}缓存数据...")
        
        # # 从缓存恢复降采样数据
        # downsampled_data = (
        #     cache_data['downsampled_pos'],
        #     cache_data['downsampled_scale'],
        #     cache_data['downsampled_rot'],
        #     cache_data['downsampled_features_dc'],
        #     cache_data['downsampled_features_rest'],
        #     cache_data['downsampled_opacity']
        # )
        
        # 创建LOD系统
        lod_system = InfoLoDSystem(
            cell_size=new_cell_size,
            bucket_stride=bucket_stride,
            render_sh_degree=render_sh_degree
        )
        
        # 设置降采样后的数据
        lod_system.point_data = downsampled_data
        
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
        
        downsampled_count = downsampled_data[0].shape[0]
        print(f"从缓存加载LOD{lod_level}: {downsampled_count} 个点")
        
    else:
        # 创建新的LOD系统
        lod_system = InfoLoDSystem(
            cell_size=base_system.cell_size,
            bucket_stride=bucket_stride,
            render_sh_degree=render_sh_degree
        )
        
        # PLY 文件保持原始命名，实验参数记录到输出目录的 txt 中。
        optimized_name = f"optimized_lod{lod_level}.ply"
        origin_name = f"origin_lod{lod_level}.ply"
        optimized_ply_path = os.path.join(output_dir, optimized_name)
        origin_ply_path = os.path.join(output_dir, origin_name)
        
        if not os.path.exists(optimized_ply_path):
            print(f"未找到 optimized_lod{lod_level}.ply, 开始降采样过程...")

            if not os.path.exists(origin_ply_path):
                print(f"未找到 origin_lod{lod_level}.ply, 开始生成降采样PLY文件...")
                
                if base_system.point_data is None:# 获取原始数据
                    raise ValueError("Base system must have loaded point data")
                
                pos, scale, rot, features_dc, features_rest, opacity = base_system.point_data
                
                downsampled_data = spatial_downsample_gaussians(
                    pos, scale, rot, features_dc, features_rest, opacity, 
                    original_cell_size=base_system.cell_size,
                    new_cell_size=base_system.cell_size, lod_level=lod_level,
                    pruning_ratio=pruning_ratio,
                    scale_dilation_factor=scale_dilation_factor
                )
                
                # 第一步：保存降采样后的PLY文件到本地
                downsampled_ply_path = save_lod1_ply(downsampled_data, f"origin_lod{lod_level}", output_dir)
                print(f"降采样PLY文件已保存到: {downsampled_ply_path}")                
            else:
                downsampled_ply_path = origin_ply_path
                print(f"找到 origin_lod{lod_level}.ply，跳过生成步骤...")

            if True:
                # 第二步：通过load_ply加载并进行优化训练
                downsampled_data = train_downsampled_data_with_virtual_views(
                    base_system, downsampled_ply_path, render_sh_degree, cfg=cfg,
                    view_selection_strategy=view_selection_strategy,
                    camera_poses_type=camera_poses_type,lod_level=lod_level
                )
                monitor_gpu_memory(f"LOD{lod_level} train_downsampled_data_with_virtual_views done")
                
                # 保存优化后的数据
                save_lod1_ply(downsampled_data, f"optimized_lod{lod_level}", output_dir)
                lod_system.point_data = downsampled_data
        else:
            print(f"找到 optimized_lod{lod_level}.ply，直接加载...")
            lod_system.load_ply(optimized_ply_path, max_sh_degree=3)
            downsampled_data = lod_system.point_data

        # with torch.no_grad():            
        #     # 设置降采样后的数据
        #     lod_system.setup_spatial_partition()
        #     lod_system.setup_render_manager()

        #     save_lod1_cache(ply_path, new_cell_size, bucket_stride, downsampled_data, lod_system, lod_level=lod_level)

    return lod_system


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
    
    # 检查缓存是否存在
    if os.path.exists(cache_filepath):
        print("发现空间分区缓存，正在加载...")
        partition_data = load_partition_cache(cache_filepath)
        
        if partition_data is not None:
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
            print("point num ",bloom_system.get_cpu_tensors_point_count())
            # bloom_system.save_cpu_tensors_to_ply(os.path.join(os.path.dirname(ply_path),f"cached_partition_LOD{LOD_level}.ply"))
            return True

    # 缓存不存在或加载失败，重新计算分区
    # 注意：PLY数据应该在调用此函数前已经加载
    if bloom_system.point_data is None:
        print(f"PLY数据未加载，正在从文件加载: {ply_path}")
        bloom_system.load_ply(ply_path, max_sh_degree=3)
    print(f"can't load cache_filepath from {cache_filepath}, performing normal spatial partition...")
    bloom_system.setup_spatial_partition()
    
    any_chunk_id = next(iter(bloom_system.chunks_meta.keys()))
    world_origin = bloom_system.chunks_meta[any_chunk_id]["world_origin"]
    cell_size_from_meta = bloom_system.chunks_meta[any_chunk_id]["cell_size"]
    
    # 保存新计算的分区结果到缓存（不保存函数对象
    partition_data = {
        'chunks_meta': bloom_system.chunks_meta,
        'cpu_tensors': bloom_system.cpu_tensors,
        'bucket_members': bloom_system.bucket_members,
        'id_mappings': bloom_system.id_mappings,
        'world_origin': world_origin,  # 保存参数而不是函数
        'cell_size': cell_size_from_meta,         # 保存参数而不是函数
        'cache_version': '1.0',  # 添加版本信息
        'created_time': os.path.getmtime(ply_path) if os.path.exists(ply_path) else 0
    }
    
    save_partition_cache(cache_filepath, partition_data)
    return True

def create_lod(cfg, render_sh_degree=None, cell_size=(0.5, 0.5, 4), camera_poses_type="bfs",
               pruning_ratio=None, scale_dilation_factor=None, experiment_tag=None):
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
        cell_size: 基础cell尺寸 (x, y, z)
        camera_poses_type: 相机位姿类型 ("bfs", "uniform", "random")
    
    Returns:
        Dict: 渲染统计信息
    """
    print("=== Using Multi-LOD InfoLoD Rendering System (Both LOD0 & LOD1 per view) ===")
    print(f"Cell size: ({cell_size[0]}, {cell_size[1]}, {cell_size[2]})")
    
    bucket_stride = 8
    
    # 确定球谐系数阶数
    if render_sh_degree is None:
        render_sh_degree = getattr(cfg, 'render_sh_degree', 3)
    
    print(f"Rendering SH degree: {render_sh_degree}")
    
    # 创建多级LOD系统
    lod_systems = create_lod_system(
        cell_size, bucket_stride, render_sh_degree, cfg=cfg,
        camera_poses_type=camera_poses_type,
        pruning_ratio=pruning_ratio,
        scale_dilation_factor=scale_dilation_factor,
        experiment_tag=experiment_tag
    )

    monitor_gpu_memory("Multi-LOD systems created")
    return lod_systems

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="InfoLoD渲染脚本")
    parser.add_argument("--optimized_path", "-o", type=str, default="./output/scene", help="优化场景目录路径")
    parser.add_argument("--train_eval_split", action="store_true", help="训练和评估数据分开存储")
    parser.add_argument("--eval_only", action="store_true", help="只计算评估视角的指标")
    parser.add_argument("--cache_dir", type=str, default=None, help="缓存目录路径")
    parser.add_argument("--render_sh_degree", type=int, default=0, help="渲染球谐系数阶数 (0: 仅DC分量, 1-3: 包含高阶系数)")
    parser.add_argument("--cell_size_x", type=float, default=0.5, help="Cell尺寸X分量 (默认: 0.5)")
    parser.add_argument("--cell_size_y", type=float, default=0.5, help="Cell尺寸Y分量 (默认: 0.5)")
    parser.add_argument("--cell_size_z", type=float, default=4.0, help="Cell尺寸Z分量 (默认: 4.0)")
    parser.add_argument("--camera_poses_type", type=str, default="bfs", 
                        choices=["bfs", "uniform", "random","colmap"],
                        help="相机位姿文件类型 (bfs: BFS自适应采样, uniform: 均匀网格采样, random: 随机采样)")
    args = parser.parse_args()
    
    config_filepath = os.path.join(args.optimized_path, "config.yaml")
    with open(config_filepath, "rb") as f:
        cfg = yaml.load(f, Loader=yaml.FullLoader)
    cfg = easydict.EasyDict(cfg)
    cfg.output_dirpath = args.optimized_path
    
    # 设置渲染球谐阶数
    cfg.render_sh_degree = args.render_sh_degree
    
    # 构建cell_size元组
    cell_size = (args.cell_size_x, args.cell_size_y, args.cell_size_z)

    print("=== 使用InfoLoD系统进行渲染 ===")
    print(f"球谐渲染阶数: {args.render_sh_degree} ({'仅DC分量' if args.render_sh_degree == 0 else f'包含{args.render_sh_degree}阶系数'})")
    print(f"Cell尺寸: ({cell_size[0]}, {cell_size[1]}, {cell_size[2]})")
    print(f"相机位姿类型: {args.camera_poses_type}")

    # with torch.no_grad():
        # 加载场景高斯模型
    # postfix_pcd_dirpath = os.path.join(cfg.output_dirpath, "point_cloud_postfix")
    # pcd_plypath = os.path.join(cfg.output_dirpath, "point_cloud.ply")
    
    # # 确定PLY路径
    # ply_path = None
    # if os.path.exists(pcd_plypath):
    #     ply_path = pcd_plypath
    #     print(f"加载合并的PLY文件: {pcd_plypath}")
    # else:
    #     raise ValueError("Both postfix_pcd_dirpath and merged_pcd_plypath do not exist.")
    
    train_stats = create_lod(
        cfg, render_sh_degree=args.render_sh_degree, cell_size=cell_size, 
        camera_poses_type=args.camera_poses_type
    )




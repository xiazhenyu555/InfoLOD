"""
InfoLoD 渲染相关工具函数
包含GT渲染、临时高斯模型创建等
"""

import torch
import numpy as np
from scene.gaussian_model import GaussianModel
from gaussian_renderer import render



def _create_temp_gaussian_model(rendering_data, reference_gaussian, render_sh_degree,idx=0):
    """
    从InfoLoD渲染数据创建临时的GaussianModel
    
    Args:
        rendering_data: InfoLoD提供的渲染数据字典，包含拼接好的tensor
        reference_gaussian: 参考的GaussianModel（用于获取默认参数）
        render_sh_degree: 渲染使用的球谐度数
    
    Returns:
        临时的GaussianModel实例
    """
    # monitor_gpu_memory(f"内部 创建temp_gaussian前")   
    from scene.gaussian_model import GaussianModel
    
    # 使用render_sh_degree而不是reference_gaussian.max_sh_degree，减少内存分配
    temp_gaussian = GaussianModel(render_sh_degree)
    # monitor_gpu_memory(f"内部 创建temp_gaussian后")   
    try:
        # rendering_data 本身就是包含拼接好tensor的字典
        # 键名格式: positions, scales, rotations, features_dc, features_rest, opacities
        
        if "positions" in rendering_data:
            # 直接移动到GPU并转换类型，避免额外拷贝
            if not rendering_data["positions"].is_cuda:
                temp_gaussian._xyz = rendering_data["positions"].cuda().float()
            else:
                temp_gaussian._xyz = rendering_data["positions"].float()
        
        if "features_dc" in rendering_data:
            if not rendering_data["features_dc"].is_cuda:
                temp_gaussian._features_dc = rendering_data["features_dc"].cuda().float()
            else:
                temp_gaussian._features_dc = rendering_data["features_dc"].float()
        
        if "features_rest" in rendering_data and rendering_data["features_rest"] is not None:
            # 检查features_rest是否为空或者维度为0
            features_rest = rendering_data["features_rest"]
            if features_rest.numel() > 0 and features_rest.shape[1] > 0:  # 有实际的球谐系数
                if not features_rest.is_cuda:
                    temp_gaussian._features_rest = features_rest.cuda().float()
                else:
                    temp_gaussian._features_rest = features_rest.float()
                print(f"使用球谐系数，features_rest形状: {temp_gaussian._features_rest.shape}")
            else:
                # features_rest为空，直接使用空张量，不创建零填充
                temp_gaussian._features_rest = features_rest  # 直接使用空张量
                print(f"球谐阶数为0，使用空features_rest: {temp_gaussian._features_rest.shape}")
        else:
            # 如果没有features_rest键（render_sh_degree=0），创建与GaussianModel兼容的空张量
            if "features_dc" in rendering_data:
                num_points = temp_gaussian._xyz.shape[0]
                # 创建正确维度的空张量 (N, 0, 3)，与GaussianModel的get_features方法兼容
                temp_gaussian._features_rest = torch.empty(
                    (num_points, 0, 3),
                    dtype=torch.float32,
                    device=temp_gaussian._features_dc.device
                )
                # print(f"render_sh_degree=0，创建兼容的空features_rest: {temp_gaussian._features_rest.shape}")
        
        if "opacities" in rendering_data:
            if not rendering_data["opacities"].is_cuda:
                temp_gaussian._opacity = rendering_data["opacities"].cuda().float()
            else:
                temp_gaussian._opacity = rendering_data["opacities"].float()
        
        if "scales" in rendering_data:
            if not rendering_data["scales"].is_cuda:
                temp_gaussian._scaling = rendering_data["scales"].cuda().float()
            else:
                temp_gaussian._scaling = rendering_data["scales"].float()
        else:
            # 使用默认缩放
            num_points = temp_gaussian._xyz.shape[0]
            temp_gaussian._scaling = torch.ones(
                (num_points, 3), dtype=torch.float32, device=temp_gaussian._xyz.device
            ) * 0.1
        
        if "rotations" in rendering_data:
            if not rendering_data["rotations"].is_cuda:
                temp_gaussian._rotation = rendering_data["rotations"].cuda().float()
            else:
                temp_gaussian._rotation = rendering_data["rotations"].float()
        else:
            # 使用单位四元数
            num_points = temp_gaussian._xyz.shape[0]
            temp_gaussian._rotation = torch.zeros(
                (num_points, 4), dtype=torch.float32, device=temp_gaussian._xyz.device
            )
            temp_gaussian._rotation[:, 0] = 1.0  # w=1, x=y=z=0
        
        # 立即清理rendering_data以释放内存
        if hasattr(rendering_data, 'clear'):
            # 如果是可清理的字典
            for key in list(rendering_data.keys()):
                if torch.is_tensor(rendering_data[key]):
                    del rendering_data[key]
            rendering_data.clear()
        # print("temp_gaussian shape:", temp_gaussian._xyz.shape)
        # temp_gaussian.save_ply(f"./temp_debug/temp_gaussian_{idx}.ply")
        temp_gaussian.active_sh_degree = render_sh_degree
        return temp_gaussian
        
    except Exception as e:
        # 异常处理中也要清理内存
        if 'temp_gaussian' in locals():
            del temp_gaussian
        torch.cuda.empty_cache()
        raise e

def create_gt_gaussian_model(base_system, render_sh_degree):
    """
    预创建Ground Truth高斯模型，避免每次迭代时重复创建
    
    Args:
        base_system: 包含原始点云数据的系统
        render_sh_degree: 渲染球谐阶数
    
    Returns:
        预创建的高斯模型或None（如果创建失败）
    """
    try:
        # 直接从base_system的point_data获取原始数据
        if not hasattr(base_system, 'point_data') or base_system.point_data is None:
            print("警告: base_system没有point_data")
            return None
        
        pos, scale, rot, features_dc, features_rest, opacity = base_system.point_data
        
        # 确保数据在GPU上
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if not pos.is_cuda:
            pos = pos.to(device)
        if not scale.is_cuda:
            scale = scale.to(device)
        if rot is not None and not rot.is_cuda:
            rot = rot.to(device)
        if features_dc is not None and not features_dc.is_cuda:
            features_dc = features_dc.to(device)
        if features_rest is not None and not features_rest.is_cuda:
            features_rest = features_rest.to(device)
        if opacity is not None and not opacity.is_cuda:
            opacity = opacity.to(device)
        
        # 构建渲染数据字典
        rendering_data = {
            'positions': pos,
            'scales': scale,
            'rotations': rot,
            'features_dc': features_dc,
            'features_rest': features_rest,
            'opacities': opacity
        }
        
        # 创建GT高斯模型
        gt_gaussian = _create_temp_gaussian_model(
            rendering_data, None, render_sh_degree
        )
        
        print(f"GT高斯模型创建成功: {pos.shape[0]} 个点，设备: {pos.device}")
        return gt_gaussian
        
    except Exception as e:
        print(f"创建GT高斯模型失败: {e}")
        return None


def render_ground_truth_image_fast(gt_gaussian, camera_render, render_cfg, background):
    """
    使用预创建的GT高斯模型快速渲染ground truth图像
    避免每次都重新创建模型，显著提升性能
    
    Args:
        gt_gaussian: 预创建的GT高斯模型
        camera_render: 相机对象
        render_cfg: 渲染配置
        background: 背景色
    
    Returns:
        渲染的GT图像或None
    """
    try:
        # 直接使用预创建的模型进行渲染
        render_pkg = render(camera_render, gt_gaussian, render_cfg, background)
        gt_image = render_pkg["render"]  # [3, H, W]
        
        # 只需要清理render_pkg，不需要清理gt_gaussian
        del render_pkg
        
        return gt_image
        
    except Exception as e:
        print(f"快速渲染ground truth失败: {e}")
        return None



def create_temp_gaussian_model(rendering_data, reference_gaussian, render_sh_degree, idx=0):
    """
    从InfoLoD渲染数据创建临时的GaussianModel
    
    Args:
        rendering_data: InfoLoD提供的渲染数据字典
        reference_gaussian: 参考的GaussianModel
        render_sh_degree: 渲染使用的球谐度数
        idx: 索引（用于调试）
    
    Returns:
        GaussianModel: 临时的GaussianModel实例
    """
    temp_gaussian = GaussianModel(render_sh_degree)
    
    try:
        # 直接从rendering_data加载数据
        if "positions" in rendering_data:
            if not rendering_data["positions"].is_cuda:
                temp_gaussian._xyz = rendering_data["positions"].cuda().float()
            else:
                temp_gaussian._xyz = rendering_data["positions"].float()
        
        if "features_dc" in rendering_data:
            if not rendering_data["features_dc"].is_cuda:
                temp_gaussian._features_dc = rendering_data["features_dc"].cuda().float()
            else:
                temp_gaussian._features_dc = rendering_data["features_dc"].float()
        
        if "features_rest" in rendering_data and rendering_data["features_rest"] is not None:
            features_rest = rendering_data["features_rest"]
            if features_rest.numel() > 0 and features_rest.shape[1] > 0:
                if not features_rest.is_cuda:
                    temp_gaussian._features_rest = features_rest.cuda().float()
                else:
                    temp_gaussian._features_rest = features_rest.float()
            else:
                temp_gaussian._features_rest = features_rest
        else:
            if "features_dc" in rendering_data:
                num_points = temp_gaussian._xyz.shape[0]
                temp_gaussian._features_rest = torch.empty(
                    (num_points, 0, 3),
                    dtype=torch.float32,
                    device=temp_gaussian._features_dc.device
                )
        
        if "opacities" in rendering_data:
            if not rendering_data["opacities"].is_cuda:
                temp_gaussian._opacity = rendering_data["opacities"].cuda().float()
            else:
                temp_gaussian._opacity = rendering_data["opacities"].float()
        
        if "scales" in rendering_data:
            if not rendering_data["scales"].is_cuda:
                temp_gaussian._scaling = rendering_data["scales"].cuda().float()
            else:
                temp_gaussian._scaling = rendering_data["scales"].float()
        else:
            num_points = temp_gaussian._xyz.shape[0]
            temp_gaussian._scaling = torch.ones(
                (num_points, 3), dtype=torch.float32, device=temp_gaussian._xyz.device
            ) * 0.1
        
        if "rotations" in rendering_data:
            if not rendering_data["rotations"].is_cuda:
                temp_gaussian._rotation = rendering_data["rotations"].cuda().float()
            else:
                temp_gaussian._rotation = rendering_data["rotations"].float()
        else:
            num_points = temp_gaussian._xyz.shape[0]
            temp_gaussian._rotation = torch.zeros(
                (num_points, 4), dtype=torch.float32, device=temp_gaussian._xyz.device
            )
            temp_gaussian._rotation[:, 0] = 1.0
        
        # 清理rendering_data
        if hasattr(rendering_data, 'clear'):
            for key in list(rendering_data.keys()):
                if torch.is_tensor(rendering_data[key]):
                    del rendering_data[key]
            rendering_data.clear()
        
        return temp_gaussian
        
    except Exception as e:
        if 'temp_gaussian' in locals():
            del temp_gaussian
        torch.cuda.empty_cache()
        raise e


def create_render_config_for_training(training_config):
    """
    为训练创建渲染配置
    
    Args:
        training_config: 训练配置对象
    
    Returns:
        配置对象: 用于渲染的配置
    """
    class RenderConfig:
        def __init__(self):
            self.white_background = getattr(training_config, 'white_background', False)
            self.random_background = getattr(training_config, 'random_background', False)
            self.convert_SHs_python = False
            self.compute_cov3D_python = False
            self.debug = False
    
    return RenderConfig()

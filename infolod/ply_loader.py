"""
PLY文件加载模块：负责读取和解析3D高斯点云PLY文件
使用GaussianModel类的方法来保持一致性
"""
import os
import sys
import torch
from typing import Tuple

# 添加scene路径以导入GaussianModel
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
scene_path = os.path.join(parent_dir, 'scene')
if scene_path not in sys.path:
    sys.path.append(scene_path)

try:
    from gaussian_model import GaussianModel
except ImportError:
    # 备用导入路径
    sys.path.append(parent_dir)
    from scene.gaussian_model import GaussianModel


def load_3dgs_ply(
    ply_path: str,
    max_sh_degree: int = 3,
    *,
    exp_scale: bool = True,
    z_up: bool = True
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    使用GaussianModel加载3D高斯点云PLY文件
    
    Args:
        ply_path: PLY文件路径
        max_sh_degree: 最大球面谐波阶数
        exp_scale: 是否对scale参数执行exp操作（兼容性参数，GaussianModel内部处理）
        z_up: 是否使用Z轴向上的坐标系统（兼容性参数）
    
    Returns:
        pos: [N,3] 世界坐标 (float32)
        scale: [N,3] 高斯各向异性半径 (float32)
        rot: [N,4] 四元数 (x,y,z,w) (float32)
        features_dc: [N,1,3] 球面谐波DC分量 (float32)
        features_rest: [N,K,3] 球面谐波其他分量 (float32)，K=(max_sh_degree+1)^2-1
        opacity: [N,1] 不透明度 0~1 (float32)
    """
    # 创建临时的GaussianModel实例
    gaussian_model = GaussianModel(sh_degree=max_sh_degree)
    
    # 使用GaussianModel的load_ply方法
    gaussian_model.load_ply(ply_path, device="cuda")
    # print("features_rest 11111",gaussian_model._features_rest)
    # print("1、get_scaling", gaussian_model.get_scaling)
    # 提取数据并转换到CPU
    # 使用内部数据（未经激活函数处理的原始参数）
    pos = gaussian_model._xyz.detach().cpu()
    scale = gaussian_model._scaling.detach().cpu()  
    rot = gaussian_model._rotation.detach().cpu()  
    features_dc = gaussian_model._features_dc.detach().cpu()
    features_rest = gaussian_model._features_rest.detach().cpu()
    opacity = gaussian_model._opacity.detach().cpu()  
    # print("features_rest 2222",features_rest)
    # print("2、scale", scale)
    
    return pos, scale, rot, features_dc, features_rest, opacity


def save_3dgs_ply(
    ply_path: str,
    pos: torch.Tensor,
    scale: torch.Tensor,
    rot: torch.Tensor,
    features_dc: torch.Tensor,
    features_rest: torch.Tensor,
    opacity: torch.Tensor,
    max_sh_degree: int = 3
):
    """
    使用GaussianModel保存3D高斯点云PLY文件
    
    Args:
        ply_path: 保存路径
        pos: [N,3] 世界坐标
        scale: [N,3] 高斯各向异性半径
        rot: [N,4] 四元数 (x,y,z,w)
        features_dc: [N,1,3] 球面谐波DC分量
        features_rest: [N,K,3] 球面谐波其他分量
        opacity: [N,1] 不透明度 0~1
        max_sh_degree: 最大球面谐波阶数
    """
    # 创建临时的GaussianModel实例
    gaussian_model = GaussianModel(sh_degree=max_sh_degree)
    
    # 确保数据在CUDA设备上（GaussianModel要求）
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # 直接使用原始数据，不进行反向变换
    gaussian_model._xyz = torch.nn.Parameter(pos.to(device).requires_grad_(False))
    gaussian_model._scaling = torch.nn.Parameter(scale.to(device).requires_grad_(False))
    gaussian_model._rotation = torch.nn.Parameter(rot.to(device).requires_grad_(False))
    gaussian_model._features_dc = torch.nn.Parameter(features_dc.to(device).requires_grad_(False))
    gaussian_model._features_rest = torch.nn.Parameter(features_rest.to(device).requires_grad_(False))
    gaussian_model._opacity = torch.nn.Parameter(opacity.to(device).requires_grad_(False))
    
    # 使用GaussianModel的save_ply方法
    gaussian_model.save_ply(ply_path)


def create_gaussian_model_from_tensors(
    pos: torch.Tensor,
    scale: torch.Tensor,
    rot: torch.Tensor,
    features_dc: torch.Tensor,
    features_rest: torch.Tensor,
    opacity: torch.Tensor,
    max_sh_degree: int = 3
) -> GaussianModel:
    """
    从张量数据创建GaussianModel实例
    
    Args:
        pos: [N,3] 世界坐标
        scale: [N,3] 高斯各向异性半径
        rot: [N,4] 四元数
        features_dc: [N,1,3] 球面谐波DC分量
        features_rest: [N,K,3] 球面谐波其他分量
        opacity: [N,1] 不透明度
        max_sh_degree: 最大球面谐波阶数
    
    Returns:
        GaussianModel实例
    """
    gaussian_model = GaussianModel(sh_degree=max_sh_degree)
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # 直接设置模型参数，不进行反向变换
    gaussian_model._xyz = torch.nn.Parameter(pos.to(device).requires_grad_(True))
    gaussian_model._scaling = torch.nn.Parameter(scale.to(device).requires_grad_(True))
    gaussian_model._rotation = torch.nn.Parameter(rot.to(device).requires_grad_(True))
    gaussian_model._features_dc = torch.nn.Parameter(features_dc.to(device).requires_grad_(True))
    gaussian_model._features_rest = torch.nn.Parameter(features_rest.to(device).requires_grad_(True))
    gaussian_model._opacity = torch.nn.Parameter(opacity.to(device).requires_grad_(True))
    
    gaussian_model.active_sh_degree = max_sh_degree
    
    return gaussian_model

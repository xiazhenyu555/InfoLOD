import torch
import math
from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer
from scene.gaussian_model import GaussianModel
from utils.sh_utils import eval_sh
import numpy as np


INVDEPTH_VALID_THRESHOLD = 1e-6
MAX_HOLE_RATIO = 0.50  # 如果视角的无效区域超过50%，则认为该视角不可用


def _compute_inverse_depth_coverage(depth_image, valid_threshold=INVDEPTH_VALID_THRESHOLD):
    """
    基于逆深度图估计有效覆盖率。

    约定：逆深度接近 0 的像素视为空洞或无有效几何支撑区域。
    """
    if depth_image.numel() == 0:
        return 0.0, 1.0

    valid_mask = torch.isfinite(depth_image) & (depth_image > valid_threshold)
    coverage_ratio = valid_mask.float().mean().item()
    hole_ratio = 1.0 - coverage_ratio
    return coverage_ratio, hole_ratio

def compute_fisher_information_matrix(
    viewpoint_camera, 
    pc: GaussianModel, 
    pipe, 
    bg_color: torch.Tensor, 
    scaling_modifier=1.0, 
    p_optimality='d',
    block_diagonal=False
):
    """
    计算给定视角的Fisher信息矩阵
    
    Args:
        viewpoint_camera: 相机视角对象
        pc: GaussianModel实例
        pipe: 渲染管道参数
        bg_color: 背景颜色张量
        scaling_modifier: 缩放修饰符
        p_optimality: 优化准则 ('d', 't', 'a')
        block_diagonal: 是否使用块对角近似
        
    Returns:
        dict: 包含信息矩阵和分数的字典
    """
    
    # 创建零张量用于屏幕空间梯度
    screenspace_points = torch.zeros_like(pc.get_xyz, dtype=pc.get_xyz.dtype, requires_grad=True, device="cuda") + 0
    try:
        screenspace_points.retain_grad()
    except:
        pass

    # 设置光栅化配置
    tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
    tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)
    
    raster_settings = GaussianRasterizationSettings(
        image_height=int(viewpoint_camera.image_height),
        image_width=int(viewpoint_camera.image_width),
        tanfovx=tanfovx,
        tanfovy=tanfovy,
        bg=bg_color,
        scale_modifier=scaling_modifier,
        viewmatrix=viewpoint_camera.world_view_transform,
        projmatrix=viewpoint_camera.full_proj_transform,
        sh_degree=pc.active_sh_degree,
        campos=viewpoint_camera.camera_center,
        prefiltered=False,
        debug=pipe.debug,
        antialiasing=pipe.antialiasing
    )

    rasterizer = GaussianRasterizer(raster_settings=raster_settings)
    means3D = pc.get_xyz
    means2D = screenspace_points
    opacity = pc.get_opacity
    
    # 处理缩放和旋转
    scales = None
    rotations = None
    cov3D_precomp = None
    if pipe.compute_cov3D_python:
        cov3D_precomp = pc.get_covariance(scaling_modifier)
    else:
        scales = pc.get_scaling
        rotations = pc.get_rotation
    
    # 处理球谐系数
    shs = None
    colors_precomp = None
    if pipe.convert_SHs_python:
        shs_view = pc.get_features.transpose(1, 2).view(-1, 3, (pc.max_sh_degree+1)**2)
        dir_pp = (pc.get_xyz - viewpoint_camera.camera_center.repeat(pc.get_features.shape[0], 1))
        dir_pp_normalized = dir_pp/dir_pp.norm(dim=1, keepdim=True)
        sh2rgb = eval_sh(pc.active_sh_degree, shs_view, dir_pp_normalized)
        colors_precomp = torch.clamp_min(sh2rgb + 0.5, 0.0)
    else:
        shs = pc.get_features

    # 收集需要梯度的参数
    params_to_track = []
    param_names = []
    
    # 添加需要梯度的参数（不修改requires_grad标志）
    params_to_track.append(means3D)
    param_names.append('means3D')
    
    params_to_track.append(opacity)
    param_names.append('opacity')
    
    if shs is not None:
        params_to_track.append(shs)
        param_names.append('shs')
    
    if scales is not None:
        params_to_track.append(scales)
        param_names.append('scales')
    
    if rotations is not None:
        params_to_track.append(rotations)
        param_names.append('rotations')
    
    if colors_precomp is not None:
        params_to_track.append(colors_precomp)
        param_names.append('colors_precomp')
    
    # 执行光栅化
    rendered_image, radii, depth_image = rasterizer(
        means3D=means3D,
        means2D=means2D,
        shs=shs,
        colors_precomp=colors_precomp,
        opacities=opacity,
        scales=scales,
        rotations=rotations,
        cov3D_precomp=cov3D_precomp
    )

    coverage_ratio, hole_ratio = _compute_inverse_depth_coverage(depth_image)
    if hole_ratio > MAX_HOLE_RATIO:
        return {
            'fisher_info': {},
            'p_opt_score': torch.tensor(float('-inf'), device=rendered_image.device),
            'param_names': param_names,
            'rendered_image': rendered_image,
            'radii': radii,
            'depth': depth_image,
            'coverage_ratio': coverage_ratio,
            'hole_ratio': hole_ratio,
            'is_valid_view': False,
        }
    
    # 计算Fisher信息矩阵
    if block_diagonal:
        fisher_info = _compute_block_diagonal_fisher(
            rendered_image, params_to_track, param_names
        )
    else:
        fisher_info = _compute_diagonal_fisher(
            rendered_image, params_to_track, param_names
        )
    
    # 计算P-Optimality分数
    p_opt_score = _compute_p_optimality_score(fisher_info, p_optimality)
    
    return {
        'fisher_info': fisher_info,
        'p_opt_score': p_opt_score,
        'param_names': param_names,
        'rendered_image': rendered_image,
        'radii': radii,
        'depth': depth_image,
        'coverage_ratio': coverage_ratio,
        'hole_ratio': hole_ratio,
        'is_valid_view': True,
    }
#如果某个参数稍微改变一点，渲染出的图像就发生剧烈变化（梯度大），说明这个视角包含该参数的大量信息（Fisher 信息值大）。
def _compute_diagonal_fisher(rendered_image, params, param_names):
    """
    计算对角Fisher信息矩阵
    """
    fisher_diag = {}
    
    # 计算相对于渲染图像的梯度
    grad_outputs = torch.ones_like(rendered_image)
    
    gradients = torch.autograd.grad(
        outputs=rendered_image,
        inputs=params,
        grad_outputs=grad_outputs,
        retain_graph=False,
        create_graph=False,
        allow_unused=True
    )
    
    # 计算每个参数的Fisher信息（梯度平方）
    for i, (param, name) in enumerate(zip(params, param_names)):
        if gradients[i] is not None:
            # 计算梯度的平方和，对所有维度求和得到标量
            grad_squared = gradients[i] ** 2
            # 根据梯度的实际维度进行求和
            if grad_squared.dim() > 0:
                fisher_diag[name] = grad_squared.sum()  # 对所有维度求和得到标量
            else:
                fisher_diag[name] = grad_squared
        else:
            fisher_diag[name] = torch.tensor(0.0, device=param.device)
    
    return fisher_diag

def _compute_block_diagonal_fisher(rendered_image, params, param_names):
    """
    计算块对角Fisher信息矩阵
    """
    fisher_blocks = {}
    
    # 计算相对于渲染图像的梯度
    grad_outputs = torch.ones_like(rendered_image)
    
    gradients = torch.autograd.grad(
        outputs=rendered_image,
        inputs=params,
        grad_outputs=grad_outputs,
        retain_graph=False,
        create_graph=False,
        allow_unused=True
    )
    
    # 对每个参数张量构建Fisher信息块
    for i, (param, name) in enumerate(zip(params, param_names)):
        if gradients[i] is not None:
            # 将参数展平为一维，然后计算外积
            grad_flat = gradients[i].view(-1)
            fisher_block = torch.outer(grad_flat, grad_flat)
            fisher_blocks[name] = fisher_block
        else:
            param_size = param.numel()
            fisher_blocks[name] = torch.zeros(param_size, param_size, device=param.device)
    
    return fisher_blocks

def _compute_p_optimality_score(fisher_info, p_optimality):
    """
    计算P-Optimality分数
    """
    if p_optimality == 'd':  # D-Optimality (行列式)
        total_score = torch.tensor(0.0, device=list(fisher_info.values())[0].device)
        for name, info in fisher_info.items():
            if len(info.shape) == 0:  # 标量
                total_score += torch.log(info + 1e-8)
            elif len(info.shape) == 1:  # 对角近似
                total_score += torch.sum(torch.log(info + 1e-8))
            else:  # 块矩阵
                try:
                    eigenvals = torch.linalg.eigvals(info)
                    total_score += torch.sum(torch.log(torch.abs(eigenvals) + 1e-8))
                except:
                    total_score += 0.0
        return total_score
        
    elif p_optimality == 't':  # T-Optimality (迹)
        total_score = torch.tensor(0.0, device=list(fisher_info.values())[0].device)
        for name, info in fisher_info.items():
            if len(info.shape) == 0:  # 标量
                total_score += info
            elif len(info.shape) == 1:  # 对角近似
                total_score += torch.sum(info)
            else:  # 块矩阵
                total_score += torch.trace(info)
        return total_score
        
    elif p_optimality == 'a':  # A-Optimality (迹的倒数)
        total_score = torch.tensor(0.0, device=list(fisher_info.values())[0].device)
        for name, info in fisher_info.items():
            if len(info.shape) == 0:  # 标量
                total_score -= 1.0 / (info + 1e-8)
            elif len(info.shape) == 1:  # 对角近似
                total_score -= torch.sum(1.0 / (info + 1e-8))
            else:  # 块矩阵
                try:
                    info_inv = torch.inverse(info + 1e-8 * torch.eye(info.shape[0], device=info.device))
                    total_score += torch.trace(info_inv)
                except:
                    total_score += 0.0
        return total_score
        
    else:
        raise ValueError(f"Unknown p-optimality: {p_optimality}")

def find_next_best_view(
    candidate_cameras,
    pc: GaussianModel,
    pipe,
    bg_color: torch.Tensor,
    current_info_matrices=None,
    p_optimality='d',
    scaling_modifier=1.0,
    top_k=1
):
    """
    从候选视角中找到下一个最佳视角
    
    Args:
        candidate_cameras: 候选相机列表
        pc: GaussianModel实例
        pipe: 渲染管道参数
        bg_color: 背景颜色张量
        current_info_matrices: 当前累积的信息矩阵
        p_optimality: 优化准则
        scaling_modifier: 缩放修饰符
        top_k: 返回前几个高分视角，超过有效候选数量时自动截断
        
    Returns:
        tuple: 当 top_k <= 1 时返回 (最佳视角索引, 最佳分数, 最佳信息增益)
        list: 当 top_k > 1 时返回按分数降序排列的结果列表
    """
    if top_k is None:
        top_k = 1
    top_k = max(int(top_k), 1)

    best_score = float('-inf')
    best_idx = -1
    best_info_gain = None
    ranked_views = []
    
    for i, camera in enumerate(candidate_cameras):
        try:
            # 计算当前视角的信息增益
            result = compute_fisher_information_matrix(
                camera, pc, pipe, bg_color, scaling_modifier, p_optimality
            )

            if not result.get('is_valid_view', True):
                print(
                    f"Skip camera {i}: hole_ratio={result['hole_ratio']:.3f} exceeds {MAX_HOLE_RATIO:.2f}"
                )
                continue
            
            # 如果有当前信息矩阵，计算总信息
            if current_info_matrices is not None:
                total_score = _compute_total_info_score(
                    current_info_matrices, result['fisher_info'], p_optimality
                )
            else:
                total_score = result['p_opt_score']
            
            # print(f"Camera {i}: Score = {total_score.item():.4f}")
            
            if total_score > best_score:
                best_score = total_score
                best_idx = i
                best_info_gain = result['fisher_info']

            ranked_views.append((i, total_score, result['fisher_info']))
                
        except Exception as e:
            print(f"Error processing camera {i}: {str(e)}")
            continue

    if top_k > 1:
        ranked_views.sort(
            key=lambda item: item[1].item() if isinstance(item[1], torch.Tensor) else item[1],
            reverse=True
        )
        return ranked_views[:min(top_k, len(ranked_views))]
    
    return best_idx, best_score, best_info_gain

def _compute_total_info_score(current_info, new_info, p_optimality):
    """
    计算总信息矩阵的P-Optimality分数
    """
    total_score = torch.tensor(0.0, device=list(current_info.values())[0].device)
    
    for name in current_info.keys():
        if name in new_info:
            current_val = current_info[name]
            new_val = new_info[name]
            
            if len(current_val.shape) == 0:  # 标量
                combined_info = current_val + new_val
                if p_optimality == 'd':
                    total_score += torch.log(combined_info + 1e-8)
                elif p_optimality == 't':
                    total_score += combined_info
                elif p_optimality == 'a':
                    total_score -= 1.0 / (combined_info + 1e-8)
            elif len(current_val.shape) == 1:  # 对角近似
                combined_info = current_val + new_val
                if p_optimality == 'd':
                    total_score += torch.sum(torch.log(combined_info + 1e-8))
                elif p_optimality == 't':
                    total_score += torch.sum(combined_info)
                elif p_optimality == 'a':
                    total_score -= torch.sum(1.0 / (combined_info + 1e-8))
            else:  # 块矩阵
                combined_info = current_val + new_val
                if p_optimality == 'd':
                    try:
                        eigenvals = torch.linalg.eigvals(combined_info)
                        total_score += torch.sum(torch.log(torch.abs(eigenvals) + 1e-8))
                    except:
                        total_score += 0.0
                elif p_optimality == 't':
                    total_score += torch.trace(combined_info)
                elif p_optimality == 'a':
                    try:
                        info_inv = torch.inverse(combined_info + 1e-8 * torch.eye(combined_info.shape[0], device=combined_info.device))
                        total_score += torch.trace(info_inv)
                    except:
                        total_score += 0.0
    
    return total_score

# 使用示例函数
def example_usage():
    """
    使用示例
    """
    # 假设你已经有了一个训练好的GaussianModel (pc)
    # 和渲染管道参数 (pipe)
    # 以及背景颜色 (bg_color)
    
    # 创建候选相机视角
    candidate_cameras = []
    # 这里需要根据你的具体场景创建相机视角对象
    # 每个相机对象应该有 world_view_transform, full_proj_transform, 
    # camera_center, FoVx, FoVy, image_height, image_width 等属性
    
    # 示例：创建几个环绕场景的相机
    for i in range(8):
        # 创建相机对象（需要根据你的具体实现调整）
        # 这里只是示例，实际需要创建完整的相机对象
        camera_center = torch.tensor([
            5 * np.cos(i * 2 * np.pi / 8),
            5 * np.sin(i * 2 * np.pi / 8), 
            2.0
        ], dtype=torch.float32, device="cuda")
        
        # 这里需要创建完整的相机对象
        # camera = create_camera_object(camera_center, ...) 
        # candidate_cameras.append(camera)
        
        pass  # 占位符，实际使用时需要创建完整的相机对象
    
    # 计算信息增益
    # best_idx, best_score, best_gain = find_next_best_view(
    #     candidate_cameras, pc, pipe, bg_color, p_optimality='d'
    # )
    
    print("POp-GS信息增益计算模块已准备就绪")
    print("使用方法：")
    print("1. 准备候选相机列表")
    print("2. 调用 find_next_best_view 函数")
    print("3. 选择得分最高的视角进行渲染")

if __name__ == "__main__":
    example_usage()




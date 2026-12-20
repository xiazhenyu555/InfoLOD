#!/usr/bin/env python3
"""
地形跟随式分层虚拟相机生成脚本 (五方向 + 边缘视线剔除版)
特性：
1. 包含 Z-Up/Z-Down 自动适配
2. 包含平均深度保底
3. [新] 视线边界过滤：如果相机看向场景范围外，则剔除该视角
"""

import os
import sys
import torch
import numpy as np
import argparse
import trimesh
from collections import deque
from scipy.spatial import KDTree
from scipy.spatial.transform import Rotation
from tqdm import tqdm

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
try:
    from scene.gaussian_model import GaussianModel
    from infolod.fisher import find_next_best_view
    from scene.cameras import get_render_camera
except ImportError as e:
    print(f"模块导入错误: {e}")
    sys.exit(1)

# ... [HeightScanner 类保持不变] ...
class HeightScanner:
    def __init__(self, mesh_path, up_axis="-z", fit_ground_plane=True):
        print(f"正在加载碰撞网格: {mesh_path} ...")
        self.mesh = trimesh.load(mesh_path, force='mesh')
        self.intersector = trimesh.ray.ray_pyembree.RayMeshIntersector(self.mesh)
        self.bounds = self.mesh.bounds
        self.avg_z = np.mean(self.mesh.vertices[:, 2])

        coarse_up = self._coarse_up(up_axis)
        self.up_vec, fit_info = self._resolve_orientation(up_axis, coarse_up, fit_ground_plane)
        self.gravity_vec = -self.up_vec
        self.plane_u, self.plane_v = self._make_plane_basis(self.up_vec)
        self.avg_height = float(np.mean(self.mesh.vertices @ self.up_vec))
        ray_span = np.linalg.norm(self.bounds[1] - self.bounds[0]) * 10.0 + 100.0
        self.ray_span = ray_span
        print(
            f"场景平均高度 (Avg Z) = {self.avg_z:.2f}",
            "up_vec =", np.round(self.up_vec, 5),
            f"({fit_info})",
        )

    def _coarse_up(self, up_axis):
        if up_axis == "+z":
            return np.array([0.0, 0.0, 1.0])
        if up_axis == "-z":
            return np.array([0.0, 0.0, -1.0])
        raise ValueError(f"Unsupported up_axis: {up_axis}. Use '+z' (Z-up) or '-z' (Z-down).")

    def _fit_ground_plane_normal(self, coarse_up, tol_ratio=0.01, iters=300, max_samples=30000, seed=0):
        """用 RANSAC 在碰撞网格上拟合地面主平面，返回与 coarse_up 同向的单位法线。"""
        rng = np.random.default_rng(seed)
        vertices = np.asarray(self.mesh.vertices, dtype=np.float64)
        if len(vertices) < 3:
            return coarse_up.copy(), False

        centers = np.asarray(self.mesh.triangles_center, dtype=np.float64)
        areas = np.asarray(self.mesh.area_faces, dtype=np.float64)
        if len(centers) >= 3 and areas.sum() > 0:
            weights = areas / areas.sum()
            n_sample = min(len(centers), max_samples)
            # 无放回按面积加权采样，避免大面片重复导致过拟合
            sample_idx = rng.choice(len(centers), size=n_sample, replace=False, p=weights)
            points = centers[sample_idx]
        else:
            n_sample = min(len(vertices), max_samples)
            points = vertices[rng.choice(len(vertices), size=n_sample, replace=False)]

        diag = np.linalg.norm(self.bounds[1] - self.bounds[0])
        tol = max(diag * tol_ratio, 1e-6)
        best = None
        for _ in range(iters):
            tri = points[rng.choice(len(points), 3, replace=False)]
            normal = np.cross(tri[1] - tri[0], tri[2] - tri[0])
            norm = np.linalg.norm(normal)
            if norm < 1e-12:
                continue
            normal = normal / norm
            offset = -normal @ tri[0]
            inliers = np.abs(points @ normal + offset) < tol
            count = int(inliers.sum())
            if best is None or count > best[0]:
                best = (count, normal, inliers)

        if best is None or best[0] < max(3, int(0.05 * len(points))):
            return coarse_up.copy(), False

        inlier_points = points[best[2]]
        centroid = inlier_points.mean(axis=0)
        _, _, vt = np.linalg.svd(inlier_points - centroid, full_matrices=False)
        normal = vt[-1]
        normal = normal / (np.linalg.norm(normal) + 1e-12)
        if np.dot(normal, coarse_up) < 0:
            normal = -normal
        # 如果拟合出来的平面几乎是竖直面，说明没有拟合到地面，安全回退
        if abs(np.dot(normal, coarse_up)) < 0.5:
            print("警告: 拟合平面与竖直轴夹角过大，回退到 --up_axis 指定的坐标轴方向")
            return coarse_up.copy(), False
        return normal, True

    def _resolve_orientation(self, up_axis, coarse_up, fit_ground_plane):
        if fit_ground_plane:
            normal, ok = self._fit_ground_plane_normal(coarse_up)
            if ok:
                angle = np.degrees(np.arccos(np.clip(abs(np.dot(normal, coarse_up)), 0.0, 1.0)))
                return normal, f"ground-plane fit, {angle:.2f} deg from {up_axis} axis"
            print("警告: 地面平面拟合失败，回退到 --up_axis 指定的坐标轴方向")
        return coarse_up.copy(), f"axis-only ({up_axis})"

    @staticmethod
    def _make_plane_basis(up_vec):
        up_vec = up_vec / (np.linalg.norm(up_vec) + 1e-12)
        ref = np.array([1.0, 0.0, 0.0])
        if abs(np.dot(up_vec, ref)) > 0.9:
            ref = np.array([0.0, 1.0, 0.0])
        u = ref - np.dot(ref, up_vec) * up_vec
        u = u / (np.linalg.norm(u) + 1e-12)
        v = np.cross(up_vec, u)
        v = v / (np.linalg.norm(v) + 1e-12)
        return u, v

    def get_safe_surface_point(self, x, y):
        base = np.array([x, y, self.avg_z], dtype=np.float64)
        ray_origin = base + self.up_vec * self.ray_span
        ray_origins = ray_origin.reshape(1, 3)
        ray_directions = self.gravity_vec.reshape(1, 3)
        locations, _, _ = self.intersector.intersects_location(
            ray_origins=ray_origins, ray_directions=ray_directions, multiple_hits=True)
        if len(locations) == 0:
            return False, base

        hit_heights = locations @ self.up_vec
        top_idx = int(np.argmax(hit_heights))
        top_point = np.asarray(locations[top_idx], dtype=np.float64)
        top_height = float(hit_heights[top_idx])
        # 保底：低于平均高度太多（低洼/空洞）时，拉回到平均高度平面
        if top_height < self.avg_height:
            top_point = top_point + self.up_vec * (self.avg_height - top_height)
        return True, top_point

    def get_safe_surface_height(self, x, y):
        ok, point = self.get_safe_surface_point(x, y)
        return ok, float(point[2])

# ... [辅助函数保持不变] ...
def extract_camera_position(camera):
    W2C = camera.world_view_transform.T
    R = W2C[:3, :3]; t = W2C[:3, 3]
    return (-R.T @ t).cpu()

def create_lookat_camera(camera_pos, look_at, up_vec, image_size, device):
    from scene.cameras import get_render_camera
    forward = (look_at - camera_pos); forward = forward / torch.norm(forward)
    world_up = torch.tensor(up_vec, dtype=torch.float32, device=device)
    if torch.abs(torch.dot(forward, world_up)) > 0.99: right = torch.tensor([1.0, 0.0, 0.0], device=device)
    else: right = torch.linalg.cross(forward, world_up); right = right / torch.norm(right)
    cam_up = torch.linalg.cross(forward, right); cam_up = cam_up / torch.norm(cam_up)
    R = torch.stack([right, cam_up, forward], dim=0)
    extrinsic = torch.eye(4, device=device)
    extrinsic[:3, :3] = R; extrinsic[:3, 3] = camera_pos
    W2C = torch.linalg.inv(extrinsic)
    focal_length = image_size[0] * 0.8
    intrinsic = torch.tensor([[focal_length, 0, image_size[1]/2], [0, focal_length, image_size[0]/2], [0, 0, 1]], device=device, dtype=torch.float32)
    return get_render_camera(image_size[0], image_size[1], W2C, intrinsic)

def load_gaussian_ply(ply_path):
    gaussians = GaussianModel(sh_degree=3); gaussians.load_ply(ply_path)
    xyz = gaussians.get_xyz.detach().cpu()
    return xyz.min(dim=0)[0], xyz.max(dim=0)[0], gaussians


def resolve_seed_position(height_scanner, x, y, scene_size):
    is_hit, surf_point = height_scanner.get_safe_surface_point(x, y)
    if is_hit:
        return surf_point[0], surf_point[1], surf_point[2], 'direct'

    search_radius = max(scene_size[0].item(), scene_size[1].item()) * 0.05
    ring_count = 3
    angle_count = 8
    best_candidate = None

    for ring_idx in range(1, ring_count + 1):
        radius = search_radius * ring_idx / ring_count
        for angle in np.linspace(0.0, 2.0 * np.pi, angle_count, endpoint=False):
            cand_x = x + radius * np.cos(angle)
            cand_y = y + radius * np.sin(angle)
            is_hit, cand_point = height_scanner.get_safe_surface_point(cand_x, cand_y)
            if not is_hit:
                continue

            distance_sq = (cand_point[0] - x) ** 2 + (cand_point[1] - y) ** 2
            if best_candidate is None or distance_sq < best_candidate[0]:
                best_candidate = (distance_sq, cand_point)

    if best_candidate is not None:
        _, cand_point = best_candidate
        return cand_point[0], cand_point[1], cand_point[2], 'nearby'

    fallback_point = np.array([x, y, height_scanner.avg_z], dtype=np.float64)
    fallback_point = fallback_point + height_scanner.up_vec * (
        height_scanner.avg_height - float(fallback_point @ height_scanner.up_vec)
    )
    return fallback_point[0], fallback_point[1], fallback_point[2], 'avg_z'

# ==========================================
# 3. 核心修改：带视线边界过滤的生成逻辑
# ==========================================
def generate_adaptive_layer(min_bounds, max_bounds, gaussians, layer_config,
                            height_scanner, image_size, increase_radius=5,
                            device='cuda', scene_center=None, per_position_top_k=1):
    
    relative_h = layer_config['relative_height']
    radius = layer_config['radius']
    layer_name = layer_config['name']
    max_iter = layer_config.get('max_iter', 100)
    
    print(f"\n🚀 开始生成层级: {layer_name} (H={relative_h}m)")
    
    up_vec_np = height_scanner.up_vec
    plane_u_np = height_scanner.plane_u
    plane_v_np = height_scanner.plane_v
    up_vec_t = torch.tensor(up_vec_np, dtype=torch.float32, device=device)
    plane_u_np = plane_u_np.astype(np.float32)
    plane_v_np = plane_v_np.astype(np.float32)
    if scene_center is None:
        scene_center = (min_bounds + max_bounds) / 2
    else:
        scene_center = torch.tensor(scene_center, dtype=min_bounds.dtype)
    scene_size = max_bounds - min_bounds
    
    # --- 定义相机位置生成区域 (Pos Bounds) ---
    # 相机本身的飞行动作范围 (例如 80% 区域)
    bound_rate = 0.05
    pos_x_min = min_bounds[0] + scene_size[0] * bound_rate
    pos_x_max = max_bounds[0] - scene_size[0] * bound_rate
    pos_y_min = min_bounds[1] + scene_size[1] * bound_rate
    pos_y_max = max_bounds[1] - scene_size[1] * bound_rate
    
    # --- [新] 定义视线有效区域 (LookAt Bounds) ---
    # 这是判断相机"看的是不是有效内容"的边界。
    # 我们稍微缩进一点点 (例如 20%)，确保光轴中心落在场景内部
    # 如果 look_at 落在这个范围外，相机就被剔除
    look_margin = 0.15
    valid_look_x_min = min_bounds[0] + scene_size[0] * look_margin
    valid_look_x_max = max_bounds[0] - scene_size[0] * look_margin
    valid_look_y_min = min_bounds[1] + scene_size[1] * look_margin
    valid_look_y_max = max_bounds[1] - scene_size[1] * look_margin
    
    # 1. 种子初始化 (保持不变)
    seed_cameras = []
    seed_positions = []
    
    grid_steps = np.linspace(-0.3, 0.3, 3)
    for ox in grid_steps:
        for oy in grid_steps:
            raw_x = scene_center[0] + ox * scene_size[0] * 0.35
            raw_y = scene_center[1] + oy * scene_size[1] * 0.35
            x, y, surf_z, seed_source = resolve_seed_position(
                height_scanner, raw_x.item(), raw_y.item(), scene_size
            )
            if seed_source == 'nearby':
                print(
                    f"提示: 种子点 ({raw_x:.2f}, {raw_y:.2f}) 未直接命中，"
                    f"改用附近落点 ({x:.2f}, {y:.2f})。"
                )
            elif seed_source == 'avg_z':
                print(
                    f"警告: 种子点 ({raw_x:.2f}, {raw_y:.2f}) 及其邻域均未命中，"
                    f"退回平均高度 {surf_z:.2f} 生成保底视角。"
                )

            look_at = torch.tensor([x, y, surf_z], device=device, dtype=torch.float32)
            pos = look_at + up_vec_t * float(relative_h)

            cam = create_lookat_camera(pos, look_at, plane_u_np, image_size, device)
            seed_positions.append(pos.cpu().numpy())
            seed_cameras.append(cam)
            
    queue = deque(seed_cameras)
    layer_cameras = seed_cameras.copy()
    layer_positions = seed_positions.copy()
    local_tree = KDTree(layer_positions) if len(layer_positions) > 0 else None
    
    if not local_tree: return [], []

    # Fisher Setups
    cfg = argparse.Namespace(debug=False, antialiasing=False, compute_cov3D_python=False, convert_SHs_python=False)
    bg = torch.tensor([0, 0, 0], dtype=torch.float32, device=device)
    
    pbar = tqdm(total=max_iter, desc=f"Layer {layer_name}")
    iteration = 0
    
    while queue and iteration < max_iter:
        iteration += 1
        pbar.update(1)
        
        parent_camera = queue.popleft()
        parent_pos = extract_camera_position(parent_camera)
        
        if iteration % increase_radius == 0:
            radius += relative_h * 0.01 
            
        candidates = []
        attempts = 0
        
        while len(candidates) < 60 and attempts < 100:
            attempts += 1
            
            # 位置扩散
            angle = np.random.uniform(0, 2 * np.pi)
            dist = np.random.uniform(radius * 0.5, radius * 1.5)
            new_x = parent_pos[0].item() + dist * np.cos(angle)
            new_y = parent_pos[1].item() + dist * np.sin(angle)
            
            # 1. 检查相机位置本身是否越界
            if not (pos_x_min <= new_x <= pos_x_max and pos_y_min <= new_y <= pos_y_max):
                continue
            
            is_hit, surf_point = height_scanner.get_safe_surface_point(new_x, new_y)
            if not is_hit: continue

            surf_pt = torch.tensor(surf_point, device=device, dtype=torch.float32)
            new_pos = surf_pt + up_vec_t * float(relative_h)
            
            d, _ = local_tree.query(new_pos.cpu().numpy())
            if d < radius * 0.7: continue
            
            # --- 生成同一位置的 5 个视角候选集 (含视线过滤) ---
            position_candidates = []
            
            # (A) 垂直向下 (Nadir)
            # 垂直向下的 look_at 就是 (new_x, new_y)
            # 因为我们在上方已经检查了 new_x, new_y 在 pos_bounds 内，通常也在 look_bounds 内
            # 但为了严谨，我们还是检查一下
            if (valid_look_x_min <= new_x <= valid_look_x_max and 
                valid_look_y_min <= new_y <= valid_look_y_max):
                
                look_at_center = surf_pt
                cam_nadir = create_lookat_camera(new_pos, look_at_center, plane_u_np, image_size, device)
                position_candidates.append((cam_nadir, new_pos)) 
            
            # (B) 四个倾斜视角 (Oblique)
            tilt_angle_deg = np.random.uniform(30, 60)
            # tilt_angle_deg = np.random.uniform(0, 45)
            look_offset = relative_h * np.tan(np.deg2rad(tilt_angle_deg))
            
            offsets = [(look_offset, 0), (-look_offset, 0), (0, look_offset), (0, -look_offset)]
            
            for off_x, off_y in offsets:
                offset_vec = torch.tensor(
                    plane_u_np * off_x + plane_v_np * off_y,
                    dtype=torch.float32,
                    device=device,
                )
                look_at_oblique = surf_pt + offset_vec
                target_x = float(look_at_oblique[0])
                target_y = float(look_at_oblique[1])
                
                # === [新] 视线剔除核心逻辑 ===
                # 如果注视点 (target_x, target_y) 跑出了场景有效范围
                # 直接丢弃这个方向的相机，不生成，不加入 candidates
                if not (valid_look_x_min <= target_x <= valid_look_x_max and 
                        valid_look_y_min <= target_y <= valid_look_y_max):
                    # print("DEBUG: 剔除越界视线") 
                    continue
                
                cam_oblique = create_lookat_camera(new_pos, look_at_oblique, plane_u_np, image_size, device)
                position_candidates.append((cam_oblique, new_pos))

            if not position_candidates:
                continue

            eval_batch = [item[0] for item in position_candidates]
            effective_top_k = min(per_position_top_k, len(eval_batch))
            try:
                top_results = find_next_best_view(
                    eval_batch,
                    gaussians,
                    cfg,
                    bg,
                    top_k=effective_top_k
                )
            except Exception:
                continue

            if effective_top_k <= 1:
                top_results = [top_results]

            for idx, score, _ in top_results:
                if idx < 0:
                    continue
                score_value = score.item() if isinstance(score, torch.Tensor) else score
                if not np.isfinite(score_value):
                    continue
                cam, pos = position_candidates[idx]
                candidates.append((score_value, cam, pos))

        if not candidates:
            continue

        candidates.sort(key=lambda x: x[0], reverse=True)
        accepted_position_keys = set()
        
        added_count = 0
        for _, cam, pos in candidates:
            if added_count >= 5:
                break

            pos_np = pos.cpu().numpy()
            pos_key = tuple(np.round(pos_np, 6))

            if pos_key not in accepted_position_keys:
                d, _ = local_tree.query(pos_np)
                if d <= radius * 0.01:
                    continue
                accepted_position_keys.add(pos_key)

            layer_cameras.append(cam)
            layer_positions.append(pos_np)
            queue.append(cam)
            local_tree = KDTree(layer_positions)
            added_count += 1
                
    pbar.close()
    return layer_cameras, layer_positions

# ... [主函数保持不变] ...
def main():
    parser = argparse.ArgumentParser(description='自动适应地形跟随相机 (视线过滤版)')
    parser.add_argument('--ply_file', type=str, required=True)
    parser.add_argument('--mesh_file', type=str, required=True)
    parser.add_argument('--output_dir', type=str, default='./output')
    parser.add_argument('--image_width', type=int, default=1024)
    parser.add_argument('--image_height', type=int, default=768)
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--increase_radius', type=int, default=5)
    
    parser.add_argument('--low_h', type=float, default=3.0) 
    parser.add_argument('--high_h', type=float, default=8.0)
    parser.add_argument('--low_iter', type=int, default=100)
    parser.add_argument('--high_iter', type=int, default=50)
    parser.add_argument('--low_radius', type=float, default=0.5)
    parser.add_argument('--high_radius', type=float, default=1.0)
    parser.add_argument('--per_position_top_k', type=int, default=3,  #matrix is 3,other is 1
                        help='每个位置生成的最多 5 个不同朝向候选中保留前几个')
    parser.add_argument('--scene_center', type=float, nargs=3, metavar=('X', 'Y', 'Z'),
                        default=None, help='可选的场景中心坐标，格式: X Y Z')
    parser.add_argument('--up_axis', type=str, default='-z', choices=['+z', '-z'],
                        help="用于确定地面平面法线的朝向: '+z' 法线朝 +Z 一侧（Z-up，如 MatrixCity），'-z' 朝 -Z 一侧（Z-down，如 Rubble/Building/NWPU）")
    parser.add_argument('--no_ground_plane_fit', action='store_true',
                        help="关闭地面主平面拟合，直接使用 --up_axis 指定的坐标轴方向（默认会拟合碰撞网格地面法线）")

    # argparse treats a standalone -z as an option. Accept the old README syntax too.
    argv = sys.argv[1:]
    for i in range(len(argv) - 2, -1, -1):
        if argv[i:i + 2] == ["--up_axis", "-z"]:
            argv[i:i + 2] = ["--up_axis=-z"]
    args = parser.parse_args(argv)
    
    if not os.path.exists(args.mesh_file):
        parser.error(f"Mesh file not found: {args.mesh_file}")

    min_bounds, max_bounds, gaussians = load_gaussian_ply(args.ply_file)
    height_scanner = HeightScanner(
        args.mesh_file,
        up_axis=args.up_axis,
        fit_ground_plane=not args.no_ground_plane_fit,
    )
    
    layers_config = [
        {'name': 'Low_Altitude', 'relative_height': abs(args.low_h), 'radius': args.low_radius, 'max_iter': args.low_iter},
        {'name': 'High_Altitude', 'relative_height': abs(args.high_h), 'radius': args.high_radius, 'max_iter': args.high_iter}
    ]
    
    all_cameras = []
    all_positions = []
    all_ids = []
    global_counter = 0
    
    for cfg in layers_config:
        cams, pos = generate_adaptive_layer(
            min_bounds, max_bounds, gaussians, cfg, height_scanner, 
            (args.image_height, args.image_width), 
            increase_radius=args.increase_radius, device=args.device,
            scene_center=args.scene_center,
            per_position_top_k=args.per_position_top_k
        )
        all_cameras.extend(cams)
        all_positions.extend(pos)
        for _ in range(len(cams)):
            all_ids.append(global_counter)
            global_counter += 1
            
    if not all_cameras:
        parser.error("No camera poses generated. Check scene bounds and sampling parameters.")
    os.makedirs(args.output_dir, exist_ok=True)
    # save_path = os.path.join(args.output_dir, "camera_poses_bfs_wo_increase.txt")
    save_path = os.path.join(args.output_dir, "camera_poses_bfs.txt")

    
    with open(save_path, 'w') as f:
        f.write(f"# Filtered Cameras (Look-At Check)\n")
        f.write(f"# Avg Z Used: {height_scanner.avg_z:.2f}\n")
        f.write(f"# Up Vector: {np.round(height_scanner.up_vec, 6).tolist()}\n")
        f.write(f"# Format: id x y z qw qx qy qz\n")
        
        for idx, cam, pos in zip(all_ids, all_cameras, all_positions):
            W2C = cam.world_view_transform.T
            R = W2C[:3, :3].cpu().numpy()
            rot = Rotation.from_matrix(R)
            quat = rot.as_quat() 
            f.write(f"{idx} {pos[0]:.6f} {pos[1]:.6f} {pos[2]:.6f} "
                    f"{quat[3]:.6f} {quat[0]:.6f} {quat[1]:.6f} {quat[2]:.6f}\n")
            
    print(f"完成！已保存 {len(all_cameras)} 个相机。")

if __name__ == '__main__':
    main()
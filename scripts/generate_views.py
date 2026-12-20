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
    def __init__(self, mesh_path):
        print(f"正在加载碰撞网格: {mesh_path} ...")
        self.mesh = trimesh.load(mesh_path, force='mesh')
        self.up_vec, self.gravity_vec = self._detect_orientation()
        self.intersector = trimesh.ray.ray_pyembree.RayMeshIntersector(self.mesh)
        self.bounds = self.mesh.bounds
        self.avg_z = np.mean(self.mesh.vertices[:, 2])
        print(f"场景平均高度 (Avg Z) = {self.avg_z:.2f}", "up_vec =", self.up_vec)

    def _detect_orientation(self):
        normals = self.mesh.face_normals
        avg_normal = np.mean(normals, axis=0)
        if avg_normal[2] >= 0:
            return np.array([0.0, 0.0, 1.0]), np.array([0.0, 0.0, -1.0])
        else:
            return np.array([0.0, 0.0, -1.0]), np.array([0.0, 0.0, 1.0])

    def get_safe_surface_height(self, x, y):
        if self.up_vec[2] > 0: start_z = self.bounds[1][2] + 100.0
        else: start_z = self.bounds[0][2] - 100.0
        ray_origins = np.array([[x, y, start_z]])
        ray_directions = np.array([self.gravity_vec])
        locations, _, _ = self.intersector.intersects_location(
            ray_origins=ray_origins, ray_directions=ray_directions, multiple_hits=True)
        if len(locations) == 0: return False, -9999.0
        hit_z_values = locations[:, 2]
        if self.up_vec[2] > 0: final_z = max(np.max(hit_z_values), self.avg_z)
        else: final_z = min(np.min(hit_z_values), self.avg_z)
        return True, final_z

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
    is_hit, surf_z = height_scanner.get_safe_surface_height(x, y)
    if is_hit:
        return x, y, surf_z, 'direct'

    search_radius = max(scene_size[0].item(), scene_size[1].item()) * 0.05
    ring_count = 3
    angle_count = 8
    best_candidate = None

    for ring_idx in range(1, ring_count + 1):
        radius = search_radius * ring_idx / ring_count
        for angle in np.linspace(0.0, 2.0 * np.pi, angle_count, endpoint=False):
            cand_x = x + radius * np.cos(angle)
            cand_y = y + radius * np.sin(angle)
            is_hit, cand_z = height_scanner.get_safe_surface_height(cand_x, cand_y)
            if not is_hit:
                continue

            distance_sq = (cand_x - x) ** 2 + (cand_y - y) ** 2
            if best_candidate is None or distance_sq < best_candidate[0]:
                best_candidate = (distance_sq, cand_x, cand_y, cand_z)

    if best_candidate is not None:
        _, cand_x, cand_y, cand_z = best_candidate
        return cand_x, cand_y, cand_z, 'nearby'

    return x, y, height_scanner.avg_z, 'avg_z'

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

            z_cam = surf_z + (up_vec_np[2] * relative_h)
            pos = torch.tensor([x, y, z_cam], device=device, dtype=torch.float32)
            look_at = torch.tensor([x, y, surf_z], device=device, dtype=torch.float32)
            
            cam = create_lookat_camera(pos, look_at, -up_vec_np, image_size, device)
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
            
            is_hit, surf_z = height_scanner.get_safe_surface_height(new_x, new_y) 
            if not is_hit: continue
            
            z_cam = surf_z + (up_vec_np[2] * relative_h)
            new_pos = torch.tensor([new_x, new_y, z_cam], device=device, dtype=torch.float32)
            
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
                
                look_at_center = torch.tensor([new_x, new_y, surf_z], device=device, dtype=torch.float32)
                cam_nadir = create_lookat_camera(new_pos, look_at_center, np.array([1,0,0]), image_size, device)
                position_candidates.append((cam_nadir, new_pos)) 
            
            # (B) 四个倾斜视角 (Oblique)
            tilt_angle_deg = np.random.uniform(30, 60)
            # tilt_angle_deg = np.random.uniform(0, 45)
            look_offset = relative_h * np.tan(np.deg2rad(tilt_angle_deg))
            
            offsets = [(look_offset, 0), (-look_offset, 0), (0, look_offset), (0, -look_offset)]
            
            for off_x, off_y in offsets:
                target_x = new_x + off_x
                target_y = new_y + off_y
                
                # === [新] 视线剔除核心逻辑 ===
                # 如果注视点 (target_x, target_y) 跑出了场景有效范围
                # 直接丢弃这个方向的相机，不生成，不加入 candidates
                if not (valid_look_x_min <= target_x <= valid_look_x_max and 
                        valid_look_y_min <= target_y <= valid_look_y_max):
                    # print("DEBUG: 剔除越界视线") 
                    continue
                
                look_at_oblique = torch.tensor([target_x, target_y, surf_z], device=device, dtype=torch.float32)
                cam_oblique = create_lookat_camera(new_pos, look_at_oblique, np.array([1,0,0]), image_size, device)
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

    args = parser.parse_args()
    
    if not os.path.exists(args.mesh_file):
        print("Error: Mesh file not found.")
        return

    min_bounds, max_bounds, gaussians = load_gaussian_ply(args.ply_file)
    height_scanner = HeightScanner(args.mesh_file)
    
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
            
    os.makedirs(args.output_dir, exist_ok=True)
    # save_path = os.path.join(args.output_dir, "camera_poses_bfs_wo_increase.txt")
    save_path = os.path.join(args.output_dir, "camera_poses_bfs.txt")

    
    with open(save_path, 'w') as f:
        f.write(f"# Filtered Cameras (Look-At Check)\n")
        f.write(f"# Avg Z Used: {height_scanner.avg_z:.2f}\n")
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
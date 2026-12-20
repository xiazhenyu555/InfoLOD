import numpy as np
import open3d as o3d
from plyfile import PlyData
import trimesh
import argparse

def extract_collision_mesh_from_gs(ply_path, output_mesh_path, opacity_threshold=0.2, voxel_size=0.5):
    """
    从 3DGS ply 文件提取粗糙的碰撞网格 (无需 COLMAP)
    
    :param ply_path: 3DGS 训练好的 point_cloud.ply 路径
    :param output_mesh_path: 输出的 .obj 文件路径
    :param opacity_threshold: 不透明度过滤阈值 (建议 0.1 - 0.5)
                              值越大，Mesh 越瘦，只保留最实心的部分；
                              值越小，Mesh 越胖，包含更多稀薄气体。
    :param voxel_size: 体素化网格大小 (米)，用于下采样点云，越大越粗糙但越快。
    """
    print(f"正在加载 3DGS 模型: {ply_path} ...")
    plydata = PlyData.read(ply_path)
    
    # 1. 读取坐标 (x, y, z)
    xyz = np.stack((plydata['vertex']['x'], 
                    plydata['vertex']['y'], 
                    plydata['vertex']['z']), axis=1)
    
    # 2. 读取不透明度 (opacity)
    # 3DGS 存储的通常是 logit(opacity) 或者 sigmoid 后的值
    # 原版 3DGS 代码存储的是 scaling 和 rot，opacity 单独存。
    # 标准 ply 中通常属性名为 'opacity'，且经过 sigmoid 激活 (0~1) 或者 raw logit。
    # 这里假设是经过 sigmoid 的 0-1 值，或者是原始 logit。
    # 如果你的 ply opactiy 是负数很多的，说明是 logit，需要 sigmoid 转换: 1 / (1 + exp(-x))
    
    opacities = plydata['vertex']['opacity']
    
    # 简单的 heuristic: 如果 max(opacities) > 1，说明可能没做 sigmoid，或者是其他格式
    # 通常 3DGS PLY 里的 opacity 是经过激活函数的，或者在加载器里处理。
    # 这里我们假设它是 raw data，应用一个 sigmoid 以防万一 (如果是 0-1 也没关系，影响不大)
    # 为了通用性，我们直接对原始值进行排序筛选，或者应用 sigmoid
    
    # 检查是否需要 sigmoid (如果全是负数)
    if np.max(opacities) > 10 or np.min(opacities) < -10:
        print("检测到 Opacity 为 Logit 格式，应用 Sigmoid...")
        opacities = 1 / (1 + np.exp(-opacities))
        
    print(f"原始高斯球数量: {len(xyz)}")
    
    # 3. 过滤：只保留“实心”的高斯球
    mask = opacities > opacity_threshold
    filtered_xyz = xyz[mask]
    print(f"过滤后剩余实心点数量: {len(filtered_xyz)}")
    
    if len(filtered_xyz) == 0:
        raise ValueError("阈值设置过高，没有点被保留！")

    # 4. 转为 Open3D 点云
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(filtered_xyz)
    
    # 5. 下采样 (Voxel Downsample)
    # 这一步极其重要，可以去噪，规范化密度，加快 Mesh 生成
    print(f"正在进行体素下采样 (Size={voxel_size})...")
    pcd = pcd.voxel_down_sample(voxel_size=voxel_size)
    print(f"下采样后点数量: {len(pcd.points)}")
    
    # 6. 生成 Mesh
    # 方法 A: Alpha Shapes (推荐，生成包围壳)
    # alpha 参数决定了网格的松紧程度。alpha 越大，网格越接近凸包；alpha 越小，网格越贴合细节（可能有洞）
    # 通常 alpha 取值 2 * voxel_size 比较合适
    alpha = voxel_size * 2.0 
    print(f"正在生成 Alpha Shape Mesh (alpha={alpha})...")
    mesh = o3d.geometry.TriangleMesh.create_from_point_cloud_alpha_shape(pcd, alpha)
    
    # 方法 B: 滚球法 (Ball Pivoting) - 需要先计算法线，较麻烦
    # 方法 C: 泊松重建 (Poisson) - 同样需要法线，且生成的 Mesh 是封闭水密的，可能不适合非封闭场景
    
    # 7. 优化与保存
    mesh.compute_vertex_normals()
    
    # 检查 Mesh 是否有效
    if len(mesh.triangles) == 0:
        raise ValueError("Mesh has no triangles. Increase alpha or reduce opacity_threshold.")
    else:
        print(f"Mesh 生成成功: {len(mesh.vertices)} 顶点, {len(mesh.triangles)} 面片")
        if not o3d.io.write_triangle_mesh(output_mesh_path, mesh):
            raise OSError(f"Failed to write mesh: {output_mesh_path}")
        print(f"已保存至: {output_mesh_path}")

    return output_mesh_path

# ==========================================
# 2. 在采样循环中使用 Trimesh 进行检测
# ==========================================

class MeshCollisionChecker:
    def __init__(self, mesh_path):
        # 使用 Trimesh 加载刚才生成的 obj
        # force='mesh' 确保加载为 mesh 对象
        self.mesh = trimesh.load(mesh_path, force='mesh')
        
        # 建立 BVH 树或 Embree 加速结构 (Trimesh 自动处理)
        # 这是一个非常快的空间索引
        self.collider = trimesh.collision.CollisionManager()
        self.collider.add_object('scene', self.mesh)

    def is_inside(self, point_np):
        """
        判断点是否在 Mesh 内部 (适用于封闭 Mesh)
        注意：Alpha Shape 生成的 Mesh 未必完全封闭 (Watertight)。
        如果 Mesh 不封闭，contains_points 可能不准。
        
        替代方案：使用最近距离 (Proximity)
        如果点距离 Mesh 表面非常近（且法线方向相反），则可能在内部。
        
        但在 LOD 生成中，最简单的做法是：
        检查点到 Mesh 的距离。如果距离非常小（< 0.1m），说明撞墙了。
        """
        
        # 简单粗暴方案：距离场检测
        # signed_distance: 正值在外部，负值在内部 (如果 Mesh 封闭且法线正确)
        # 即使 Mesh 不封闭，我们也可以设定：如果距离 Mesh 表面 < r (比如 0.5m)，则认为是不安全区域
        
        points = point_np.reshape(1, 3)
        # trimesh.proximity.signed_distance 需要 watertight mesh。
        # 如果你的 mesh 有洞，最好用 proximity.closest_point
        
        closest_points, distances, triangle_id = trimesh.proximity.closest_point(self.mesh, points)
        
        # 判定逻辑：
        # 如果你离最近的墙面距离小于 "安全半径" (比如 0.5米)，就认为是在墙里或者贴着墙
        # 这种方法不分里外，只要靠近墙就算碰撞，非常适合防止穿模。
        safety_margin = 0.5 
        if distances[0] < safety_margin:
            return True # 撞墙/在墙内
            
        return False
    
    def is_line_of_sight_blocked(self, start_pos, end_pos):
        """
        射线检测：判断两点之间是否有障碍物
        """
        # ray_intersects_location 返回交点、索引等
        # 构造射线方向
        direction = end_pos - start_pos
        length = np.linalg.norm(direction)
        direction /= length
        
        # 发射射线
        intersections = self.mesh.ray.intersects_location(
            ray_origins=[start_pos],
            ray_directions=[direction]
        )
        
        # intersections[0] 是交点坐标数组
        if len(intersections[0]) > 0:
            # 检查交点距离是否小于这一段的长度
            # 如果交点距离比 length 小，说明中间有东西挡住了
            # 计算到第一个交点的距离
            dists = np.linalg.norm(intersections[0] - start_pos, axis=1)
            min_dist = np.min(dists)
            
            if min_dist < length:
                return True # 被遮挡
                
        return False

# ==========================================
# 示例用法
# ==========================================
if __name__ == "__main__":
    
    parser = argparse.ArgumentParser(description='Extract a collision proxy mesh from a 3DGS PLY model')
    parser.add_argument('--ply_file', type=str, required=True,
                       help='高斯场景PLY文件路径')
    parser.add_argument('--mesh_file', type=str, default=None,
                       help='Mesh文件路径（可选）')
    args = parser.parse_args()
    # 1. 预处理：只跑一次
    ply_file = args.ply_file
    mesh_file = args.mesh_file
    if mesh_file is None:
        mesh_file = ply_file.replace('.ply', '_collision_mesh.obj')
    # 提取 Mesh (根据你的场景尺度调整 voxel_size，城市场景建议 0.5 或 1.0)
    #extract_collision_mesh_from_gs(ply_file, mesh_file, opacity_threshold=0.01, voxel_size=0.1)
    extract_collision_mesh_from_gs(ply_file, mesh_file, opacity_threshold=0.01, voxel_size=0.05)
    
    # # 2. 采样时加载
    # checker = MeshCollisionChecker(mesh_file)
    
    # # 测试点
    # test_pt = np.array([0.0, 0.0, 0.0]) 
    # if checker.is_inside(test_pt):
    #     print("该点距离建筑物太近，拒绝采样！")
    # else:
    #     print("该点安全。")
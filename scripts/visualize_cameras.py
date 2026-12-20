#!/usr/bin/env python3
"""
可视化BFS生成的相机位姿
读取camera_poses_bfs.txt文件并使用Open3D和matplotlib绘图展示
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from scipy.spatial.transform import Rotation
import argparse
import os
import open3d as o3d
import copy

def load_camera_poses(filepath):
    """
    从txt文件加载相机位姿
    
    Args:
        filepath: 位姿文件路径
        
    Returns:
        positions: (N, 3) 相机位置数组
        rotations: (N, 3, 3) 相机到世界坐标系的旋转矩阵数组
        camera_ids: (N,) 相机ID数组
    """
    positions = []
    rotations = []
    camera_ids = []
    
    with open(filepath, 'r') as f:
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
            
            camera_ids.append(cam_id)
            positions.append([x, y, z])
            
            # colmap_to_custom.py 导出的四元数表示 W2C 旋转。
            # 可视化时需要把相机坐标系下的视锥体点变换到世界坐标系，
            # 因此这里统一转换为 C2W 旋转再返回。
            rot_w2c = Rotation.from_quat([qx, qy, qz, qw]).as_matrix()
            rotations.append(rot_w2c.T)
    
    return np.array(positions), np.array(rotations), np.array(camera_ids)


def load_mesh(filepath):
    """
    从mesh文件加载3D模型并计算包围盒
    
    Args:
        filepath: mesh文件路径（支持.obj, .ply, .stl等格式）
        
    Returns:
        mesh: Open3D TriangleMesh对象
        bbox_min: (3,) 包围盒最小坐标
        bbox_max: (3,) 包围盒最大坐标
    """
    mesh = o3d.io.read_triangle_mesh(filepath)
    
    if not mesh.has_vertices():
        print(f"警告: Mesh文件为空或无效")
        return None, None, None
    
    vertices = np.asarray(mesh.vertices)
    bbox_min = vertices.min(axis=0)
    bbox_max = vertices.max(axis=0)
    
    print(f"加载Mesh: {len(vertices)} 个顶点, {len(mesh.triangles)} 个三角面")
    print(f"包围盒范围:")
    print(f"  X: [{bbox_min[0]:.3f}, {bbox_max[0]:.3f}] m")
    print(f"  Y: [{bbox_min[1]:.3f}, {bbox_max[1]:.3f}] m")
    print(f"  Z: [{bbox_min[2]:.3f}, {bbox_max[2]:.3f}] m")
    
    return mesh, bbox_min, bbox_max


def create_camera_frustum_lineset(position, rotation, scale=0.1, color=[1, 0, 0]):
    """
    创建相机视锥体的LineSet对象（用于Open3D显示）
    
    Args:
        position: 相机位置 (3,)
        rotation: 相机到世界坐标系的旋转矩阵 (3, 3)
        scale: 视锥体大小
        color: RGB颜色 [0-1]
    
    Returns:
        Open3D LineSet对象
    """
    # 定义相机坐标系下的视锥体顶点
    frustum_points = np.array([
        [0, 0, 0],           # 相机中心
        [-1, -1, 2],         # 左下
        [1, -1, 2],          # 右下
        [1, 1, 2],           # 右上
        [-1, 1, 2],          # 左上
    ]) * scale
    
    # 变换到世界坐标系
    world_points = (rotation @ frustum_points.T).T + position
    
    # 定义视锥体的边
    lines = [
        [0, 1], [0, 2], [0, 3], [0, 4],  # 从相机中心到四个角
        [1, 2], [2, 3], [3, 4], [4, 1],  # 底面四边
    ]
    
    # 创建LineSet
    line_set = o3d.geometry.LineSet()
    line_set.points = o3d.utility.Vector3dVector(world_points)
    line_set.lines = o3d.utility.Vector2iVector(lines)
    line_set.colors = o3d.utility.Vector3dVector([color for _ in range(len(lines))])
    
    return line_set


def visualize_with_open3d(positions, rotations, camera_ids, mesh=None, 
                          show_frustum=True, show_trajectory=True):
    """
    使用Open3D可视化相机位姿和mesh
    
    Args:
        positions: (N, 3) 相机位置数组
        rotations: (N, 3, 3) 相机旋转矩阵数组
        camera_ids: (N,) 相机ID数组
        mesh: Open3D TriangleMesh对象（可选）
        show_frustum: 是否显示相机视锥体
        show_trajectory: 是否显示轨迹连线
    """
    print("使用Open3D进行3D可视化...")
    
    # 创建可视化对象列表
    geometries = []
    
    # 添加mesh
    if mesh is not None:
        # 1. 基础清理，防止坏数据
        mesh.remove_duplicated_vertices()
        mesh.remove_degenerate_triangles()
        
        mesh.compute_vertex_normals()
        mesh.paint_uniform_color([0.6, 0.6, 0.6])  # 灰色mesh
        geometries.append(mesh)
        # 3. 【核心修复】创建背面的副本并加入渲染
        # 这通过反转三角形的顶点顺序，让背面变成"正面"
        mesh_back = copy.deepcopy(mesh)
        # 将三角形索引 [0, 1, 2] 变为 [2, 1, 0] (反转绕序)
        mesh_back.triangles = o3d.utility.Vector3iVector(
            np.asarray(mesh_back.triangles)[:, ::-1]
        )
        mesh_back.compute_vertex_normals() # 重新计算反向法线
        mesh_back.paint_uniform_color([0.6, 0.6, 0.6]) # 同样的颜色
        geometries.append(mesh_back)
        
    # 添加相机位置点云
    camera_pcd = o3d.geometry.PointCloud()
    camera_pcd.points = o3d.utility.Vector3dVector(positions)
    
    # 根据camera_id生成颜色（使用viridis色图）
    colors = plt.cm.viridis(camera_ids / camera_ids.max())[:, :3]
    camera_pcd.colors = o3d.utility.Vector3dVector(colors)
    geometries.append(camera_pcd)
    
    # 添加轨迹连线
    # if show_trajectory and len(positions) > 1:
    #     trajectory_lines = [[i, i+1] for i in range(len(positions)-1)]
    #     trajectory_lineset = o3d.geometry.LineSet()
    #     trajectory_lineset.points = o3d.utility.Vector3dVector(positions)
    #     trajectory_lineset.lines = o3d.utility.Vector2iVector(trajectory_lines)
    #     trajectory_lineset.colors = o3d.utility.Vector3dVector(
    #         [[0.5, 0.5, 0.5] for _ in range(len(trajectory_lines))]
    #     )
    #     geometries.append(trajectory_lineset)
    
    # 添加相机视锥体（采样显示）
    if show_frustum:
        step = max(1, len(positions) // 200)  # 最多显示50个视锥体
        for i in range(0, len(positions), step):
            frustum = create_camera_frustum_lineset(
                positions[i], rotations[i], 
                scale=0.2, color=[1, 0, 0]
            )
            geometries.append(frustum)
    
    # # 添加坐标系
    coord_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=1.0, origin=[0, 0, 0])
    geometries.append(coord_frame)
    
    # 可视化
    o3d.visualization.draw_geometries(
        geometries,
        window_name="BFS Camera Poses Visualization",
        width=1920,
        height=1080,
        left=50,
        top=50
    )


def draw_bounding_box(ax, bbox_min, bbox_max, color='orange', linewidth=2, alpha=0.8):
    """
    绘制包围盒
    
    Args:
        ax: matplotlib 3D axis
        bbox_min: (3,) 包围盒最小坐标
        bbox_max: (3,) 包围盒最大坐标
        color: 线条颜色
        linewidth: 线条宽度
        alpha: 透明度
    """
    # 定义包围盒的8个顶点
    corners = np.array([
        [bbox_min[0], bbox_min[1], bbox_min[2]],
        [bbox_max[0], bbox_min[1], bbox_min[2]],
        [bbox_max[0], bbox_max[1], bbox_min[2]],
        [bbox_min[0], bbox_max[1], bbox_min[2]],
        [bbox_min[0], bbox_min[1], bbox_max[2]],
        [bbox_max[0], bbox_min[1], bbox_max[2]],
        [bbox_max[0], bbox_max[1], bbox_max[2]],
        [bbox_min[0], bbox_max[1], bbox_max[2]],
    ])
    
    # 定义包围盒的12条边
    edges = [
        (0, 1), (1, 2), (2, 3), (3, 0),  # 底面
        (4, 5), (5, 6), (6, 7), (7, 4),  # 顶面
        (0, 4), (1, 5), (2, 6), (3, 7),  # 垂直边
    ]
    
    for edge in edges:
        pts = corners[list(edge)]
        ax.plot3D(pts[:, 0], pts[:, 1], pts[:, 2], 
                 color=color, linewidth=linewidth, alpha=alpha)
    
    # 添加包围盒标签
    center = (bbox_min + bbox_max) / 2
    ax.text(center[0], center[1], bbox_max[2], 
           'Scene BBox', fontsize=10, color=color, weight='bold')


def draw_camera_frustum(ax, position, rotation, scale=0.5, color='blue', alpha=0.6):
    """
    绘制相机视锥体
    
    Args:
        ax: matplotlib 3D axis
        position: 相机位置 (3,)
        rotation: 相机到世界坐标系的旋转矩阵 (3, 3)
        scale: 视锥体大小
        color: 颜色
        alpha: 透明度
    """
    # 定义相机坐标系下的视锥体顶点（简化为金字塔）
    frustum_points = np.array([
        [0, 0, 0],           # 相机中心
        [-1, -1, 2],         # 左下
        [1, -1, 2],          # 右下
        [1, 1, 2],           # 右上
        [-1, 1, 2],          # 左上
    ]) * scale
    
    # 变换到世界坐标系
    world_points = (rotation @ frustum_points.T).T + position
    
    # 绘制视锥体边缘
    edges = [
        (0, 1), (0, 2), (0, 3), (0, 4),  # 从相机中心到四个角
        (1, 2), (2, 3), (3, 4), (4, 1),  # 底面四边
    ]
    
    for edge in edges:
        pts = world_points[list(edge)]
        ax.plot3D(pts[:, 0], pts[:, 1], pts[:, 2], color=color, alpha=alpha, linewidth=0.8)


def visualize_camera_poses(positions, rotations, camera_ids, 
                           show_frustum=True, show_trajectory=True,
                           point_size=10, save_path=None, bbox_min=None, bbox_max=None):
    """
    可视化相机位姿
    
    Args:
        positions: (N, 3) 相机位置
        rotations: (N, 3, 3) 相机旋转矩阵
        camera_ids: (N,) 相机ID
        show_frustum: 是否显示相机视锥体
        show_trajectory: 是否显示轨迹连线
        point_size: 相机点大小
        save_path: 保存图像路径（None则不保存）
        bbox_min: (3,) 场景包围盒最小坐标（可选）
        bbox_max: (3,) 场景包围盒最大坐标（可选）
    """
    fig = plt.figure(figsize=(15, 10))
    ax = fig.add_subplot(111, projection='3d')
    
    # 绘制相机位置
    ax.scatter(positions[:, 0], positions[:, 1], positions[:, 2], 
              c=camera_ids, cmap='viridis', s=point_size, alpha=0.8,
              label='Camera Positions')
    
    # 绘制轨迹连线（按ID顺序）
    if show_trajectory and len(positions) > 1:
        ax.plot(positions[:, 0], positions[:, 1], positions[:, 2],
               color='gray', alpha=0.3, linewidth=0.5, label='BFS Trajectory')
    
    # 绘制相机视锥体（采样显示，避免过于密集）
    if show_frustum:
        step = max(1, len(positions) // 100)  # 最多显示100个视锥体
        for i in range(0, len(positions), step):
            draw_camera_frustum(ax, positions[i], rotations[i], 
                              scale=0.05, color='red', alpha=0.4)
    
    # 绘制场景包围盒
    if bbox_min is not None and bbox_max is not None:
        draw_bounding_box(ax, bbox_min, bbox_max, color='orange', linewidth=2, alpha=0.8)
    
    # 添加第一个和最后一个相机的标注
    if len(positions) > 0:
        ax.text(positions[0, 0], positions[0, 1], positions[0, 2], 
               'Start', fontsize=12, color='green', weight='bold')
        ax.text(positions[-1, 0], positions[-1, 1], positions[-1, 2], 
               'End', fontsize=12, color='red', weight='bold')
    
    # 设置坐标轴标签
    ax.set_xlabel('X (m)', fontsize=12)
    ax.set_ylabel('Y (m)', fontsize=12)
    ax.set_zlabel('Z (m)', fontsize=12)
    ax.set_title(f'BFS Generated Camera Poses ({len(positions)} cameras)', fontsize=14, weight='bold')
    
    # 设置相同的坐标轴缩放比例
    # 如果有包围盒，使用包围盒和相机的联合范围
    if bbox_min is not None and bbox_max is not None:
        all_points = np.vstack([positions, bbox_min.reshape(1, 3), bbox_max.reshape(1, 3)])
        max_range = np.array([
            all_points[:, 0].max() - all_points[:, 0].min(),
            all_points[:, 1].max() - all_points[:, 1].min(),
            all_points[:, 2].max() - all_points[:, 2].min()
        ]).max() / 2.0
        
        mid_x = (all_points[:, 0].max() + all_points[:, 0].min()) * 0.5
        mid_y = (all_points[:, 1].max() + all_points[:, 1].min()) * 0.5
        mid_z = (all_points[:, 2].max() + all_points[:, 2].min()) * 0.5
    else:
        max_range = np.array([
            positions[:, 0].max() - positions[:, 0].min(),
            positions[:, 1].max() - positions[:, 1].min(),
            positions[:, 2].max() - positions[:, 2].min()
        ]).max() / 2.0
        
        mid_x = (positions[:, 0].max() + positions[:, 0].min()) * 0.5
        mid_y = (positions[:, 1].max() + positions[:, 1].min()) * 0.5
        mid_z = (positions[:, 2].max() + positions[:, 2].min()) * 0.5
    
    ax.set_xlim(mid_x - max_range, mid_x + max_range)
    ax.set_ylim(mid_y - max_range, mid_y + max_range)
    ax.set_zlim(mid_z - max_range, mid_z + max_range)
    
    # 添加颜色条
    sm = plt.cm.ScalarMappable(cmap='viridis', 
                               norm=plt.Normalize(vmin=camera_ids.min(), vmax=camera_ids.max()))
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax, pad=0.1, shrink=0.8)
    cbar.set_label('Camera ID', fontsize=12)
    
    ax.legend(fontsize=10)
    plt.tight_layout()
    
    if save_path is not None:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"图像已保存到: {save_path}")
    
    plt.show()


def plot_camera_statistics(positions, camera_ids, save_path=None):
    """
    绘制相机位姿统计图
    
    Args:
        positions: (N, 3) 相机位置
        camera_ids: (N,) 相机ID
        save_path: 保存路径
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # 1. XY平面分布
    ax = axes[0, 0]
    scatter = ax.scatter(positions[:, 0], positions[:, 1], c=camera_ids, 
                        cmap='viridis', s=30, alpha=0.6)
    ax.plot(positions[:, 0], positions[:, 1], 'gray', alpha=0.2, linewidth=0.5)
    ax.set_xlabel('X (m)', fontsize=11)
    ax.set_ylabel('Y (m)', fontsize=11)
    ax.set_title('XY Plane Distribution', fontsize=12, weight='bold')
    ax.grid(True, alpha=0.3)
    ax.axis('equal')
    plt.colorbar(scatter, ax=ax, label='Camera ID')
    
    # 2. 高度分布直方图
    ax = axes[0, 1]
    ax.hist(positions[:, 2], bins=30, color='steelblue', alpha=0.7, edgecolor='black')
    ax.set_xlabel('Z (m)', fontsize=11)
    ax.set_ylabel('Count', fontsize=11)
    ax.set_title('Height Distribution', fontsize=12, weight='bold')
    ax.grid(True, alpha=0.3, axis='y')
    
    # 3. 相机间距统计
    ax = axes[1, 0]
    distances = []
    for i in range(1, len(positions)):
        dist = np.linalg.norm(positions[i] - positions[i-1])
        distances.append(dist)
    
    if len(distances) > 0:
        ax.hist(distances, bins=30, color='coral', alpha=0.7, edgecolor='black')
        ax.axvline(np.mean(distances), color='red', linestyle='--', 
                  linewidth=2, label=f'Mean: {np.mean(distances):.3f}m')
        ax.set_xlabel('Distance to Previous Camera (m)', fontsize=11)
        ax.set_ylabel('Count', fontsize=11)
        ax.set_title('Camera Spacing Distribution', fontsize=12, weight='bold')
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3, axis='y')
    
    # 4. 累积相机数量
    ax = axes[1, 1]
    ax.plot(camera_ids, np.arange(1, len(camera_ids) + 1), 
           color='green', linewidth=2)
    ax.set_xlabel('Camera ID', fontsize=11)
    ax.set_ylabel('Cumulative Count', fontsize=11)
    ax.set_title('Cumulative Camera Generation', fontsize=12, weight='bold')
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path is not None:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"统计图已保存到: {save_path}")
    
    plt.show()


def main():
    parser = argparse.ArgumentParser(description='可视化BFS生成的相机位姿')
    parser.add_argument('--poses_file', type=str, required=True,
                       help='相机位姿txt文件路径')
    parser.add_argument('--mesh_file', type=str, default=None,
                       help='Mesh文件路径（支持.obj, .ply, .stl等格式）')
    parser.add_argument('--no_frustum', action='store_true',
                       help='不显示相机视锥体')
    parser.add_argument('--no_trajectory', action='store_true',
                       help='不显示轨迹连线')
    parser.add_argument('--save_3d', type=str, default=None,
                       help='保存3D可视化图像路径（仅用于matplotlib）')
    parser.add_argument('--save_stats', type=str, default=None,
                       help='保存统计图路径')
    parser.add_argument('--point_size', type=int, default=20,
                       help='相机点大小（仅用于matplotlib）')
    parser.add_argument('--use_matplotlib', action='store_true',
                       help='使用matplotlib而非Open3D进行3D可视化')
    
    args = parser.parse_args()
    
    if not os.path.exists(args.poses_file):
        print(f"错误: 文件不存在 {args.poses_file}")
        return
    
    print(f"加载相机位姿: {args.poses_file}")
    positions, rotations, camera_ids = load_camera_poses(args.poses_file)
    
    print(f"加载了 {len(positions)} 个相机位姿")
    print(f"位置范围:")
    print(f"  X: [{positions[:, 0].min():.3f}, {positions[:, 0].max():.3f}] m")
    print(f"  Y: [{positions[:, 1].min():.3f}, {positions[:, 1].max():.3f}] m")
    print(f"  Z: [{positions[:, 2].min():.3f}, {positions[:, 2].max():.3f}] m")
    
    # 加载Mesh场景（如果提供）
    mesh = None
    bbox_min, bbox_max = None, None
    if args.mesh_file is not None:
        if os.path.exists(args.mesh_file):
            print(f"\n加载Mesh场景: {args.mesh_file}")
            mesh, bbox_min, bbox_max = load_mesh(args.mesh_file)
        else:
            print(f"警告: Mesh文件不存在 {args.mesh_file}")
    
    if len(positions) > 1:
        distances = np.linalg.norm(positions[1:] - positions[:-1], axis=1)
        print(f"相机间距统计:")
        print(f"  平均: {np.mean(distances):.3f} m")
        print(f"  最小: {np.min(distances):.3f} m")
        print(f"  最大: {np.max(distances):.3f} m")
    
    # 选择可视化方式
    if args.use_matplotlib:
        # 使用matplotlib进行3D可视化
        print("\n使用Matplotlib进行3D可视化...")
        visualize_camera_poses(
            positions, rotations, camera_ids,
            show_frustum=not args.no_frustum,
            show_trajectory=not args.no_trajectory,
            point_size=args.point_size,
            save_path=args.save_3d,
            bbox_min=bbox_min,
            bbox_max=bbox_max
        )
    else:
        # 使用Open3D进行3D可视化（默认）
        print("\n使用Open3D进行3D可视化...")
        visualize_with_open3d(
            positions, rotations, camera_ids,
            mesh=mesh,
            show_frustum=not args.no_frustum,
            show_trajectory=not args.no_trajectory
        )
    
    print("\n生成统计图...")
    plot_camera_statistics(
        positions, camera_ids,
        save_path=args.save_stats
    )
    
    print("\n可视化完成!")


if __name__ == '__main__':
    main()

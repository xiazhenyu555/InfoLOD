"""
配置文件：定义全局常量和配置参数
"""
import torch

# 设备配置
DEVICE = torch.device("cuda")

# 内存管理配置
UPLOAD_MB_PER_FRAME = 50       # 每帧上传上限（MB）
VRAM_BUDGET_MB = 1500         # 显存预算（MB），根据目标设备显存调整
MIN_TTL_FRAMES = 0           # 块最少驻留帧数

# 空间分区配置
NEIGH_KIND = 6                # 桶邻域：6/18/26
DEFAULT_CELL_SIZE = (0.5, 0.5, 0.5)    # 默认块世界尺寸（米）
DEFAULT_BUCKET_STRIDE = 8     # 桶在"块网格"的步长
DEFAULT_PACK_DTYPE = torch.float32      # 打包精度

# 球面谐波常量
SH_C0 = 0.28209479177387814   # SH0基底常数

# 球面谐波渲染控制
MAX_SH_DEGREE = 3             # 最大支持的球谐阶数
DEFAULT_RENDER_SH_DEGREE = 0  # 默认渲染球谐阶数（0只使用DC分量，节省内存）

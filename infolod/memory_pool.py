"""
内存池管理模块：负责GPU内存的分配、上传和LRU缓存管理
"""
import torch
from collections import OrderedDict, defaultdict
from typing import Dict, Set, Optional, List, Tuple

from .config import DEVICE, MIN_TTL_FRAMES


class MemoryPool:
    """
    GPU内存池管理器
    
    管理GPU内存中的块数据，实现基于桶的LRU缓存策略
    """
    
    def __init__(self):
        self.resident = {}                         # chunk_id -> {"gpu": dict, "bytes": int, "born": int}
        self.uploading = {}                        # chunk_id -> {"stream": Stream, "gpu": dict, "bytes": int}
        self.bucket_lru = defaultdict(OrderedDict) # bucket_id -> OrderedDict(chunk_id -> None)
        self.frame_count = 0
        self.vram_usage_mb = 0.0
        self.transfer_stream = torch.cuda.Stream(priority=-1)
        
    def is_resident(self, chunk_id: int) -> bool:
        """检查块是否在GPU内存中"""
        return chunk_id in self.resident
    
    def is_uploading(self, chunk_id: int) -> bool:
        """检查块是否正在上传中"""
        return chunk_id in self.uploading
    
    def touch(self, chunk_id: int, bucket_id: int) -> None:
        """触摸块，将其移到LRU队列前端"""
        lru_queue = self.bucket_lru[bucket_id]
        if chunk_id in lru_queue:
            lru_queue.move_to_end(chunk_id, last=False)
    
    def add_resident(self, chunk_id: int, bucket_id: int, gpu_tensors: dict, size_bytes: int) -> None:
        """将块添加到常驻内存"""
        self.resident[chunk_id] = {
            "gpu": gpu_tensors,
            "bytes": size_bytes,
            "born": self.frame_count
        }
        
        # 更新LRU队列
        lru_queue = self.bucket_lru[bucket_id]
        lru_queue[chunk_id] = None
        lru_queue.move_to_end(chunk_id, last=False)
        
        # 更新内存使用量
        self.vram_usage_mb += size_bytes / (1024 * 1024)
    
    def start_upload(self, chunk_id: int, cpu_tensors: dict, target_bytes: int, render_sh_degree: int = 0) -> None:
        """
        开始异步上传块数据
        
        Args:
            chunk_id: 块ID
            cpu_tensors: CPU张量数据
            target_bytes: 目标字节数
            render_sh_degree: 渲染球谐阶数，控制上传哪些球谐系数
        """
        if self.is_resident(chunk_id) or self.is_uploading(chunk_id):
            return
        
        stream = self.transfer_stream
        gpu_tensors = {}
        
        need_slice = (render_sh_degree > 0)
        max_coeffs = (render_sh_degree + 1) ** 2 - 1 if need_slice else 0
        
        with torch.cuda.stream(stream):
            for key, tensor in cpu_tensors.items():
                if tensor is None:
                    gpu_tensors[key] = None
                    continue

                # 逻辑简化，减少 Python 分支判断开销
                target_tensor = tensor
                
                # 处理 features_rest 的特殊逻辑
                if key == "features_rest":
                    if render_sh_degree == 0:
                        gpu_tensors[key] = None
                        continue
                    elif tensor.shape[1] > max_coeffs:
                        # 切片操作在 CPU 上非常快（只是元数据视图），不会拷贝内存
                        # 真正的拷贝发生在 .to() 时，此时只会拷贝切片后的部分
                        target_tensor = tensor[:, :max_coeffs, :]
                
                # 【关键】non_blocking=True 必须配合 Pinned Memory (你的代码注释说已经是了)
                # 使用同一个流进行传输
                gpu_tensors[key] = target_tensor.to(device=DEVICE, non_blocking=True)

        self.uploading[chunk_id] = {
            "stream": stream,
            "gpu": gpu_tensors,
            "bytes": target_bytes
        }
    
    def promote_completed_uploads(self, bucket_mapping: Dict[int, int]) -> None:
        """将完成的上传任务提升为常驻内存"""
        completed_chunks = []
        
        for chunk_id, upload_info in self.uploading.items():
            if upload_info["stream"].query():  # 检查上传是否完成
                bucket_id = bucket_mapping[chunk_id]
                self.add_resident(
                    chunk_id, 
                    bucket_id, 
                    upload_info["gpu"], 
                    upload_info["bytes"]
                )
                completed_chunks.append(chunk_id)
        
        # 清理已完成的上传任务
        for chunk_id in completed_chunks:
            self.uploading.pop(chunk_id, None)
    
    def evict_from_buckets(self, bucket_ids: List[int], protected_chunks: Set[int], 
                       max_evict: int = 20) -> int:
        evicted_count = 0
        
        for bucket_id in bucket_ids:
            if evicted_count >= max_evict:
                break
                
            lru_queue = self.bucket_lru[bucket_id]
            
            # 直接遍历OrderedDict（从旧到新）
            to_evict = []
            for chunk_id in lru_queue:
                if chunk_id not in protected_chunks:
                    to_evict.append((chunk_id, bucket_id))
                    if len(to_evict) >= max_evict - evicted_count:
                        break
            
            # 批量驱逐
            for chunk_id, bid in to_evict:
                self._evict_chunk(chunk_id, bid)
                evicted_count += 1
        
        return evicted_count
    
    # def evict_from_buckets(self, bucket_ids: List[int], protected_chunks: Set[int]) -> bool:
    #     """从指定桶中驱逐块，返回是否成功驱逐"""
    #     for bucket_id in bucket_ids:
    #         lru_queue = self.bucket_lru[bucket_id]
            
    #         # 从最旧的块开始尝试驱逐
    #         for chunk_id in reversed(list(lru_queue.keys())):
    #             if chunk_id in protected_chunks:
    #                 continue
                
    #             # chunk_info = self.resident[chunk_id]
                
    #             # 检查TTL限制
    #             # if (self.frame_count - chunk_info["born"]) < MIN_TTL_FRAMES:
    #             #     continue
                
    #             self._evict_chunk(chunk_id, bucket_id)
    #             return True
        
    #     return False
    
    # def _evict_chunk(self, chunk_id: int, bucket_id: int) -> None:
    #     """驱逐单个块"""
    #     chunk_info = self.resident.pop(chunk_id)
    #     self.bucket_lru[bucket_id].pop(chunk_id, None)
    #     self.vram_usage_mb -= chunk_info["bytes"] / (1024 * 1024)
        
    #     # 释放GPU张量
    #     for tensor in chunk_info["gpu"].values():
    #         if tensor is not None:
    #             del tensor
    def _evict_chunk(self, chunk_id: int, bucket_id: int) -> None:
        chunk_info = self.resident.pop(chunk_id)
        self.bucket_lru[bucket_id].pop(chunk_id, None)
        self.vram_usage_mb -= chunk_info["bytes"] / (1024 * 1024)
        
        # 直接清空字典，让Python GC处理
        chunk_info["gpu"].clear()
        del chunk_info
        
        
    def next_frame(self) -> None:
        """推进到下一帧"""
        self.frame_count += 1
    
    def get_memory_usage_mb(self) -> float:
        """获取当前内存使用量（MB）"""
        # return torch.cuda.max_memory_allocated("cuda") / 1024 / 1024
        return torch.cuda.memory_allocated("cuda") / 1024 / 1024 * 3.  # 乘以3是为了更准确地反映实际使用情况
        # return self.vram_usage_mb
    
    def get_resident_chunks(self) -> Dict[int, dict]:
        """获取所有常驻块的数据"""
        return self.resident.copy()
    
    def clear_all_resident(self):
        """
        清除所有GPU常驻数据
        用于球谐阶数变化时强制重新上传数据
        """
        # 清除所有GPU张量
        for chunk_data in self.resident.values():
            gpu_tensors = chunk_data.get("gpu", {})
            for tensor in gpu_tensors.values():
                if torch.is_tensor(tensor):
                    del tensor
        
        # 清空数据结构
        self.resident.clear()
        self.uploading.clear()
        self.bucket_lru.clear()
        self.vram_usage_mb = 0.0
        
        # 强制GPU垃圾回收
        torch.cuda.empty_cache()
        
        print(f"已清除所有GPU常驻数据，释放 {self.vram_usage_mb:.1f}MB VRAM")


class ChunkScorer:
    """块评分器：用于预取决策"""
    
    @staticmethod
    def score_chunk(
        chunk_meta: dict, 
        camera_forward: Tuple[float, float, float], 
        camera_position: Tuple[float, float, float]
    ) -> float:
        """
        为块计算预取分数
        
        Args:
            chunk_meta: 块元数据
            camera_forward: 相机前向向量
            camera_position: 相机位置
        
        Returns:
            分数（越高越优先）
        """
        # 计算块中心
        aabb_min, aabb_max = chunk_meta["aabb"]
        center_x = (aabb_min[0] + aabb_max[0]) * 0.5
        center_y = (aabb_min[1] + aabb_max[1]) * 0.5
        center_z = (aabb_min[2] + aabb_max[2]) * 0.5
        
        # 相机到块中心的向量
        view_x = center_x - camera_position[0]
        view_y = center_y - camera_position[1]
        view_z = center_z - camera_position[2]
        
        # 距离
        distance = (view_x**2 + view_y**2 + view_z**2) ** 0.5 + 1e-6
        
        # 前向余弦相似度
        dot_product = (
            view_x * camera_forward[0] + 
            view_y * camera_forward[1] + 
            view_z * camera_forward[2]
        )
        forward_alignment = max(0.0, dot_product / distance)
        
        # 大小惩罚
        size_penalty = chunk_meta["bytes"] / (1024 * 1024)  # MB
        
        # 组合评分
        score = 0.6 * (1.0 / distance) + 0.3 * forward_alignment - 0.1 * size_penalty
        return score

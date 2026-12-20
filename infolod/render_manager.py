"""
渲染管理器：整合空间分区、内存管理和渲染循环
"""
import torch
import time
from typing import Dict, List, Tuple, Callable, Set

from .config import UPLOAD_MB_PER_FRAME, VRAM_BUDGET_MB, NEIGH_KIND, DEFAULT_RENDER_SH_DEGREE
from .memory_pool import MemoryPool, ChunkScorer
from .morton_utils import morton3_encode, morton3_decode, get_neighbor_buckets
from infolod.utils import (
    monitor_gpu_memory
)

class RenderManager:
    """
    渲染管理器
    
    整合了空间分区、内存管理和渲染循环的核心逻辑
    """
    
    def __init__(
        self,
        chunks_metadata: Dict[int, dict],
        cpu_tensor_data: Dict[int, dict],
        bucket_members: Dict[int, List[int]],
        bucket_stride: int = 8,
        render_sh_degree: int = None
    ):
        self.chunks_meta = chunks_metadata
        
        # Convert CPU tensors to pinned memory for faster GPU transfer
        print("Converting CPU tensors to pinned memory for faster upload...")
        self.cpu_tensors = self._convert_to_pinned_memory(cpu_tensor_data)
        
        self.bucket_members = bucket_members
        self.bucket_stride = bucket_stride
        self.render_sh_degree = render_sh_degree if render_sh_degree is not None else DEFAULT_RENDER_SH_DEGREE
        
        # 构建块ID到桶ID的映射
        self.chunk_to_bucket = {
            chunk_id: meta["bucket_id"] 
            for chunk_id, meta in chunks_metadata.items()
        }
        
        # 初始化内存池和评分器
        self.memory_pool = MemoryPool()
        self.chunk_scorer = ChunkScorer()
        
        print(f"RenderManager initialized: SH degree={self.render_sh_degree}, "
              f"Pinned memory enabled for {len(self.cpu_tensors)} chunks")
    
    def _convert_to_pinned_memory(self, cpu_tensor_data: Dict[int, dict]) -> Dict[int, dict]:
        """
        Convert CPU tensors to pinned memory for faster GPU transfer
        
        Args:
            cpu_tensor_data: Dictionary containing CPU tensor data for each chunk
            
        Returns:
            Dictionary with same structure but tensors converted to pinned memory
        """
        pinned_data = {}
        total_tensors = 0
        converted_tensors = 0
        
        for chunk_id, tensor_dict in cpu_tensor_data.items():
            pinned_dict = {}
            
            for key, tensor in tensor_dict.items():
                total_tensors += 1
                if isinstance(tensor, torch.Tensor):
                    if tensor.is_pinned():
                        pinned_dict[key] = tensor
                        converted_tensors += 1
                        continue

                    # Convert to pinned memory for faster CPU->GPU transfer
                    try:
                        pinned_tensor = tensor.pin_memory()
                        pinned_dict[key] = pinned_tensor
                        converted_tensors += 1
                    except Exception as e:
                        print(f"Warning: Failed to pin tensor {key} for chunk {chunk_id}: {e}")
                        pinned_dict[key] = tensor
                else:
                    # Keep non-tensor data as is
                    pinned_dict[key] = tensor
            
            pinned_data[chunk_id] = pinned_dict
        
        print(f"Pinned memory conversion: {converted_tensors}/{total_tensors} tensors successfully pinned")
        return pinned_data
    
    def set_render_sh_degree(self, sh_degree: int):
        """
        设置渲染球谐系数阶数
        
        Args:
            sh_degree: 球谐阶数 (0: 只使用DC分量, 1-3: 包含对应阶数的系数)
        """
        old_degree = self.render_sh_degree
        self.render_sh_degree = sh_degree
        print(f"RenderManager球谐阶数从 {old_degree} 更新为 {sh_degree}")
        
        # 当球谐阶数改变时，可能需要重新上传数据到GPU
        # 这里可以标记需要更新的块，下次frame_update时重新处理
        self._mark_sh_data_dirty()
        
    def frame_update(
        self,
        visible_chunk_ids: List[int],
        camera_forward: Tuple[float, float, float],
        camera_position: Tuple[float, float, float],
        world_to_grid_fn: Callable[[Tuple[float, float, float]], Tuple[int, int, int]]
    ) -> None:

        frame_start_time = time.time()
        
        # Step 0: 初始化帧
        step_start = time.time()
        self.memory_pool.next_frame()
        
        # 实时打印LRU内存状态
        resident_count = len(self.memory_pool.get_resident_chunks())
        uploading_count = len(self.memory_pool.uploading)
        memory_usage_mb = self.memory_pool.get_memory_usage_mb()
        print(f"[LRU内存] 常驻块数: {resident_count}, 上传中: {uploading_count}, 显存使用: {memory_usage_mb:.1f}MB/{VRAM_BUDGET_MB}MB")
        init_time = (time.time() - step_start) * 1000
        
        # A) 确定热桶集合（需要先确定，以便驱逐时保护热块）
        step_start = time.time()
        hot_buckets = self._determine_hot_buckets(
            visible_chunk_ids, camera_position, world_to_grid_fn
        )
        determine_hot_buckets_time = (time.time() - step_start) * 1000
        
        # B) ⭐ 先驱逐无用块，为新数据腾出空间
        step_start = time.time()
        self._evict_memory_if_needed(hot_buckets, visible_chunk_ids, camera_position)
        eviction_time = (time.time() - step_start) * 1000
        
        # 打印驱逐后的内存状态
        post_evict_count = len(self.memory_pool.get_resident_chunks())
        post_evict_memory_mb = self.memory_pool.get_memory_usage_mb()
        if post_evict_count != resident_count:
            print(f"[LRU驱逐] 驱逐后块数: {post_evict_count}, 显存: {post_evict_memory_mb:.1f}MB (驱逐了{resident_count - post_evict_count}个块)")
        
        # C) 处理可见块：常驻的进行touch，不常驻的发起上传
        step_start = time.time()
        self._handle_visible_chunks(visible_chunk_ids)
        handle_visible_time = (time.time() - step_start) * 1000
        
        # D) 在热桶中进行预取（可选，当前已禁用）
        step_start = time.time()
        self._prefetch_in_hot_buckets(
            hot_buckets, visible_chunk_ids, camera_forward, camera_position
        )
        prefetch_time = (time.time() - step_start) * 1000
        
        # E) 提升完成的上传任务
        step_start = time.time()
        self.memory_pool.promote_completed_uploads(self.chunk_to_bucket)
        promote_uploads_time = (time.time() - step_start) * 1000
        
        # 打印最终内存状态
        final_resident_count = len(self.memory_pool.get_resident_chunks())
        final_memory_mb = self.memory_pool.get_memory_usage_mb()
        print(f"[LRU最终] 常驻块数: {final_resident_count}, 显存: {final_memory_mb:.1f}MB")
        
        total_time = (time.time() - frame_start_time) * 1000
        
        # Print timing information in English
        print(f"[Frame Timing] Total: {total_time:.2f}ms | "
            f"Init: {init_time:.2f}ms | "
            f"Hot Buckets: {determine_hot_buckets_time:.2f}ms | "
            f"Eviction: {eviction_time:.2f}ms | "
            f"Handle Visible: {handle_visible_time:.2f}ms | "
            f"Prefetch: {prefetch_time:.2f}ms | "
            f"Promote: {promote_uploads_time:.2f}ms")
    
    # def frame_update(
    #     self,
    #     visible_chunk_ids: List[int],
    #     camera_forward: Tuple[float, float, float],
    #     camera_position: Tuple[float, float, float],
    #     world_to_grid_fn: Callable[[Tuple[float, float, float]], Tuple[int, int, int]]
    # ) -> None:
    #     """
    #     每帧更新：实现Prefix-Bucket LRU策略
        
    #     Args:
    #         visible_chunk_ids: 当前可见的块ID列表
    #         camera_forward: 相机前向向量
    #         camera_position: 相机位置
    #         world_to_grid_fn: 世界坐标到网格坐标的转换函数
    #     """
    #     frame_start_time = time.time()
        
    #     # # Step 0: Initialize frame
    #     step_start = time.time()
    #     self.memory_pool.next_frame()
        
    #     # 实时打印LRU内存状态
    #     resident_count = len(self.memory_pool.get_resident_chunks())
    #     uploading_count = len(self.memory_pool.uploading)
    #     memory_usage_mb = self.memory_pool.get_memory_usage_mb()
    #     print(f"[LRU内存] 常驻块数: {resident_count}, 上传中: {uploading_count}, 显存使用: {memory_usage_mb:.1f}MB/{VRAM_BUDGET_MB}MB")
    #     init_time = (time.time() - step_start) * 1000
        
    #     # A) 处理可见块：常驻的进行touch，不常驻的发起上传
    #     step_start = time.time()
    #     self._handle_visible_chunks(visible_chunk_ids)
    #     handle_visible_time = (time.time() - step_start) * 1000
        
    #     # B) 确定热桶集合
    #     step_start = time.time()
    #     hot_buckets = self._determine_hot_buckets(
    #         visible_chunk_ids, camera_position, world_to_grid_fn
    #     )
    #     determine_hot_buckets_time = (time.time() - step_start) * 1000
        
    #     # C) 在热桶中进行预取
    #     step_start = time.time()
    #     self._prefetch_in_hot_buckets(
    #         hot_buckets, visible_chunk_ids, camera_forward, camera_position
    #     )
    #     prefetch_time = (time.time() - step_start) * 1000
    #     # self._evict_memory_if_needed(hot_buckets, visible_chunk_ids, camera_position) #  FIXME 是不是先删除再上传
    #     # monitor_gpu_memory("after evict_memory_if_needed ")
    #     # D) 提升完成的上传任务
    #     step_start = time.time()
    #     self.memory_pool.promote_completed_uploads(self.chunk_to_bucket)
    #     promote_uploads_time = (time.time() - step_start) * 1000
        
    #     # E) 内存驱逐：优先驱逐冷桶，然后是热桶
    #     step_start = time.time()
    #     self._evict_memory_if_needed(hot_buckets, visible_chunk_ids, camera_position)
    #     eviction_time = (time.time() - step_start) * 1000
        
    #     total_time = (time.time() - frame_start_time) * 1000
        
    #     # Print timing information in English
    #     print(f"[Frame Timing] Total: {total_time:.2f}ms | "
    #           f"Init: {init_time:.2f}ms | "
    #           f"Handle Visible: {handle_visible_time:.2f}ms | "
    #           f"Hot Buckets: {determine_hot_buckets_time:.2f}ms | "
    #           f"Prefetch: {prefetch_time:.2f}ms | "
    #           f"Promote: {promote_uploads_time:.2f}ms | "
    #           f"Eviction: {eviction_time:.2f}ms")
        
    #     # 打印驱逐后的内存状态
    #     # final_resident_count = len(self.memory_pool.get_resident_chunks())
    #     # final_memory_usage_mb = self.memory_pool.get_memory_usage_mb()
    #     # if final_resident_count != resident_count:
    #     #     print(f"[LRU驱逐] 驱逐后块数: {final_resident_count}, 显存: {final_memory_usage_mb:.1f}MB (驱逐了{resident_count - final_resident_count}个块)")
    def _handle_visible_chunks(self, visible_chunk_ids: List[int]) -> None:
        handle_start = time.time()
        
        # Step 1: 批量分类
        step1_start = time.time()
        resident_chunks = []
        missing_chunks = []
        
        for chunk_id in visible_chunk_ids:
            if self.memory_pool.is_resident(chunk_id):
                resident_chunks.append(chunk_id)
            else:
                missing_chunks.append(chunk_id)
        
        step1_time = (time.time() - step1_start) * 1000
        
        # Step 2: 批量touch
        step2_start = time.time()
        if resident_chunks:
            self._batch_touch_chunks(resident_chunks)
        step2_time = (time.time() - step2_start) * 1000
        
        # Step 3: 批量上传
        step3_start = time.time()
        if missing_chunks:
            self._batch_upload_chunks(missing_chunks)
        step3_time = (time.time() - step3_start) * 1000
        
        total_time = (time.time() - handle_start) * 1000
        
        if missing_chunks:
            print(f"[Handle Visible] Total: {total_time:.2f}ms | "
                f"Classify: {step1_time:.2f}ms | "
                f"Touch {len(resident_chunks)}: {step2_time:.2f}ms | "
                f"Upload {len(missing_chunks)}: {step3_time:.2f}ms")

    def _batch_touch_chunks(self, chunk_ids: List[int]) -> None:
        for chunk_id in chunk_ids:
            bucket_id = self.chunk_to_bucket[chunk_id]
            self.memory_pool.touch(chunk_id, bucket_id)

    def _batch_upload_chunks(self, chunk_ids: List[int]) -> None:
        for chunk_id in chunk_ids:
            self._start_chunk_upload(chunk_id)
        
           
    def _handle_visible_chunks(self, visible_chunk_ids: List[int]) -> None:
        """处理可见块"""
        touch_count = 0
        upload_count = 0
        upload_start_time = time.time()
        
        for chunk_id in visible_chunk_ids:
            if self.memory_pool.is_resident(chunk_id):
                bucket_id = self.chunk_to_bucket[chunk_id]
                self.memory_pool.touch(chunk_id, bucket_id)
                touch_count += 1
            else:
                self._start_chunk_upload(chunk_id)
                upload_count += 1
        
        if upload_count > 0:
            upload_time = (time.time() - upload_start_time) * 1000
            print(f"[Upload Timing] Started {upload_count} uploads in {upload_time:.2f}ms "
                  f"(avg: {upload_time/upload_count:.2f}ms per chunk)")
            print(f"[LRU操作] 可见块处理: Touch {touch_count}个, 启动上传 {upload_count}个")
    
    def _start_chunk_upload(self, chunk_id: int) -> None:
        """
        开始块的异步上传
        
        Note: CPU tensors are pre-converted to pinned memory in __init__ 
        for faster GPU transfer via DMA without going through pageable memory
        """
        if chunk_id not in self.cpu_tensors:
            return
        
        # CPU data is already in pinned memory for faster upload
        cpu_data = self.cpu_tensors[chunk_id]
        target_bytes = self.chunks_meta[chunk_id]["bytes"]
        
        # 传递当前的球谐渲染阶数给内存池
        self.memory_pool.start_upload(chunk_id, cpu_data, target_bytes, self.render_sh_degree)
    
    def _determine_hot_buckets(
        self,
        visible_chunk_ids: List[int],
        camera_position: Tuple[float, float, float],
        world_to_grid_fn: Callable[[Tuple[float, float, float]], Tuple[int, int, int]]
    ) -> Set[int]:
        """确定热桶集合"""
        # 相机所在桶及其邻居
        gx, gy, gz = world_to_grid_fn(camera_position)
        bx, by, bz = gx // self.bucket_stride, gy // self.bucket_stride, gz // self.bucket_stride
        camera_bucket_id = morton3_encode(bx, by, bz)
        
        hot_buckets = get_neighbor_buckets(camera_bucket_id, kind=NEIGH_KIND)
        
        # 添加可见块所在的桶
        for chunk_id in visible_chunk_ids:
            if chunk_id in self.chunk_to_bucket:
                hot_buckets.add(self.chunk_to_bucket[chunk_id])
        
        return hot_buckets
    
    def _prefetch_in_hot_buckets(
        self,
        hot_buckets: Set[int],
        visible_chunk_ids: List[int],
        camera_forward: Tuple[float, float, float],
        camera_position: Tuple[float, float, float]
    ) -> None:
        
        ENABLE_PREFETCH = False  # 设为False禁用预取
    
        if not ENABLE_PREFETCH:
            return
        """在热桶中进行预取"""
        # 收集热桶中的候选块
        hot_candidates = []
        protected_chunks = set(visible_chunk_ids) | set(self.memory_pool.uploading.keys())
        
        for bucket_id in hot_buckets:
            for chunk_id in self.bucket_members.get(bucket_id, []):
                if chunk_id not in protected_chunks:
                    hot_candidates.append(chunk_id)
        
        # 按评分排序候选块
        hot_candidates.sort(
            key=lambda cid: -self.chunk_scorer.score_chunk(
                self.chunks_meta[cid], camera_forward, camera_position
            )
        )
        
        # 根据带宽预算进行预取
        remaining_budget_mb = UPLOAD_MB_PER_FRAME
        for chunk_id in hot_candidates:
            chunk_size_mb = self.chunks_meta[chunk_id]["bytes"] / (1024 * 1024)
            
            if chunk_size_mb <= remaining_budget_mb:
                self._start_chunk_upload(chunk_id)
                remaining_budget_mb -= chunk_size_mb
            
            if remaining_budget_mb <= 0:
                break
    
    def _evict_memory_if_needed(
        self,
        hot_buckets: Set[int],
        visible_chunk_ids: List[int],
        camera_position: Tuple[float, float, float]
    ) -> None:
        """如果需要，进行内存驱逐"""
        evict_start_time = time.time()
        
        if self.memory_pool.get_memory_usage_mb() <= VRAM_BUDGET_MB: # 因为会有上传 所以得留有阈值
            return
        
        # Step 1: 准备保护集合
        step1_start = time.time()
        protected_chunks = set(visible_chunk_ids) | set(self.memory_pool.uploading.keys())
        step1_time = (time.time() - step1_start) * 1000
        
        # Step 2: 计算相机在桶坐标系中的位置
        step2_start = time.time()
        gx, gy, gz = self._get_camera_grid_position(camera_position)
        bx, by, bz = gx // self.bucket_stride, gy // self.bucket_stride, gz // self.bucket_stride
        camera_bucket_pos = torch.tensor([bx, by, bz], dtype=torch.float32)
        step2_time = (time.time() - step2_start) * 1000
        
        # Step 3: 分离冷桶和热桶
        step3_start = time.time()
        all_buckets = set(self.bucket_members.keys())
        cold_buckets = list(all_buckets - hot_buckets)
        hot_bucket_list = list(hot_buckets)
        step3_time = (time.time() - step3_start) * 1000
        
        # Step 4: 按距离排序（远的优先驱逐）
        step4_start = time.time()
        cold_buckets.sort(
            key=lambda bid: -self._calculate_bucket_distance(bid, camera_bucket_pos)
        )
        hot_bucket_list.sort(
            key=lambda bid: -self._calculate_bucket_distance(bid, camera_bucket_pos)
        )
        step4_time = (time.time() - step4_start) * 1000
        
        # Step 5: 执行驱逐循环
        step5_start = time.time()
        evict_count = 0
        cold_evict_count = 0
        hot_evict_count = 0
        
        initial_memory_mb = self.memory_pool.get_memory_usage_mb()
        
        while self.memory_pool.get_memory_usage_mb() > VRAM_BUDGET_MB:
            evicted = self.memory_pool.evict_from_buckets(cold_buckets, protected_chunks)
            if evicted:
                evict_count += 1
                cold_evict_count += 1
            else:
                evicted = self.memory_pool.evict_from_buckets(hot_bucket_list, protected_chunks)
                if evicted:
                    evict_count += 1
                    hot_evict_count += 1
                else:
                    break  # 无法进一步驱逐
        
        step5_time = (time.time() - step5_start) * 1000
        
        # Step 6: 强制显存清理
        step6_start = time.time()
        step6_time = (time.time() - step6_start) * 1000
        
        final_memory_mb = self.memory_pool.get_memory_usage_mb()
        freed_memory_mb = initial_memory_mb - final_memory_mb
        total_evict_time = (time.time() - evict_start_time) * 1000
        
        # 打印详细的驱逐统计
        if evict_count > 0:
            print(f"[Eviction Timing] Total: {total_evict_time:.2f}ms | "
                  f"Protected: {step1_time:.2f}ms | Camera: {step2_time:.2f}ms | "
                  f"Separate: {step3_time:.2f}ms | Sort: {step4_time:.2f}ms | "
                  f"Evict: {step5_time:.2f}ms | Cleanup: {step6_time:.2f}ms")
            print(f"[Eviction Stats] Evicted {evict_count} chunks (Cold: {cold_evict_count}, Hot: {hot_evict_count}) | "
                  f"Freed {freed_memory_mb:.1f}MB | {initial_memory_mb:.1f}MB -> {final_memory_mb:.1f}MB")
    
    def _get_camera_grid_position(self, camera_position: Tuple[float, float, float]) -> Tuple[int, int, int]:
        """获取相机的网格位置（简化版本，实际应使用world_to_grid_fn）"""
        # 这里需要根据实际的网格参数计算
        # 暂时返回简化版本
        return 0, 0, 0
    
    def _calculate_bucket_distance(self, bucket_id: int, camera_bucket_pos: torch.Tensor) -> float:
        """计算桶到相机的距离"""
        bx, by, bz = morton3_decode(bucket_id)
        bucket_pos = torch.tensor([bx, by, bz], dtype=torch.float32)
        distance = torch.linalg.norm(bucket_pos - camera_bucket_pos)
        return float(distance)
    
    def _mark_sh_data_dirty(self):
        """
        标记球谐数据为脏数据，需要重新上传
        当球谐阶数发生变化时调用
        """
        # 简单实现：清除所有resident数据，强制重新上传
        # 更复杂的实现可以只标记features_rest相关的数据
        self.memory_pool.clear_all_resident()
        print("球谐阶数变化，已清除所有GPU数据，将在下次渲染时重新上传")
    
    def get_resident_gpu_data(self) -> Dict[int, dict]:
        """获取当前在GPU中的所有块数据"""
        # print("get_memory_usage_mb:", self.memory_pool.get_memory_usage_mb())
        return self.memory_pool.get_resident_chunks()

    def wait_for_chunks_ready(self, chunk_ids: List[int], timeout_s: float = None) -> bool:
        """
        等待指定 chunks 上传完成并转为 resident。

        Returns:
            bool: True 表示目标 chunks 都已就绪；False 表示仍有部分 chunk 未上传
            或等待超时，此时调用方可以选择继续渲染当前已就绪的数据。
        """
        if not chunk_ids:
            return True

        target_ids = set(chunk_ids)
        start_time = time.time()
        wait_rounds = 0

        while True:
            resident_ids = set(self.memory_pool.get_resident_chunks().keys())
            missing_ids = target_ids - resident_ids
            if not missing_ids:
                if wait_rounds > 0:
                    print(f"[LowVRAM Safe] all {len(target_ids)} chunks ready after {wait_rounds} wait rounds")
                return True

            uploading_ids = set(self.memory_pool.uploading.keys()) & missing_ids
            if not uploading_ids:
                print(
                    f"[LowVRAM Safe] {len(missing_ids)} chunks are still missing and not uploading; "
                    "render will proceed with currently resident chunks"
                )
                return False

            wait_rounds += 1
            print(f"[LowVRAM Safe] waiting for {len(uploading_ids)} chunks to finish upload")
            for chunk_id in uploading_ids:
                upload_info = self.memory_pool.uploading.get(chunk_id)
                if upload_info is not None:
                    upload_info["stream"].synchronize()

            self.memory_pool.promote_completed_uploads(self.chunk_to_bucket)

            if timeout_s is not None and (time.time() - start_time) > timeout_s:
                resident_ids = set(self.memory_pool.get_resident_chunks().keys())
                still_missing = len(target_ids - resident_ids)
                print(f"[LowVRAM Safe] timeout after {timeout_s:.2f}s, {still_missing} chunks still missing")
                return False
    
    def get_memory_stats(self) -> Dict[str, float]:
        """获取内存使用统计"""
        return {
            "vram_usage_mb": self.memory_pool.get_memory_usage_mb(),
            "vram_budget_mb": VRAM_BUDGET_MB,
            "usage_ratio": self.memory_pool.get_memory_usage_mb() / VRAM_BUDGET_MB
        }

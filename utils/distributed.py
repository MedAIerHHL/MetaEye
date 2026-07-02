"""
分布式训练工具模块

此模块提供与旧代码兼容的分布式训练API，底层使用 Hugging Face Accelerate 库。
新代码建议直接使用 utils/accelerator.py 中的 AcceleratorManager。

This module provides backward-compatible distributed training APIs.
New code should use AcceleratorManager from utils/accelerator.py directly.
"""
import logging
from typing import Optional, List, Tuple, Dict
from functools import wraps

import torch
import torch.nn as nn

# 从新的 accelerator 模块导入
from .accelerator import (
    AcceleratorManager,
    is_main_process,
    is_local_main_process,
    get_rank,
    get_local_rank,
    get_world_size,
    synchronize,
    only_main_process,
    setup_accelerator,
    is_accelerate_available,
    setup_distributed_environment,
    cleanup_distributed,
)

logger = logging.getLogger(__name__)

# 重新导出核心函数
__all__ = [
    'setup_distributed_environment',
    'cleanup_distributed',
    'get_rank',
    'get_local_rank',
    'get_world_size',
    'is_main_process',
    'is_local_main_process',
    'only_main_process',
    'synchronize',
    'setup_accelerator',
    'AcceleratorManager',
    # Legacy functions
    'reduce_tensor',
    'all_gather_tensor',
    'broadcast_tensor',
    'all_reduce_dict',
]


def reduce_tensor(tensor: torch.Tensor, average: bool = True) -> torch.Tensor:
    """
    规约张量值到所有进程
    
    Args:
        tensor: 输入张量
        average: 是否对结果取平均值
    
    Returns:
        规约后的张量
    """
    manager = AcceleratorManager.get_instance()
    if not manager.is_initialized or manager.num_processes < 2:
        return tensor
    
    reduction = 'mean' if average else 'sum'
    return manager.reduce(tensor, reduction=reduction)


def all_gather_tensor(tensor: torch.Tensor) -> List[torch.Tensor]:
    """
    收集所有进程的张量值
    
    Args:
        tensor: 当前进程的张量
    
    Returns:
        所有进程的张量列表
    """
    manager = AcceleratorManager.get_instance()
    if not manager.is_initialized or manager.num_processes < 2:
        return [tensor]
    
    gathered = manager.gather(tensor)
    # accelerate.gather 返回拼接后的张量，需要按进程数拆分
    if gathered.dim() > 0:
        return list(gathered.chunk(manager.num_processes, dim=0))
    return [gathered]


def broadcast_tensor(tensor: torch.Tensor, src: int = 0) -> torch.Tensor:
    """
    从源进程广播张量到所有进程
    
    注意: Accelerate 没有直接的 broadcast API，此函数使用 gather 模拟
    对于大多数用途，建议使用 accelerator.reduce 或 accelerator.gather
    
    Args:
        tensor: 要广播的张量
        src: 源进程的rank
    
    Returns:
        广播后的张量
    """
    manager = AcceleratorManager.get_instance()
    if not manager.is_initialized or manager.num_processes < 2:
        return tensor
    
    # 使用 gather 然后选择 src 进程的结果
    gathered = all_gather_tensor(tensor)
    return gathered[src].clone()


def all_reduce_dict(input_dict: Dict[str, torch.Tensor], average: bool = True) -> Dict[str, torch.Tensor]:
    """
    对字典中的所有张量进行规约
    
    Args:
        input_dict: 包含张量的字典
        average: 是否对结果取平均值
        
    Returns:
        规约后的字典
    """
    manager = AcceleratorManager.get_instance()
    if not manager.is_initialized or manager.num_processes < 2:
        return input_dict
    
    reduced_dict = {}
    for k, v in input_dict.items():
        reduced_dict[k] = reduce_tensor(v.clone(), average=average)
    
    return reduced_dict


# ============================================================================
# 旧版 API 兼容性（不推荐在新代码中使用）
# Legacy API for backward compatibility (not recommended for new code)
# ============================================================================

def wrap_distributed_model(
    model: nn.Module,
    device_ids: Optional[List[int]] = None,
    find_unused_parameters: bool = False
) -> nn.Module:
    """
    [DEPRECATED] 将模型包装为分布式模型
    
    注意: 使用 Accelerate 时，不需要手动包装模型。
    请使用 accelerator.prepare(model) 代替。
    
    此函数保留用于向后兼容，但会记录警告。
    """
    logger.warning(
        "wrap_distributed_model is deprecated when using Accelerate. "
        "Please use accelerator.prepare(model) instead."
    )
    return model


def create_distributed_sampler(
    dataset: torch.utils.data.Dataset,
    num_replicas: Optional[int] = None,
    rank: Optional[int] = None,
    shuffle: bool = True,
    seed: int = 0
) -> Optional[torch.utils.data.distributed.DistributedSampler]:
    """
    [DEPRECATED] 创建分布式数据采样器
    
    注意: 使用 Accelerate 时，不需要手动创建 DistributedSampler。
    请使用 accelerator.prepare(dataloader) 代替。
    
    此函数保留用于向后兼容，但会记录警告。
    """
    logger.warning(
        "create_distributed_sampler is deprecated when using Accelerate. "
        "Please use accelerator.prepare(dataloader) instead."
    )
    return None


def convert_sync_batchnorm(model: nn.Module) -> nn.Module:
    """
    将模型中的BatchNorm层转换为SyncBatchNorm层
    
    注意: Accelerate 通过 accelerator.prepare() 自动处理 SyncBatchNorm
    
    Args:
        model: 要转换的模型
        
    Returns:
        转换后的模型
    """
    manager = AcceleratorManager.get_instance()
    if not manager.is_initialized or manager.num_processes < 2:
        return model
    
    return nn.SyncBatchNorm.convert_sync_batchnorm(model)


class DistributedWrapper:
    """
    [DEPRECATED] 分布式训练的上下文管理器
    
    注意: 使用 Accelerate 时，建议直接使用 AcceleratorManager。
    
    使用示例 (新代码):
    ```python
    from utils.accelerator import setup_accelerator
    
    accelerator = setup_accelerator(mixed_precision='fp16')
    model, optimizer, dataloader = accelerator.prepare(model, optimizer, dataloader)
    ```
    """
    
    def __init__(
        self,
        rank: int = -1,
        world_size: int = -1,
        backend: str = "nccl",
        init_method: str = "env://"
    ):
        logger.warning(
            "DistributedWrapper is deprecated. "
            "Please use AcceleratorManager or setup_accelerator() instead."
        )
        self.rank = rank
        self.world_size = world_size
        self.backend = backend
        self.init_method = init_method
        self.local_rank = None
        self._manager = AcceleratorManager.get_instance()
        
    def __enter__(self) -> Tuple[int, int, int]:
        if not self._manager.is_initialized:
            self._manager.initialize(mixed_precision='no')
        
        self.rank = self._manager.process_index
        self.local_rank = self._manager.local_process_index
        self.world_size = self._manager.num_processes
        return self.rank, self.local_rank, self.world_size
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        cleanup_distributed()


if __name__ == "__main__":
    # 简单测试分布式功能
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--local_rank", type=int, default=-1,
                        help="Local rank passed from distributed launcher")
    args = parser.parse_args()
    
    # 设置日志
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # 使用新的 Accelerate API
    accelerator = setup_accelerator()
    
    # 创建一个简单模型
    model = nn.Linear(10, 10)
    model = model.to(accelerator.device)
    
    # 准备模型
    model = accelerator.prepare(model)
    
    # 测试数据
    tensor = torch.randn(5, 10).to(accelerator.device)
    
    # 前向传播
    output = model(tensor)
    
    # 输出每个进程的结果
    rank = get_rank()
    logger.info(f"Rank {rank}: output sum = {output.sum().item()}")
    
    # 规约结果
    reduced = reduce_tensor(output.sum().reshape(1))
    
    # 检查所有进程得到相同结果
    logger.info(f"Rank {rank}: reduced sum = {reduced.item()}")
    
    # 同步所有进程
    synchronize()
    
    logger.info(f"Rank {rank}: Test completed successfully")
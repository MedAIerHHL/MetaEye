"""
Accelerate 封装模块
基于 Hugging Face Accelerate 库的分布式训练管理

This module provides a singleton-pattern wrapper around Hugging Face's Accelerator
for simplified distributed training management.
"""
import os
import logging
from typing import Optional, Tuple, Any, List, Dict, Union
from functools import wraps

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

try:
    from accelerate import Accelerator
    from accelerate.utils import set_seed
    ACCELERATE_AVAILABLE = True
except ImportError:
    ACCELERATE_AVAILABLE = False
    Accelerator = None
    set_seed = None

logger = logging.getLogger(__name__)


class AcceleratorManager:
    """
    Accelerator 单例管理器
    
    用于管理 Hugging Face Accelerate 的初始化和使用。
    提供统一的接口用于分布式训练。
    
    Usage:
        # Initialize once at the beginning
        manager = AcceleratorManager.get_instance()
        manager.initialize(mixed_precision='fp16')
        
        # Access accelerator
        accelerator = manager.accelerator
        
        # Prepare model, optimizer, dataloader
        model, optimizer, dataloader = accelerator.prepare(model, optimizer, dataloader)
    """
    
    _instance = None
    _initialized = False
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance
    
    @classmethod
    def get_instance(cls) -> 'AcceleratorManager':
        """获取单例实例"""
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance
    
    @classmethod
    def reset(cls):
        """重置单例（主要用于测试）"""
        cls._instance = None
        cls._initialized = False
    
    def __init__(self):
        if not hasattr(self, '_accelerator'):
            self._accelerator: Optional[Accelerator] = None
    
    def initialize(
        self,
        mixed_precision: str = 'no',
        gradient_accumulation_steps: int = 1,
        log_with: Optional[str] = None,
        project_dir: Optional[str] = None,
        cpu: bool = False,
        **kwargs
    ) -> 'Accelerator':
        """
        初始化 Accelerator
        
        Args:
            mixed_precision: 混合精度训练类型 ('no', 'fp16', 'bf16')
            gradient_accumulation_steps: 梯度累积步数
            log_with: 日志记录工具 ('tensorboard', 'wandb', etc.)
            project_dir: 项目目录（用于日志）
            cpu: 是否强制使用 CPU
            **kwargs: 其他 Accelerator 参数
            
        Returns:
            Accelerator: 初始化后的 Accelerator 实例
        """
        if not ACCELERATE_AVAILABLE:
            raise ImportError(
                "Accelerate is not installed. Please install it with: "
                "pip install accelerate"
            )
        
        if AcceleratorManager._initialized and self._accelerator is not None:
            logger.warning("AcceleratorManager already initialized. Returning existing instance.")
            return self._accelerator
        
        self._accelerator = Accelerator(
            mixed_precision=mixed_precision,
            gradient_accumulation_steps=gradient_accumulation_steps,
            log_with=log_with,
            project_dir=project_dir,
            cpu=cpu,
            **kwargs
        )
        
        AcceleratorManager._initialized = True
        
        logger.info(f"Accelerator initialized successfully:")
        logger.info(f"  - Device: {self._accelerator.device}")
        logger.info(f"  - Distributed type: {self._accelerator.distributed_type}")
        logger.info(f"  - Mixed precision: {mixed_precision}")
        logger.info(f"  - Num processes: {self._accelerator.num_processes}")
        logger.info(f"  - Process index: {self._accelerator.process_index}")
        logger.info(f"  - Is main process: {self._accelerator.is_main_process}")
        
        return self._accelerator
    
    @property
    def accelerator(self) -> Optional[Accelerator]:
        """获取 Accelerator 实例"""
        return self._accelerator
    
    @property
    def is_initialized(self) -> bool:
        """检查是否已初始化"""
        return AcceleratorManager._initialized and self._accelerator is not None
    
    @property
    def device(self) -> torch.device:
        """获取当前设备"""
        if self._accelerator is not None:
            return self._accelerator.device
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    @property
    def is_main_process(self) -> bool:
        """是否为主进程"""
        if self._accelerator is not None:
            return self._accelerator.is_main_process
        return True
    
    @property
    def is_local_main_process(self) -> bool:
        """是否为本地主进程"""
        if self._accelerator is not None:
            return self._accelerator.is_local_main_process
        return True
    
    @property
    def num_processes(self) -> int:
        """进程总数"""
        if self._accelerator is not None:
            return self._accelerator.num_processes
        return 1
    
    @property
    def process_index(self) -> int:
        """当前进程索引（全局 rank）"""
        if self._accelerator is not None:
            return self._accelerator.process_index
        return 0
    
    @property
    def local_process_index(self) -> int:
        """本地进程索引（local rank）"""
        if self._accelerator is not None:
            return self._accelerator.local_process_index
        return 0
    
    def prepare(self, *args) -> Tuple[Any, ...]:
        """
        准备模型、优化器、数据加载器等
        
        Args:
            *args: 需要准备的对象（模型、优化器、数据加载器等）
            
        Returns:
            准备好的对象元组
        """
        if self._accelerator is None:
            logger.warning("Accelerator not initialized. Returning objects as-is.")
            return args if len(args) > 1 else args[0]
        return self._accelerator.prepare(*args)
    
    def backward(self, loss: torch.Tensor):
        """反向传播"""
        if self._accelerator is not None:
            self._accelerator.backward(loss)
        else:
            loss.backward()
    
    def wait_for_everyone(self):
        """同步所有进程"""
        if self._accelerator is not None:
            self._accelerator.wait_for_everyone()
    
    def gather(self, tensor: torch.Tensor) -> torch.Tensor:
        """收集所有进程的张量"""
        if self._accelerator is not None:
            return self._accelerator.gather(tensor)
        return tensor
    
    def reduce(self, tensor: torch.Tensor, reduction: str = 'mean') -> torch.Tensor:
        """规约张量"""
        if self._accelerator is not None:
            return self._accelerator.reduce(tensor, reduction=reduction)
        return tensor
    
    def unwrap_model(self, model: nn.Module) -> nn.Module:
        """解包分布式模型"""
        if self._accelerator is not None:
            return self._accelerator.unwrap_model(model)
        return model
    
    def save_state(self, output_dir: str):
        """保存训练状态"""
        if self._accelerator is not None:
            self._accelerator.save_state(output_dir)
    
    def load_state(self, input_dir: str):
        """加载训练状态"""
        if self._accelerator is not None:
            self._accelerator.load_state(input_dir)
    
    def save(self, obj: Any, f: str):
        """只在主进程保存对象"""
        if self._accelerator is not None:
            self._accelerator.save(obj, f)
        elif self.is_main_process:
            torch.save(obj, f)
    
    def print(self, *args, **kwargs):
        """只在主进程打印"""
        if self._accelerator is not None:
            self._accelerator.print(*args, **kwargs)
        elif self.is_main_process:
            print(*args, **kwargs)
    
    def free_memory(self):
        """释放内存"""
        if self._accelerator is not None:
            self._accelerator.free_memory()
        torch.cuda.empty_cache()


# ============================================================================
# 便捷函数 (Convenience Functions)
# ============================================================================

def get_accelerator() -> Optional[Accelerator]:
    """获取全局 Accelerator 实例"""
    manager = AcceleratorManager.get_instance()
    return manager.accelerator


def is_accelerate_available() -> bool:
    """检查 accelerate 是否可用"""
    return ACCELERATE_AVAILABLE


def is_main_process() -> bool:
    """
    判断当前进程是否为主进程
    
    兼容旧版本代码的便捷函数
    """
    manager = AcceleratorManager.get_instance()
    return manager.is_main_process


def is_local_main_process() -> bool:
    """判断当前进程是否为本地主进程"""
    manager = AcceleratorManager.get_instance()
    return manager.is_local_main_process


def get_rank() -> int:
    """获取当前进程的 rank（全局索引）"""
    manager = AcceleratorManager.get_instance()
    return manager.process_index


def get_local_rank() -> int:
    """获取当前进程的 local rank"""
    manager = AcceleratorManager.get_instance()
    return manager.local_process_index


def get_world_size() -> int:
    """获取总进程数"""
    manager = AcceleratorManager.get_instance()
    return manager.num_processes


def synchronize():
    """同步所有进程"""
    manager = AcceleratorManager.get_instance()
    manager.wait_for_everyone()


def only_main_process(func):
    """
    装饰器：只在主进程执行函数
    
    用法:
        @only_main_process
        def save_checkpoint():
            ...
    """
    @wraps(func)
    def wrapper(*args, **kwargs):
        if is_main_process():
            return func(*args, **kwargs)
        return None
    return wrapper


def setup_accelerator(
    mixed_precision: str = 'no',
    gradient_accumulation_steps: int = 1,
    log_with: Optional[str] = None,
    project_dir: Optional[str] = None,
    seed: Optional[int] = None,
    **kwargs
) -> Accelerator:
    """
    设置并初始化 Accelerator
    
    这是初始化分布式训练环境的主要入口点。
    
    Args:
        mixed_precision: 混合精度 ('no', 'fp16', 'bf16')
        gradient_accumulation_steps: 梯度累积步数
        log_with: 日志工具
        project_dir: 项目目录
        seed: 随机种子（如果提供，将设置全局种子）
        **kwargs: 其他 Accelerator 参数
        
    Returns:
        Accelerator: 初始化后的 Accelerator
        
    Example:
        accelerator = setup_accelerator(
            mixed_precision='fp16',
            gradient_accumulation_steps=2
        )
        
        model, optimizer, train_dataloader = accelerator.prepare(
            model, optimizer, train_dataloader
        )
    """
    if not ACCELERATE_AVAILABLE:
        raise ImportError(
            "Accelerate library is not installed. "
            "Please install it with: pip install accelerate"
        )
    
    # 设置随机种子
    if seed is not None:
        set_seed(seed)
    
    # 初始化 AcceleratorManager
    manager = AcceleratorManager.get_instance()
    accelerator = manager.initialize(
        mixed_precision=mixed_precision,
        gradient_accumulation_steps=gradient_accumulation_steps,
        log_with=log_with,
        project_dir=project_dir,
        **kwargs
    )
    
    return accelerator


# ============================================================================
# 兼容性别名 (Backward Compatibility Aliases)
# ============================================================================

# 保持与旧版 distributed.py 的 API 兼容
def setup_distributed_environment(
    rank: int = -1,
    world_size: int = -1,
    backend: str = "nccl",
    init_method: str = "env://",
    distributed_enabled: bool = False
) -> Tuple[int, int, int]:
    """
    兼容旧版本的分布式初始化函数
    
    注意: 使用 accelerate 时，此函数会使用 AcceleratorManager 初始化
    并返回相应的 rank/world_size 信息。
    
    Returns:
        rank, local_rank, world_size
    """
    manager = AcceleratorManager.get_instance()
    
    if not manager.is_initialized:
        # 如果未初始化，则初始化（不带混合精度）
        manager.initialize(mixed_precision='no')
    
    return (
        manager.process_index,
        manager.local_process_index,
        manager.num_processes
    )


def cleanup_distributed():
    """清理分布式环境（accelerate 自动处理，保留此函数用于兼容性）"""
    manager = AcceleratorManager.get_instance()
    if manager.is_initialized:
        manager.free_memory()
    logger.info("Distributed environment cleanup completed (managed by accelerate)")

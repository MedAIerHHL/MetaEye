"""
模型定义模块初始化文件
提供模型注册和工厂函数，支持动态模型加载
"""

import importlib
import os
from pathlib import Path
import logging
from typing import Dict, Type, Any, Optional, Callable
import torch
import torch.nn as nn

logger = logging.getLogger(__name__)

# 模型注册表
MODELS: Dict[str, Type[nn.Module]] = {}

def register_model(name: str) -> Callable:
    """
    模型注册装饰器
    
    Args:
        name: 模型名称
        
    Returns:
        装饰器函数
    """
    def register_model_cls(cls):
        if name in MODELS:
            logger.warning(f"Model {name} already registered, overriding...")
        MODELS[name] = cls
        return cls
    return register_model_cls

def get_model(model_type=None, **kwargs):
    """
    根据名称获取或创建模型
    
    Args:
        model_type: 模型类型名称，如果为None则使用cfg.model.type
        **kwargs: 其他参数，可以包含cfg和model_path等
        
    Returns:
        nn.Module: 模型实例
    """
    # 如果提供了cfg，且model_type为None，则从cfg中获取model_type
    if model_type is None and 'cfg' in kwargs:
        cfg = kwargs.get('cfg')
        model_type = cfg.model.name
    
    # 确保模型已注册
    if model_type not in MODELS:
        _auto_import_models()
    
    if model_type not in MODELS:
        available_models = list(MODELS.keys())
        raise ValueError(f"Unknown model type: {model_type}. Available models: {available_models}")
    
    # 获取模型类
    model_cls = MODELS[model_type]
    
    # 如果提供了cfg和model_path，则创建模型并加载权重
    if 'cfg' in kwargs:
        model = model_cls(kwargs.get('cfg'))
        
        return model
    
    # 否则仅返回模型类
    return model_cls

def create_model(cfg: Any) -> nn.Module:
    """
    根据配置创建模型的工厂函数
    
    Args:
        cfg: 包含模型配置的对象
        
    Returns:
        创建的模型实例
        
    Raises:
        ValueError: 当指定的模型类型不存在时抛出
    """
    model_type = cfg.model.type
    
    # 如果模型类型不在注册表中，尝试导入相应模块
    if model_type not in MODELS:
        _auto_import_models()
        
    if model_type not in MODELS:
        raise ValueError(f"Unknown model type: {model_type}. Available models: {list(MODELS.keys())}")
    
    logger.info(f"Creating model of type {model_type}")
    model = MODELS[model_type](cfg)
    
    return model

def _auto_import_models() -> None:
    """
    自动导入models目录下的所有模型定义模块，以确保装饰器被执行
    """
    base_dir = Path(__file__).parent
    for item in os.listdir(base_dir):
        module_path = base_dir / item
        
        # 检查是否是Python文件（不包括__init__.py）
        if module_path.is_file() and module_path.suffix == '.py' and module_path.name != '__init__.py':
            # 使用完整包路径导入
            module_name = f"{__package__}.{module_path.stem}"
            try:
                importlib.import_module(module_name)
                logger.debug(f"Imported model module: {module_name}")
            except ImportError as e:
                logger.warning(f"Failed to import {module_name}: {e}")
        
        # 检查子目录
        elif module_path.is_dir() and (module_path / "__init__.py").exists():
            # 使用完整包路径导入子包
            package_name = f"{__package__}.{module_path.name}"
            try:
                importlib.import_module(package_name)
                logger.debug(f"Imported model package: {package_name}")
            except ImportError as e:
                logger.warning(f"Failed to import {package_name}: {e}")

def list_available_models() -> Dict[str, Type[nn.Module]]:
    """
    列出所有可用模型
    
    Returns:
        包含所有已注册模型的字典
    """
    _auto_import_models()
    return MODELS.copy()

# 在导入时自动加载模型
_auto_import_models()

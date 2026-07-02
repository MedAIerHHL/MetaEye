import os
import logging
import pandas as pd

logger = logging.getLogger(__name__)
import torch
from torch.utils.data import DataLoader
import hydra

from .ad_pd_dataset import AnomalyPETDataset, UnpairedDataset, InfiniteSamplerWrapper

def _resolve_path(path):
    """
    解析路径，如果路径是相对的，则将其解析为相对于项目根目录的绝对路径。
    项目根目录假定为 hydra.utils.get_original_cwd() 的父目录。
    """
    if path is None:
        return None
    
    # 获取原始工作目录
    try:
        orig_cwd = hydra.utils.get_original_cwd()
        # 假设项目结构是 exp_Parkinsonism/exp_miccai，所以根目录是 orig_cwd 的父目录
        # 如果你的 orig_cwd 就是项目根目录，这里不用 os.path.dirname
        project_root = os.path.dirname(os.path.dirname(orig_cwd)) 
    except ValueError:
        # 如果没有用 hydra 运行，回退到当前目录
         project_root = os.getcwd()

    if os.path.isabs(path):
        return path
    else:
        return os.path.join(project_root, path)

def get_dataloader(cfg, mode='train', batch_size=None, num_workers=None, distributed=False):
    """
    创建数据集和数据加载器
    
    Args:
        cfg: 配置对象
        mode: 'train', 'val', 'test', 或 'vis'
        batch_size: 批次大小（如果提供则覆盖配置）
        num_workers: 工作线程数（如果提供则覆盖配置）
        distributed: 是否使用分布式采样
        
    Returns:
        tuple: (dataset, dataloader)
    """
    # 确定数据集类型和配置
    dataset_type = cfg.data.dataset_type if hasattr(cfg.data, 'dataset_type') else 'single_modality'
    
    # 获取特定模式的配置
    data_mode_cfg = getattr(cfg.data, mode, None)
    
    if data_mode_cfg is None:
        # 如果没有特定模式的配置，就使用默认的数据配置
        data_mode_cfg = cfg.data
        logger.warning(f"No specific configuration for mode '{mode}' found. Using default data configuration.")
    
    # 确定批次大小和工作线程数
    if batch_size is None:
        batch_size = getattr(data_mode_cfg, 'batch_size')
    
    if num_workers is None:
        num_workers = getattr(data_mode_cfg, 'num_workers')
    
    # 创建数据集
    if dataset_type == 'single_modality':
        # 单模态数据集
        dataset = create_single_modal_dataset(cfg, mode)
    else:
        # 跨模态数据集
        dataset = create_cross_modal_dataset(cfg, mode)
    
    # 创建数据加载器
    # 注意：当 distributed=True 时，不手动创建 DistributedSampler，
    # 而是让 accelerator.prepare() 自动处理分布式采样
    if mode == 'train':
        if distributed:
            # 分布式训练模式：创建普通 DataLoader，让 accelerator.prepare() 处理
            # accelerator.prepare() 会自动添加 DistributedSampler
            dataloader = DataLoader(
                dataset=dataset,
                batch_size=batch_size,
                shuffle=True,  # accelerator 会自动替换为 DistributedSampler
                drop_last=True,
                num_workers=num_workers,
                pin_memory=True
            )
        else:
            # 单卡训练模式
            # 检查是否使用固定的最大 epoch
            use_max_epoch = False
            if hasattr(cfg, 'trainer'):
                if hasattr(cfg.trainer, 'max_epoch'):
                    if cfg.trainer.max_epoch is not None and cfg.trainer.max_epoch > 0:
                        use_max_epoch = True
            if use_max_epoch:
                sampler = None
                shuffle = True
            else:
                sampler = InfiniteSamplerWrapper(dataset)
                shuffle = False
            dataloader = DataLoader(
                dataset=dataset,
                batch_size=batch_size,
                drop_last=True,
                sampler=sampler,
                shuffle=shuffle if sampler is None else False,
                num_workers=num_workers,
                pin_memory=True
            )
    else:
        # 验证和测试模式
        if distributed:
            # 分布式模式：创建普通 DataLoader，让 accelerator.prepare() 处理
            dataloader = DataLoader(
                dataset=dataset,
                batch_size=batch_size,
                shuffle=False,
                drop_last=False,
                num_workers=num_workers,
                pin_memory=True
            )
        else:
            dataloader = DataLoader(
                dataset=dataset,
                batch_size=batch_size,
                shuffle=False,
                drop_last=False,
                num_workers=num_workers,
                pin_memory=True
            )
    
    return dataset, dataloader

def create_single_modal_dataset(cfg, mode):
    """
    创建单模态数据集
    
    Args:
        cfg: 配置对象
        mode: 'train', 'val', 'test', 或 'vis'
        
    Returns:
        AnomalyPETDataset: 数据集实例
    """
    # 获取模式特定的配置
    data_mode_cfg = getattr(cfg.data, mode, cfg.data)
    
    # 读取图像路径列表
    data_file = _resolve_path(data_mode_cfg.data_file)
    transform_prob = getattr(data_mode_cfg, 'transform_prob', 0 if mode != 'train' else 0.5)
    
    # 获取数据根目录
    data_root = _resolve_path(getattr(data_mode_cfg, 'data_dir', cfg.data.data_dir))
    
    # 图像路径列
    img_path_column = getattr(cfg.data, 'img_path_column', 'path')
    
    # 读取路径列表
    data_paths = pd.read_csv(data_file)[img_path_column].values.tolist()
    
    # 构建数据源
    data_A = {
        'data_root': data_root,
        'path_list': data_paths
    }
    
    # 获取图像大小配置
    img_size = getattr(data_mode_cfg, 'image_size', getattr(cfg.data, 'image_size', None))
    
    # 获取数据模式
    data_mode = getattr(cfg.data, 'data_mode', 'NC')
    
    # 获取异常相关配置
    if hasattr(cfg, 'model') and hasattr(cfg.model, 'anomaly'):
        anomaly_type = cfg.model.anomaly.type
        anomaly_params = cfg.model.anomaly.params
    else:
        anomaly_type = 'rect'
        anomaly_params = None
    
    # 创建数据集
    dataset = AnomalyPETDataset(
        data_A=data_A,
        img_size=img_size,
        resize_mode=getattr(cfg.data, 'resize_mode', 'interpolate'),
        normalize=getattr(cfg.data, 'normalize', True),
        mode=data_mode,
        anomaly_type=anomaly_type,
        anomaly_params=anomaly_params,
        transform_prob=transform_prob,
        return_mask=getattr(cfg.data, 'return_mask', False)
    )
    
    return dataset

def create_cross_modal_dataset(cfg, mode):
    """
    创建跨模态数据集
    
    Args:
        cfg: 配置对象
        mode: 'train', 'val', 'test', 或 'vis'
        
    Returns:
        UnpairedDataset: 数据集实例
    """
    # 获取模式特定的配置
    data_mode_cfg = getattr(cfg.data, mode, cfg.data)
    
    # 读取相关配置参数
    data_dir_A = _resolve_path(getattr(data_mode_cfg, 'data_dir_A', cfg.data.data_dir_A))
    data_file_A = _resolve_path(data_mode_cfg.data_A_file)
    img_A_path_column = getattr(data_mode_cfg, 'img_A_path_column', cfg.data.img_A_path_column)
    
    data_dir_B = _resolve_path(getattr(data_mode_cfg, 'data_dir_B', cfg.data.data_dir_B))
    data_file_B = _resolve_path(data_mode_cfg.data_B_file)
    img_B_path_column = getattr(data_mode_cfg, 'img_B_path_column', cfg.data.img_B_path_column)
    
    # 读取A模态和B模态的路径列表
    if mode == 'train':
        if cfg.debug !='':
            data_A_paths = pd.read_csv(data_file_A)[img_A_path_column].values.tolist()[:50]
            data_B_paths = pd.read_csv(data_file_B)[img_B_path_column].values.tolist()[:50]
        else:
            data_A_paths = pd.read_csv(data_file_A)[img_A_path_column].values.tolist()
            data_B_paths = pd.read_csv(data_file_B)[img_B_path_column].values.tolist()
    else:
        if cfg.debug !='':
            data_A_paths = pd.read_csv(data_file_A)[img_A_path_column].values.tolist()[260:300]
            data_B_paths = pd.read_csv(data_file_B)[img_B_path_column].values.tolist()[260:300]
        else:
            data_A_paths = pd.read_csv(data_file_A)[img_A_path_column].values.tolist()
            data_B_paths = pd.read_csv(data_file_B)[img_B_path_column].values.tolist()
    
    # 构建数据源
    data_A = {
        'data_root': data_dir_A,
        'path_list': data_A_paths
    }
    
    data_B = {
        'data_root': data_dir_B,
        'path_list': data_B_paths
    }
    
    # 异常生成相关配置
    use_anomaly = getattr(data_mode_cfg, 'use_anomaly', mode == 'train')
    anomaly_prob = getattr(data_mode_cfg, 'anomaly_prob')
    anomaly_type = getattr(cfg.data.anomaly, 'type')
    anomaly_params = getattr(cfg.data.anomaly, 'params')
    
    # 创建数据集
    dataset = UnpairedDataset(
        mode = mode,
        data_A=data_A,
        data_B=data_B,
        is_paired=getattr(data_mode_cfg, 'is_paired'),
        img_size= getattr(data_mode_cfg, 'image_size'),
        resize_mode=getattr(data_mode_cfg, 'resize_mode'),
        normalize=getattr(cfg.data, 'normalize'),
        dim=getattr(cfg.data, 'dim'),
        use_anomaly=use_anomaly,
        anomaly_type=anomaly_type,
        anomaly_params=anomaly_params,
        anomaly_prob=anomaly_prob
    )
    
    return dataset
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from abc import ABC, abstractmethod
from collections import OrderedDict
from typing import Dict, Any, List, Optional, Union
import logging
from .networks import weights_init

# Import specific loss functions needed
from loss.common_loss import get_loss_fn

logger = logging.getLogger(__name__)

class BaseModel(ABC):
    """
    抽象基类，定义所有模型的通用接口。
    包含可选的 Anomaly Mining Supervision (AMS) 功能。
    这个类不应该被直接实例化 - 而是应该被子类继承。
    """
    def __init__(self, cfg):
        """
        初始化类的基础属性。
        从 cfg 对象加载所有配置。
        """
        self.cfg = cfg
        self.is_train = getattr(cfg, 'mode') == 'train'
        # 在初始化阶段设置一个合理的默认值。
        # 真正的设备分配会在 setup() 函数中通过 accelerator.device 或传入的 device 参数确定。
        if hasattr(cfg, 'device'):
             # 尝试从根配置读取 device 作为默认值 (如果存在)
             self.device = torch.device(getattr(cfg, 'device'))
        else:
             # 否则根据环境推断
             self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.use_ams = 'ams' in self.cfg.model.name

        self.networks = {}
        self.optimizers = {}
        self.schedulers = {}
        self.losses = {} # Stores loss *values* after calculation
        self.loss_names = [] # Base loss
        self.visual_names = []  # only used in evaluation; subclasses may override
        
        # --- Training related parameters ---
        if self.is_train:
            # Optimizer params (Required if training)
            self.lr = getattr(cfg.trainer.optimizer, 'lr')
            self.beta1 = getattr(cfg.trainer.optimizer, 'beta1')
            self.beta2 = getattr(cfg.trainer.optimizer, 'beta2')
            
            # Scheduler params (Required if training)
            self.max_epochs = getattr(cfg.trainer, 'max_epoch')
            self.max_iter = getattr(cfg.trainer, 'max_iter')
            
            # Reconstruction loss params (Required if training)
            self.rec_loss_type = getattr(cfg.trainer.loss, 'rec_type')
            self.lambda_rec = getattr(cfg.trainer.loss, 'lambda_rec')
            self.loss_names.append('rec') # Add reconstruction loss to loss names
            
            if self.use_ams:
                self.con_bottleneck_loss_type = getattr(self.cfg.trainer.loss, 'con_bottleneck_type')
                self.lambda_con_bottleneck = getattr(self.cfg.trainer.loss, 'lambda_con_bottleneck')
                self.loss_names.append('con_bottleneck')
                self.con_rec_loss_type = getattr(self.cfg.trainer.loss, 'con_rec_type')
                self.lambda_con_rec = getattr(self.cfg.trainer.loss, 'lambda_con_rec')
                self.loss_names.append('con_rec')
                self.sup_loss_type = getattr(self.cfg.trainer.loss, 'sup_type')
                self.lambda_sup = getattr(self.cfg.trainer.loss, 'lambda_sup')
                self.loss_names.append('sup')
                self.anomaly_rec_loss_type = getattr(self.cfg.trainer.loss, 'anomaly_rec_type')
                self.lambda_anomaly_rec = getattr(self.cfg.trainer.loss, 'lambda_anomaly_rec')
                self.loss_names.append('anomaly_rec')
        
        # --- Model initialization params ---
        self.init_type = getattr(cfg.model, 'init_type') # Required
        self.init_gain = getattr(cfg.model, 'init_gain') # Required
    
    
    def setup(self, device=None, accelerator=None):
        """
        配置模型：
        - 定义网络 (子类需要负责)
        - 初始化网络 (子类可以重写)
        - 初始化优化器和损失函数 (基类提供默认实现)
        - 使用 Accelerator 准备模型和优化器（如果提供）
        
        Args:
            device: 目标设备（如果使用 accelerator 则此参数会被忽略）
            accelerator: Hugging Face Accelerate 的 Accelerator 实例
        """
        # 保存 accelerator 引用
        self.accelerator = accelerator
        
        if accelerator is not None:
            # 使用 accelerator 的设备
            self.device = accelerator.device
        elif device is not None:
            self.device = device
        
        # Initialize networks (must be implemented by subclass first)
        self.initialize_networks()
        
        # 如果没有使用 accelerator，手动移动到设备
        if accelerator is None:
            self.to_device(device=self.device)
        
        # Initialize optimizers and schedulers
        if self.is_train:
            optimizer_params = self.get_optimizer_parameters()
            scheduler_config = getattr(self.cfg.trainer.optimizer, 'scheduler')
            self.initialize_optimizers(parameters_list=optimizer_params, scheduler_config=scheduler_config)
            self.initialize_loss_functions()
            
            # 使用 Accelerator 准备模型和优化器
            if accelerator is not None:
                self._prepare_with_accelerator(accelerator)
        else:
            # 测试模式：如果使用 accelerator，也要准备模型
            if accelerator is not None:
                self._prepare_models_only(accelerator)
    
    def _prepare_with_accelerator(self, accelerator):
        """
        使用 Accelerator 准备模型和优化器
        
        Accelerator.prepare() 会自动处理:
        - 分布式模型包装 (DDP)
        - 混合精度训练
        - 梯度同步
        
        Args:
            accelerator: Hugging Face Accelerate 的 Accelerator 实例
        """
        # 准备所有网络
        network_names = list(self.networks.keys())
        prepared_networks = accelerator.prepare(*self.networks.values())
        
        # 如果只有一个网络，prepare 返回单个对象而不是元组
        if len(network_names) == 1:
            prepared_networks = (prepared_networks,)
        
        for name, prepared_net in zip(network_names, prepared_networks):
            self.networks[name] = prepared_net
        
        # 准备所有优化器
        optimizer_names = list(self.optimizers.keys())
        if optimizer_names:
            prepared_optimizers = accelerator.prepare(*self.optimizers.values())
            
            if len(optimizer_names) == 1:
                prepared_optimizers = (prepared_optimizers,)
            
            for name, prepared_opt in zip(optimizer_names, prepared_optimizers):
                self.optimizers[name] = prepared_opt
                # 更新主优化器引用
                if name == 'optimizer':
                    self.optimizer = prepared_opt
        
        logger.info(f"Models and optimizers prepared with Accelerator")
        logger.info(f"  - Prepared networks: {network_names}")
        logger.info(f"  - Prepared optimizers: {optimizer_names}")
    
    def _prepare_models_only(self, accelerator):
        """
        仅准备模型（用于测试/推理模式）
        """
        network_names = list(self.networks.keys())
        prepared_networks = accelerator.prepare(*self.networks.values())
        
        if len(network_names) == 1:
            prepared_networks = (prepared_networks,)
        
        for name, prepared_net in zip(network_names, prepared_networks):
            self.networks[name] = prepared_net
        
        logger.info(f"Models prepared with Accelerator (inference mode): {network_names}")
    
    
    @abstractmethod
    def initialize_networks(self):
        """初始化网络，并随机化参数变量，应该在子类中定义网络后调用"""
        # 这个方法是空的，因为具体的网络初始化需要在子类中完成
        pass
    
    
    def to_device(self, device=None):
        """
        将模型的所有网络移动到指定设备。
        """
        if device is None:
            device = self.device
        logger.debug(f"Moving networks to device: {device}")
        for name, net in self.networks.items():
            self.networks[name] = net.to(device)
        # Also update the model's main device attribute
        self.device = device
        return self
    
    
    def get_optimizer_parameters(self):
        """获取所有网络的可训练参数。子类可以重写以指定特定参数。"""
        params = []
        for _, net in self.networks.items():
            # Check if the network requires gradients before adding its parameters
            if any(p.requires_grad for p in net.parameters()):
                params.extend(list(net.parameters()))
        return params
    
    
    def initialize_optimizers(self, parameters_list=None, scheduler_config={}):
        """
        初始化优化器和调度器。
        Args:
            parameters_list: 优化器参数列表，如果为None则使用所有网络参数
            scheduler_config: 包含调度器类型和参数的字典
        """
        if self.is_train:
            if parameters_list is None:
                parameters_list = self.get_optimizer_parameters()
            # 创建优化器
            self.optimizer = optim.Adam(
                parameters_list,
                lr=self.lr,
                betas=(self.beta1, self.beta2)
            )
            self.optimizers['optimizer'] = self.optimizer

            # 创建学习率调度器
            self.scheduler = self.create_scheduler(self.optimizer, scheduler_config)
            if self.scheduler:
                self.schedulers['scheduler'] = self.scheduler
    
    
    def initialize_loss_functions(self):
        """初始化损失函数，基于配置中启用的损失及其类型"""
        if self.is_train:
            # 1. 重建损失
            self.loss_rec = torch.tensor(0.0)
            if self.lambda_rec > 0: # Initialize even if lambda_rec is 0 if type is specified
                self.criterionRec = get_loss_fn(self.rec_loss_type).to(self.device)
            
            if self.use_ams:
                self.loss_con_bottleneck = torch.tensor(0.0)
                self.loss_con_rec = torch.tensor(0.0)
                self.loss_sup = torch.tensor(0.0)
                self.loss_anomaly_rec = torch.tensor(0.0)
                
                # 2. 抑制损失 (rec_A_anomaly vs real_A)
                if self.lambda_sup > 0:
                    self.criterionSup = get_loss_fn(self.sup_loss_type).to(self.device)
                # 3. 瓶颈一致性损失
                if self.lambda_con_bottleneck > 0:
                    self.criterionConBottleneck = get_loss_fn(self.con_bottleneck_loss_type) #.to(self.device)
                # 4. 重建一致性损失 (rec_A_anomaly vs rec_A)
                if self.lambda_con_rec > 0:
                    self.criterionConRec = get_loss_fn(self.con_rec_loss_type).to(self.device)
                # 5. 异常重建损失 (masked diff)
                if self.lambda_anomaly_rec > 0:
                    self.criterionAnomaly = get_loss_fn(self.anomaly_rec_loss_type, reduction='none').to(self.device)
    
    
    def set_input(self, input_data):
        """
        解析输入数据，并将其移动到正确的设备。
        处理正常图像，以及可选的异常图像和掩码（如果启用了相关损失）。
        """
        # 1. 正常图像 (Required)
        if 'A_img' in input_data:
            self.real_A = input_data['A_img'].to(self.device)
        elif 'image' in input_data:
            self.real_A = input_data['image'].to(self.device)
        else:
            raise ValueError("Input data must contain 'A_img' or 'image' key")
        
        # 2. 异常图像 (Required if any AMS loss > 0)
        if self.is_train and self.use_ams:
            if 'A_anomaly' in input_data:
                self.real_A_anomaly = input_data['A_anomaly'].to(self.device)
            elif 'anomaly_image' in input_data:
                self.real_A_anomaly = input_data['anomaly_image'].to(self.device)
            else:
                raise ValueError("AMS loss is enabled but no anomaly image ('A_anomaly' or 'anomaly_image') found in input.")
        
        # 3. 异常掩码 (Required if anomaly_rec loss > 0)
        if self.is_train and self.use_ams:
            if 'A_mask' in input_data:
                self.anomaly_mask = input_data['A_mask'].to(self.device)
                # Ensure mask has same spatial dimensions as image and broadcast channel dim if needed
                if self.anomaly_mask.ndim == self.real_A.ndim - 1: # e.g., mask is (N, H, W) and image is (N, C, H, W)
                    self.anomaly_mask = self.anomaly_mask.unsqueeze(1) # Add channel dim
                # Verify dimensions after potential unsqueeze
                if self.anomaly_mask.shape[0] != self.real_A.shape[0] or \
                self.anomaly_mask.shape[2:] != self.real_A.shape[2:]:
                    raise ValueError(f"Anomaly mask shape {self.anomaly_mask.shape} incompatible with image shape {self.real_A.shape}")
                # Broadcast mask channel dim if necessary (e.g., mask is N,1,H,W and image is N,C,H,W)
                if self.anomaly_mask.shape[1] == 1 and self.real_A.shape[1] > 1:
                    self.anomaly_mask = self.anomaly_mask.expand_as(self.real_A)
            else:
                raise ValueError("Anomaly reconstruction loss (lambda_anomaly_rec > 0) requires 'A_mask' in input data.")
            
            # Calculate ground truth anomaly difference in masked region
            if hasattr(self, 'real_A_anomaly') and self.real_A_anomaly is not None:
                 self.anomaly_diff = (self.real_A_anomaly - self.real_A) * self.anomaly_mask
            else:
                # This case should ideally be prevented by checks above
                raise RuntimeError("real_A_anomaly not available for anomaly_diff calculation")
        
        # 4. 其他元数据 (Optional)
        self.labels = input_data.get('label', None)
        self.img_names = input_data.get('img_name', None)
        self.paired_flags = input_data.get('paired_flag', None)
    
    
    @abstractmethod
    def forward(self):
        """
        前向传播，计算输出。
        子类必须实现此方法。
        子类实现需要设置 self.rec_A
        如果启用了相应的损失，子类还需要设置:
        - self.rec_A_anomaly
        - self.bottleneck_out_normal
        - self.bottleneck_out_anomaly
        """
        pass
    
    
    def forward_for_eval(self):
        """
        前向传播，用于评估模式。
        默认调用forward方法，子类可以重写。
        """
        self.forward()
    
    
    def backward(self):
        """
        反向传播，计算梯度。
        根据配置的 lambda 权重计算并累加所有启用的损失。
        子类通常不需要重写此方法，除非有非常特殊的损失组合逻辑。
        
        使用 Accelerator 时，会自动使用 accelerator.backward() 处理混合精度和分布式训练。
        """
        if not self.is_train:
            return # No backward pass if not training
        
        # Use a temporary variable to accumulate loss that requires grad
        total_loss_for_backward = torch.tensor(0.0, device=self.device, requires_grad=True)
        
        # 1. 重建损失
        if hasattr(self, 'lambda_rec') and self.lambda_rec > 0:
            if not hasattr(self, 'criterionRec'): raise RuntimeError("criterionRec not initialized.")
            if not hasattr(self, 'rec_A'): raise AttributeError("Missing 'rec_A' for reconstruction loss.")
            self.loss_rec = self.criterionRec(self.rec_A, self.real_A) * self.lambda_rec
            total_loss_for_backward = total_loss_for_backward + self.loss_rec
        
        # 2. 抑制损失 (rec_A_anomaly vs real_A)
        if hasattr(self, 'lambda_sup') and self.lambda_sup > 0:
            if not hasattr(self, 'criterionSup'): raise RuntimeError("criterionSup not initialized.")
            if not hasattr(self, 'rec_A_anomaly'): raise AttributeError("Missing 'rec_A_anomaly' for suppression loss.")
            self.loss_sup = self.criterionSup(self.rec_A_anomaly, self.real_A) * self.lambda_sup
            total_loss_for_backward = total_loss_for_backward + self.loss_sup
        
        # 3. 瓶颈一致性损失 (bottleneck_normal vs bottleneck_anomaly)
        if hasattr(self, 'lambda_con_bottleneck') and self.lambda_con_bottleneck > 0:
            if not hasattr(self, 'criterionConBottleneck'): raise RuntimeError("criterionConBottleneck not initialized.")
            if not hasattr(self, 'bottleneck_out_normal') or not hasattr(self, 'bottleneck_out_anomaly'):
                raise AttributeError("Missing 'bottleneck_out_normal' or 'bottleneck_out_anomaly' for bottleneck consistency loss.")
            self.loss_con_bottleneck = self.criterionConBottleneck(self.bottleneck_out_normal, self.bottleneck_out_anomaly) * self.lambda_con_bottleneck
            total_loss_for_backward = total_loss_for_backward + self.loss_con_bottleneck
        
        # 4. 重建一致性损失 (rec_A_anomaly vs rec_A)
        if hasattr(self, 'lambda_con_rec') and self.lambda_con_rec > 0:
            if not hasattr(self, 'criterionConRec'): raise RuntimeError("criterionConRec not initialized.")
            if not hasattr(self, 'rec_A_anomaly'): raise AttributeError("Missing 'rec_A_anomaly' for reconstruction consistency loss.")
            if not hasattr(self, 'rec_A'): raise AttributeError("Missing 'rec_A' for reconstruction consistency loss.")
            self.loss_con_rec = self.criterionConRec(self.rec_A_anomaly, self.rec_A) * self.lambda_con_rec
            total_loss_for_backward = total_loss_for_backward + self.loss_con_rec
        
        # 5. 异常重建损失 (masked diff)
        if hasattr(self, 'lambda_anomaly_rec') and self.lambda_anomaly_rec > 0:
            # compute_anomaly_reconstruction_loss handles internal checks
            anomaly_rec_loss_unweighted = self.compute_anomaly_reconstruction_loss()
            self.loss_anomaly_rec = anomaly_rec_loss_unweighted * self.lambda_anomaly_rec
            total_loss_for_backward = total_loss_for_backward + self.loss_anomaly_rec
        
        # Store total loss (sum of weighted components)
        self.loss = total_loss_for_backward
        
        # Perform backward pass only if there's a computable loss > 0
        if self.loss.requires_grad and self.loss.item() > 0:
            # 使用 accelerator.backward() 如果可用（自动处理混合精度和分布式）
            if hasattr(self, 'accelerator') and self.accelerator is not None:
                self.accelerator.backward(self.loss)
            else:
                self.loss.backward()
        elif self.loss.requires_grad:
            # If loss is exactly zero but requires grad (unlikely but possible), zero grads explicitly
            # to avoid potential issues with optimizer state if backward isn't called.
            logger.debug("Total loss is zero, skipping backward() call but zeroing grads.")
            self.optimizer.zero_grad()
    
    
    def optimize_parameters(self, epoch=None, iteration=None, total_iters=None):
        """
        计算损失，进行反向传播，更新网络权重。
        """
        if not self.is_train:
            raise RuntimeError("optimize_parameters called when not in training mode.")
        
        # 前向传播
        self.forward()
        
        # 优化模型 (Assumes a single optimizer for simplicity, subclasses can override if needed)
        if 'optimizer' not in self.optimizers:
            raise RuntimeError("Optimizer not initialized. Call setup() first.")
        
        self.optimizer.zero_grad()
        self.backward() # Calculates loss and performs backward pass
        self.optimizer.step()
        
        # 更新学习率 - 如果使用调度器且提供了必要参数
        if epoch is not None and hasattr(self, 'schedulers') and self.schedulers:
            self.update_learning_rate(epoch=epoch, iteration=iteration, total_iters=total_iters)
        
        # 收集损失值 for logging/reporting
        # self.losses dictionary will store the detached scalar values
        self.losses = self.get_current_losses()
        
        # 返回损失值字典
        return self.losses
    
    
    def save_networks(self, save_dir: str, epoch: int, iter_count: Optional[int] = None, prefix: str = '', is_best: bool = False):
        """
        保存完整的checkpoint到指定目录，包括网络、优化器状态、学习率调度器等。
        Args:
            save_dir: 保存目录
            epoch: 当前轮次
            iter_count: 当前迭代次数 (Optional)
            prefix: 文件名前缀 (Optional)
            is_best: 是否是当前最佳模型 (用于保存 best.pth)
        Returns:
            str: 保存的最新checkpoint文件路径 (latest.pth) or None if failed
        """
        os.makedirs(save_dir, exist_ok=True)
        
        # 创建完整的checkpoint字典
        checkpoint = {
            'epoch': epoch,
            'iteration': iter_count,
            'model_state': {},
            'optimizer_state': {},
            'scheduler_state': {},
            'config': self.cfg # Optionally save config for reproducibility
        }
        
        # 保存所有网络的状态
        for name, net in self.networks.items():
            try:
                # Save state dict on CPU to avoid GPU memory issues during saving
                # and ensure compatibility across devices
                checkpoint['model_state'][name] = net.state_dict() # DDP compatible
            except Exception as e:
                logger.error(f"Error getting state_dict for network {name}: {e}")
        
        # 保存所有优化器的状态 (only if training)
        if self.is_train:
            for name, optimizer in self.optimizers.items():
                try:
                    checkpoint['optimizer_state'][name] = optimizer.state_dict()
                except Exception as e:
                    logger.error(f"Error getting state_dict for optimizer {name}: {e}")
            
            # 保存所有学习率调度器的状态 (only if training and scheduler exists)
            for name, scheduler in self.schedulers.items():
                if scheduler is not None:
                    try:
                        checkpoint['scheduler_state'][name] = scheduler.state_dict()
                    except Exception as e:
                        logger.error(f"Error getting state_dict for scheduler {name}: {e}")
        
        # --- Determine filenames ---
        base_filename = f"epoch_{epoch}.pth"
        if iter_count is not None:
            base_filename = f"iter_{iter_count}.pth" # Prioritize iteration if available
        if prefix:
            base_filename = f"{prefix}_{base_filename}.pth"
        # --- Save Checkpoints ---
        latest_filename = f"{prefix}_latest.pth" if prefix else "latest.pth"
        latest_path = os.path.join(save_dir, latest_filename)
        
        save_path = os.path.join(save_dir, base_filename)
        
        # Save latest checkpoint
        try:
            torch.save(checkpoint, save_path)
            logger.info(f"Saved checkpoint to {save_path}")
            torch.save(checkpoint, latest_path)
            logger.info(f"Saved latest checkpoint to {latest_path}")
        except Exception as e:
            logger.error(f"Failed to save latest checkpoint {latest_path}: {e}")
            return None # Indicate failure if latest fails
        
        # Save best checkpoint if requested
        if is_best:
            best_filename = f"{prefix}_best.pth" if prefix else "best.pth"
            best_path = os.path.join(save_dir, best_filename)
            try:
                torch.save(checkpoint, best_path)
                logger.info(f"Saved best checkpoint to {best_path}")
            except Exception as e:
                logger.error(f"Failed to save best checkpoint {best_path}: {e}")
        
        return latest_path # Return path to the latest checkpoint
    
    
    def load_networks(self, load_path: str, strict: bool = True, load_optimizers: bool = True, load_schedulers: bool = True):
        """
        从指定路径加载完整的checkpoint。
        Args:
            load_path: 加载的checkpoint文件路径
            strict: 是否严格匹配网络参数键值 (bool)
            load_optimizers: 是否加载优化器状态 (bool)
            load_schedulers: 是否加载调度器状态 (bool)
        Returns:
            dict: 包含加载状态的字典 {'epoch': int, 'iteration': int} or None if failed
        """
        if not os.path.isfile(load_path):
            logger.error(f"Checkpoint file not found at {load_path}")
            return None
        
        try:
            logger.info(f"Loading checkpoint from {load_path}")
            # Load checkpoint onto the model's current device
            checkpoint = torch.load(load_path, map_location=self.device)
            
            # --- Basic format check ---
            if not isinstance(checkpoint, dict):
                logger.error(f"Checkpoint format error: Expected dict, got {type(checkpoint)}")
                # Attempt to load as raw state_dict if possible (legacy support)
                if isinstance(checkpoint, OrderedDict):
                    logger.warning("Checkpoint seems to be a raw state_dict. Attempting to load into the first network.")
                    first_net_name = next(iter(self.networks))
                    if first_net_name:
                        try:
                            self.networks[first_net_name].load_state_dict(checkpoint, strict=strict)
                            logger.info(f"Successfully loaded raw state_dict into network '{first_net_name}'. Assuming epoch 0, iteration 0.")
                            return {'epoch': 0, 'iteration': 0}
                        except Exception as e:
                            logger.error(f"Failed to load raw state_dict into '{first_net_name}': {e}")
                            return None
                    else:
                        logger.error("Cannot load raw state_dict: No networks defined.")
                        return None
            
            # --- Load Model States ---
            if 'model_state' in checkpoint:
                model_state = checkpoint['model_state']
                loaded_nets = []
                missed_nets = []
                for name, net in self.networks.items():
                    if name in model_state:
                        try:
                            incompatible_keys = net.load_state_dict(model_state[name], strict=strict)
                            if not strict and (incompatible_keys.missing_keys or incompatible_keys.unexpected_keys):
                                logger.warning(f"Partially loaded network '{name}' with non-strict mode.")
                                if incompatible_keys.missing_keys: logger.warning(f"  Missing keys: {incompatible_keys.missing_keys}")
                                if incompatible_keys.unexpected_keys: logger.warning(f"  Unexpected keys: {incompatible_keys.unexpected_keys}")
                            logger.info(f"Successfully loaded network '{name}' (strict={strict})")
                            loaded_nets.append(name)
                        except Exception as e:
                            logger.error(f"Failed to load network '{name}' from checkpoint: {e}")
                            missed_nets.append(name)
                    else:
                        logger.warning(f"Network '{name}' not found in checkpoint model_state.")
                        missed_nets.append(name)
                if missed_nets and strict:
                    logger.error(f"Strict loading failed for networks: {missed_nets}")
                    # Decide if this is fatal based on use case, here we continue but log error
                    # return None
            else:
                logger.warning("Checkpoint does not contain 'model_state'. Skipping network loading.")
            
            # --- Load Optimizer States (only if training and requested) ---
            if self.is_train and load_optimizers and 'optimizer_state' in checkpoint:
                optimizer_state = checkpoint['optimizer_state']
                for name, optimizer in self.optimizers.items():
                    if name in optimizer_state:
                        try:
                            optimizer.load_state_dict(optimizer_state[name])
                            logger.info(f"Successfully loaded optimizer '{name}'")
                        except Exception as e:
                            # Log error but don't make it fatal by default
                            logger.error(f"Failed to load optimizer '{name}': {e}")
                            # You might want to reset the optimizer state here if loading fails partially
                            # optimizer.state = collections.defaultdict(dict) # Reset state
                    else:
                        logger.warning(f"Optimizer '{name}' not found in checkpoint optimizer_state.")
            elif self.is_train and load_optimizers:
                logger.warning("Requested to load optimizers, but 'optimizer_state' not found in checkpoint.")
            
            # --- Load Scheduler States (only if training and requested) ---
            if self.is_train and load_schedulers and 'scheduler_state' in checkpoint:
                scheduler_state = checkpoint['scheduler_state']
                for name, scheduler in self.schedulers.items():
                    if name in scheduler_state and scheduler is not None:
                        try:
                            scheduler.load_state_dict(scheduler_state[name])
                            logger.info(f"Successfully loaded scheduler '{name}'")
                        except Exception as e:
                            logger.error(f"Failed to load scheduler '{name}': {e}")
                    elif name in scheduler_state and scheduler is None:
                        logger.warning(f"Scheduler state found for '{name}' in checkpoint, but scheduler is None in model.")
                    elif scheduler is not None:
                        logger.warning(f"Scheduler '{name}' not found in checkpoint scheduler_state.")
            elif self.is_train and load_schedulers:
                logger.warning("Requested to load schedulers, but 'scheduler_state' not found in checkpoint.")
            
            # --- Return Training State ---
            epoch = checkpoint.get('epoch', 0)
            iteration = checkpoint.get('iteration', 0)
            logger.info(f"Checkpoint loaded. Resuming from epoch {epoch}, iteration {iteration}.")
            
            return {
                'epoch': epoch,
                'iteration': iteration
            }
        
        except Exception as e:
            logger.error(f"Error loading checkpoint from {load_path}: {e}", exc_info=True)
            return None
    
    
    def load_optimizer_state(self, optimizer_state):
        """
        加载优化器状态 (Helper function, typically called by load_networks)
        """
        if not self.is_train or optimizer_state is None:
            return
        
        loaded_opts = []
        failed_opts = []
        for name, optimizer in self.optimizers.items():
            if name in optimizer_state:
                try:
                    optimizer.load_state_dict(optimizer_state[name])
                    logger.info(f"Successfully loaded optimizer state for '{name}'")
                    loaded_opts.append(name)
                except Exception as e:
                    logger.error(f"Failed to load optimizer state for '{name}': {e}")
                    failed_opts.append(name)
            else:
                logger.warning(f"Optimizer state for '{name}' not found in provided dictionary.")
        
        return loaded_opts, failed_opts
    
    
    def get_optimizer_state(self):
        """
        获取所有优化器的状态字典
        """
        if not self.is_train:
            return {}
        return {name: optimizer.state_dict() for name, optimizer in self.optimizers.items()}
    
    
    def train(self):
        """
        将所有网络设置为训练模式。
        """
        logger.debug("Setting model to train mode.")
        for name, net in self.networks.items():
            net.train()
        self.is_train = True
        return self
    
    
    def eval(self):
        """
        将所有网络设置为评估模式。
        """
        logger.debug("Setting model to eval mode.")
        for name, net in self.networks.items():
            net.eval()
        self.is_train = False
        return self
    
    
    def init_weights_randomly(self):
        """随机初始化所有网络的权重"""
        logger.info("Using random weight initialization")
        for name, net in self.networks.items():
            net.apply(lambda m: weights_init(m, self.init_type, self.init_gain))
    
    
    def create_scheduler(self, optimizer, scheduler_config):
        """
        创建学习率调度器

        Args:
            optimizer: 优化器
            scheduler_config: 调度器配置字典 (e.g., {'type': 'cosine', 'warmup_epochs': 5, ...})

        Returns:
            scheduler: 学习率调度器 or None
        """
        scheduler_type = scheduler_config.get('type', 'constant') # Default to constant LR

        # Ensure max_epochs is available if needed by scheduler type
        if scheduler_type != 'constant' and not hasattr(self, 'max_epochs'):
            logger.warning(f"Scheduler type '{scheduler_type}' requires 'max_epochs' but it's not set. Using constant LR.")
            scheduler_type = 'constant'
        
        try:
            import importlib
            timm_spec = importlib.util.find_spec("timm")
            has_timm = timm_spec is not None
        except ImportError:
            has_timm = False
        
        scheduler = None # Initialize scheduler to None
        if scheduler_type == 'constant':
            scheduler = None # Explicitly None for constant
        elif scheduler_type == 'cosine':
            # Check for timm's cosine with warmup first
            if has_timm and scheduler_config.get('warmup_epochs', 0) > 0:
                import timm.scheduler as timm_scheduler
                warmup_epochs = scheduler_config.get('warmup_epochs', 5) # Default warmup 5 epochs
                warmup_factor = scheduler_config.get('warmup_factor', 0.01) # Default warmup factor
                warmup_lr_init = optimizer.param_groups[0]['lr'] * warmup_factor
                t_initial = self.max_epochs - warmup_epochs # Actual cosine annealing epochs
                scheduler = timm_scheduler.CosineLRScheduler(
                    optimizer,
                    t_initial=t_initial, # Number of epochs for cosine annealing AFTER warmup
                    lr_min=self.min_lr,
                    warmup_t=warmup_epochs,
                    warmup_lr_init=warmup_lr_init,
                    cycle_limit=1,
                    t_in_epochs=True,
                )
                logger.info(f"Using timm CosineLRScheduler with {warmup_epochs} warmup epochs.")
            else:
                # Use standard PyTorch CosineAnnealingLR
                scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                    optimizer,
                    T_max=self.max_epochs, # Total epochs for annealing cycle
                    eta_min=self.min_lr
                )
                logger.info("Using PyTorch CosineAnnealingLR scheduler.")
        elif scheduler_type == 'linear':
            start_lr = optimizer.param_groups[0]['lr']
            end_lr = self.min_lr
            total_epochs = self.max_epochs
            def lambda_lr(epoch):
                # Linear decay from 1.0 to end_lr/start_lr over total_epochs
                # Ensure epoch doesn't exceed total_epochs for calculation
                progress = min(1.0, epoch / total_epochs)
                return 1.0 - progress * (1.0 - end_lr / start_lr)
            scheduler = torch.optim.lr_scheduler.LambdaLR(
                optimizer,
                lr_lambda=lambda_lr
            )
            logger.info("Using Linear LambdaLR scheduler.")
        elif scheduler_type == 'step':
            step_size = scheduler_config.get('step_size', self.max_epochs // 3) # Default step every third epoch
            gamma = scheduler_config.get('gamma', 0.1) # Default decay factor 0.1
            scheduler = torch.optim.lr_scheduler.StepLR(
                optimizer,
                step_size=step_size,
                gamma=gamma
            )
            logger.info(f"Using StepLR scheduler with step_size={step_size}, gamma={gamma}.")
        elif scheduler_type == 'multistep':
            milestones = scheduler_config.get('milestones', [self.max_epochs // 3, self.max_epochs * 2 // 3]) # Default milestones
            gamma = scheduler_config.get('gamma', 0.1) # Default decay factor 0.1
            scheduler = torch.optim.lr_scheduler.MultiStepLR(
                optimizer,
                milestones=milestones,
                gamma=gamma
            )
            logger.info(f"Using MultiStepLR scheduler with milestones={milestones}, gamma={gamma}.")
        else:
            logger.warning(f"Unsupported scheduler type: {scheduler_type}. Using constant learning rate.")
            scheduler = None
        
        return scheduler
    
    
    def compute_anomaly_reconstruction_loss(self):
        """
        计算A域异常重建损失 - 只关注掩码标记的异常区域
        """
        # Check if needed components are available
        if not hasattr(self, 'criterionAnomaly'):
            raise RuntimeError("criterionAnomaly not initialized. Is lambda_anomaly_rec > 0?")
        if not hasattr(self, 'rec_A_anomaly'):
            raise AttributeError("Missing 'rec_A_anomaly' for anomaly reconstruction loss. Ensure forward pass sets it.")
        if not hasattr(self, 'anomaly_diff'):
            raise AttributeError("Missing 'anomaly_diff' for anomaly reconstruction loss. Ensure set_input calculates it.")
        if not hasattr(self, 'anomaly_mask'):
            raise AttributeError("Missing 'anomaly_mask' for anomaly reconstruction loss.")
        
        # Calculate reconstructed anomaly difference in masked region
        # Ensure subtraction order matches anomaly_diff calculation in set_input
        self.rec_anomaly_diff = (self.real_A_anomaly - self.rec_A_anomaly) * self.anomaly_mask
        # Calculate element-wise loss between reconstructed diff and ground truth diff
        elementwise_loss = self.criterionAnomaly(self.rec_anomaly_diff, self.anomaly_diff)
        # Apply mask and average over the masked region
        mask_sum = torch.sum(self.anomaly_mask) + 1e-8  # Avoid division by zero
        masked_loss = torch.sum(elementwise_loss * self.anomaly_mask) / mask_sum
        return masked_loss
    
    
    def update_learning_rate(self, epoch=None, iteration=None, total_iters=None, new_lr: Optional[float] = None):
        """
        更新所有优化器的学习率。
        优先使用提供的 new_lr，否则使用调度器。
        处理 epoch-based 和 iteration-based (timm) 调度器。
        Args:
            epoch: 当前轮次 (float or int, needed for most schedulers)
            iteration: 当前迭代次数 (int, needed for timm iteration-based updates)
            total_iters: 每个 epoch 的总迭代次数 (int, needed for timm iteration-based updates)
            new_lr: 手动设置的新学习率 (optional)
        Returns:
            dict: 更新后的学习率 {optimizer_name: lr_value}
        """
        if not self.is_train:
            return self.get_learning_rate() # Just return current LR if not training
        
        if new_lr is not None:
            # 手动设置学习率
            for optimizer in self.optimizers.values():
                for param_group in optimizer.param_groups:
                    param_group['lr'] = new_lr
            logger.info(f"Manually set learning rate to {new_lr}")
        else:
            # 使用调度器更新
            for name, scheduler in self.schedulers.items():
                if scheduler is None:
                    continue
                
                # 检查是否是timm的调度器 (需要特殊处理 epoch/iteration)
                is_timm_scheduler = hasattr(scheduler, 'step_update')
                
                if is_timm_scheduler:
                    # timm调度器使用 num_updates (总迭代次数)
                    # 需要 iteration 和 total_iters (iters per epoch) 来计算等效 epoch
                    if iteration is None or total_iters is None:
                        logger.warning(f"Timm scheduler '{name}' requires 'iteration' and 'total_iters' for update, skipping step.")
                        continue
                    # timm step_update expects the *current* epoch based on iterations completed
                    # Calculate total iterations completed so far
                    num_updates = iteration # Assuming iteration is the global step counter
                    scheduler.step_update(num_updates=num_updates)
                    # logger.debug(f"Updated timm scheduler '{name}' with num_updates={num_updates}")
                
                else:
                    # 标准 PyTorch 调度器使用 epoch
                    if epoch is None:
                        logger.warning(f"Scheduler '{name}' requires 'epoch' for update, skipping step.")
                        continue
                    # Standard schedulers expect integer epoch, handle potential float epoch from iteration conversion
                    current_epoch_int = int(epoch)
                    # Prevent stepping multiple times for the same integer epoch if epoch is float
                    last_epoch = getattr(scheduler, 'last_epoch')
                    if current_epoch_int > last_epoch:
                        scheduler.step()
                        # logger.debug(f"Updated scheduler '{name}' at epoch {current_epoch_int}")
                    # else:
                        # logger.debug(f"Scheduler '{name}' already stepped for epoch {current_epoch_int}, skipping.")
        # 返回更新后的学习率
        return self.get_learning_rate()
    
    
    def get_learning_rate(self):
        """
        获取所有优化器当前的學習率。
        """
        lr_dict = {}
        for name, optimizer in self.optimizers.items():
            # Typically only one param group, but iterate just in case
            # Use f-string for unique key if multiple groups/optimizers exist
            for i, param_group in enumerate(optimizer.param_groups):
                lr_key = f"{name}_group{i}" if len(optimizer.param_groups) > 1 else name
                lr_dict[lr_key] = param_group['lr']
        return lr_dict
    
    
    def get_current_losses(self):
        """
        返回当前计算出的损失值（标量）。
        """
        current_losses = OrderedDict()
        for loss_name in self.loss_names:
            loss_attr_name = f'loss_{loss_name}'
            if hasattr(self, loss_attr_name):
                loss_tensor = getattr(self, loss_attr_name)
                # Ensure it's a detached scalar value
                current_losses[loss_name] = loss_tensor.item() if torch.is_tensor(loss_tensor) else float(loss_tensor)
            else:
                # Should not happen if loss_names is synced with attributes
                logger.warning(f"Loss name '{loss_name}' defined in loss_names but attribute '{loss_attr_name}' not found.")
                current_losses[loss_name] = 0.0
        # Optionally add total loss
        if hasattr(self, 'loss') and torch.is_tensor(self.loss):
            current_losses['total'] = self.loss.item()
        return current_losses
    
    
    @torch.no_grad()
    def compute_losses_for_eval(self):
        """Compute evaluation metrics, typically reconstruction loss per sample/label."""
        # Initialize losses dictionary
        self.losses = {} # Reset losses for eval
        # Default implementation: Compute per-sample L1 reconstruction loss
        # Subclasses might override this for more specific eval metrics
        if not hasattr(self, 'real_A') or not hasattr(self, 'rec_A'):
            logger.warning("Cannot compute eval loss: real_A or rec_A not available.")
            return self.losses
        batch_size = self.real_A.size(0)
        rec_losses = []
        label_losses = {} # For label-specific losses
        # Get labels if available
        labels = None
        if self.labels is not None:
            # Assuming labels might be a tuple or list, take the primary labels
            primary_labels = self.labels[0] if isinstance(self.labels, (list, tuple)) else self.labels
            if torch.is_tensor(primary_labels):
                labels = primary_labels.cpu().numpy()
                unique_labels = list(OrderedDict.fromkeys(labels)) # Preserve order
                for label in unique_labels:
                    label_losses[f'label_{label}_rec'] = []
        
        # Calculate per-sample losses
        for i in range(batch_size):
            real_A_i = self.real_A[i:i+1]
            rec_A_i = self.rec_A[i:i+1]
            
            # Calculate reconstruction loss (L1 by default for eval)
            rec_loss = F.l1_loss(rec_A_i, real_A_i, reduction='mean')
            rec_loss_item = rec_loss.item()
            rec_losses.append(rec_loss_item)
            
            # Assign loss to label group if labels exist
            if labels is not None:
                current_label = labels[i]
                label_key = f'label_{current_label}_rec'
                if label_key in label_losses:
                    label_losses[label_key].append(rec_loss_item)
                else: # Should not happen if initialized correctly, but as fallback
                    label_losses[label_key] = [rec_loss_item]
        
        
        # Store average reconstruction loss
        if rec_losses:
            self.losses['rec_eval_avg'] = sum(rec_losses) / len(rec_losses)
        
        # Store label-specific average losses
        for k, v in label_losses.items():
            if v: # Only add if list is not empty
                self.losses[f'{k}_avg'] = sum(v) / len(v)
        
        # Store raw per-sample losses if needed (can be large)
        # self.losses['rec_eval_samples'] = rec_losses
        
        return self.losses
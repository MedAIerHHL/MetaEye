import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Union
import logging
from . import register_model
from ._base_model import BaseModel
from .networks import DownBlock, get_conv_layer, weights_init

logger = logging.getLogger(__name__)


class Discriminator(nn.Module):
    """
    普通判别器，用于全局判别
    首先进行若干次下采样，然后通过全局平均池化获得最终判别结果
    适用于2D和3D输入
    """
    def __init__(self,
                 in_channels: int = 1,
                 channel_mult: List[int] = [64, 128, 256, 512],
                 norm_type: str = 'instance',
                 act_type: str = 'leaky_relu',
                 use_spectral_norm: bool = True,
                 dims: int = 3):
        super().__init__()
        
        # 初始卷积
        self.init_conv = get_conv_layer(
            in_channels, channel_mult[0], bias=False,
            kernel_size=3, stride=1, padding=1,
            use_spectral_norm=use_spectral_norm, 
            ndim=dims
        )
        
        # 下采样层
        self.downsample_layers = nn.ModuleList()
        for i in range(len(channel_mult) - 1):
            self.downsample_layers.append(
                DownBlock(
                    channel_mult[i], 
                    channel_mult[i+1],
                    use_spectral_norm=use_spectral_norm,
                    norm_type=norm_type,
                    act_type=act_type,
                    dims=dims,
                )
            )
            
        # 输出层
        # 分类器需要根据输入类型分别处理
        self.to_logits = get_conv_layer(
            channel_mult[-1], 1, 
            kernel_size=1, stride=1, padding=0,
            use_spectral_norm=use_spectral_norm, 
            ndim=dims,
            bias=False
        )
            
    def forward(self, x):
        # 初始卷积
        x = self.init_conv(x)
        
        # 下采样层
        for layer in self.downsample_layers:
            x = layer(x)
            
        # 最终分类层
        x = self.to_logits(x)
        
        return x.view(x.size(0), -1).mean(dim=1, keepdim=True)  # 全局平均池化


class PatchDiscriminator(nn.Module):
    """PatchGAN判别器
    结构类似于UNet的编码器部分，但最终输出是每个patch的分类结果
    输出为NxCxHxWxD/NxCxHxW的特征图，表示输入的每个patch是否真实
    适用于2D和3D输入
    """
    def __init__(self,
                 in_channels: int = 1,
                 channel_mult: List[int] = [64, 128, 256, 512],
                 n_layers: int = 5,  # 下采样层数，影响感受野大小
                 norm_type: str = 'instance',
                 act_type: str = 'leaky_relu',
                 use_spectral_norm: bool = True,
                 dims: int = 3):
        super().__init__()
        
        # 初始卷积层，不进行归一化
        self.init_conv = get_conv_layer(
            in_channels, channel_mult[0], 
            kernel_size=3, stride=1, padding=1, 
            use_spectral_norm=use_spectral_norm, 
            ndim=dims, 
            bias=False
        )
        
        # 中间层
        self.layers = nn.ModuleList()
        
        # 限制层数不超过channel_mult的长度
        n_layers = min(n_layers, len(channel_mult)-1)
        
        for n in range(1, n_layers+1):
            self.layers.append(
                DownBlock(
                    channel_mult[n-1], 
                    channel_mult[n], 
                    use_spectral_norm=use_spectral_norm,
                    norm_type=norm_type, 
                    act_type=act_type,
                    dims=dims
                )
            )
        
        # 最后一层
        self.final_layer = get_conv_layer(
            channel_mult[n_layers], 1, 
            kernel_size=1, stride=1, padding=0,
            use_spectral_norm=use_spectral_norm, 
            ndim=dims, 
            bias=False
        )
            
    def forward(self, x):
        # 初始卷积
        x = self.init_conv(x)
        # features['init_conv'] = x
        
        # 中间层
        for i, layer in enumerate(self.layers):
            x = layer(x)
            # features[f'layer_{i}'] = x
        
        # 最终输出
        output = self.final_layer(x)
        # features['output'] = output
        
        return output, None #, features


@register_model('discriminator')
class DiscriminatorModel(BaseModel):
    """
    判别器模型实现，用于GAN训练
    可以单独使用，也可以作为其他GAN模型的组件
    """
    
    def __init__(self, 
                 in_channels: int = 1, 
                 channel_mult: List[int] = [64, 128, 256, 512], 
                 n_layers: int = 3,
                 disc_type: str = 'patch',  # 'patch' 或 'normal'
                 norm_type: str = 'instance',
                 act_type: str = 'leaky_relu',
                 use_spectral_norm: bool = True,
                 dims: int = 3,
                 lr: float = 0.0002,
                 beta1: float = 0.5,
                 max_epochs: Optional[int] = None,
                 min_lr: float = 0.00001,
                 is_train: bool = True,
                 device: str = 'cuda'):
        
        # 调用父类初始化
        super().__init__(
            is_train=is_train,
            device=device,
            lr=lr,
            beta1=beta1,
            max_epochs=max_epochs,
            min_lr=min_lr,
            loss_type='bce',  # 判别器通常使用BCE损失
            init_type='normal',
            init_gain=0.02
        )
        
        # 存储模型参数
        self.in_channels = in_channels
        self.channel_mult = channel_mult
        self.n_layers = n_layers
        self.disc_type = disc_type
        self.norm_type = norm_type
        self.act_type = act_type
        self.use_spectral_norm = use_spectral_norm
        self.dims = dims
        
        # 添加可视化名称
        self.visual_names = ['real_input', 'fake_input']
        
        # 设置模型
        self.setup()
    
    def initialize_networks(self):
        """初始化网络"""
        # 根据类型创建判别器
        if self.disc_type == 'patch':
            self.netD = PatchDiscriminator(
                in_channels=self.in_channels,
                channel_mult=self.channel_mult,
                n_layers=self.n_layers,
                norm_type=self.norm_type,
                act_type=self.act_type,
                use_spectral_norm=self.use_spectral_norm,
                dims=self.dims
            )
        else:  # 'normal'
            self.netD = Discriminator(
                in_channels=self.in_channels,
                channel_mult=self.channel_mult,
                norm_type=self.norm_type,
                act_type=self.act_type,
                use_spectral_norm=self.use_spectral_norm,
                dims=self.dims
            )
        
        # 初始化网络权重
        self.netD.apply(lambda m: weights_init(m, self.init_type, self.init_gain))
        
        # 更新网络字典
        self.networks = {
            'netD': self.netD
        }
    
    def initialize_optimizers(self):
        """初始化优化器和学习率调度器"""
        if self.is_train:
            # 创建参数列表
            params = self.netD.parameters()
            
            # 调用父类方法初始化优化器
            super().initialize_optimizers(params)
    
    def set_input(self, input_data):
        """设置输入数据"""
        self.real_input = input_data['real'].to(self.device)
        if 'fake' in input_data:
            self.fake_input = input_data['fake'].to(self.device)
        
        # 真实标签和假标签
        self.real_label = torch.ones((self.real_input.size(0), 1, 1, 1, 1) if self.dims == 3 else 
                                    (self.real_input.size(0), 1, 1, 1), 
                                    device=self.device) 
        self.fake_label = torch.zeros((self.real_input.size(0), 1, 1, 1, 1) if self.dims == 3 else 
                                     (self.real_input.size(0), 1, 1, 1),
                                     device=self.device)
    
    def forward(self):
        """前向传播"""
        # 判别真实样本
        self.pred_real = self.netD(self.real_input)
        
        # 如果有假样本，也对其进行判别
        if hasattr(self, 'fake_input'):
            self.pred_fake = self.netD(self.fake_input)
        
        return self.pred_real
    
    def backward_D_real(self):
        """真实样本的反向传播"""
        loss_D_real = self.criterion(self.pred_real, self.real_label)
        return loss_D_real
    
    def backward_D_fake(self):
        """假样本的反向传播"""
        if hasattr(self, 'pred_fake'):
            loss_D_fake = self.criterion(self.pred_fake, self.fake_label)
            return loss_D_fake
        return torch.tensor(0.0, device=self.device)
    
    def backward(self):
        """反向传播"""
        # 真实样本损失
        self.loss_D_real = self.backward_D_real()
        
        # 假样本损失
        self.loss_D_fake = self.backward_D_fake()
        
        # 总损失
        self.loss = (self.loss_D_real + self.loss_D_fake) * 0.5
        self.loss.backward()
        
        # 保存损失值以便记录
        self.losses = {
            'D_real': self.loss_D_real.item(),
            'D_fake': self.loss_D_fake.item(),
            'D_total': self.loss.item()
        }
    
    def get_current_visuals(self):
        """获取可视化结果"""
        visuals = {
            'real': self.real_input.detach()
        }
        if hasattr(self, 'fake_input'):
            visuals['fake'] = self.fake_input.detach()
        return visuals
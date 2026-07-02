import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.nn.utils.parametrizations import spectral_norm


def get_activation(activation_type):
    """返回激活函数。"""
    if activation_type == 'relu':
        return nn.ReLU()
    elif activation_type == 'leaky_relu':
        return nn.LeakyReLU(0.2)
    elif activation_type == 'elu':
        return nn.ELU()
    elif activation_type == 'silu':
        return nn.SiLU()
    elif activation_type == 'gelu':
        return nn.GELU()
    elif activation_type == 'none':
        return nn.Identity()
    else:
        raise ValueError(f"Unsupported activation type: {activation_type}")


def get_normalization(norm_type, channels, dims=3):
    """返回归一化层，支持2D和3D。"""
    if norm_type == 'batch':
        if dims == 2:
            return nn.BatchNorm2d(channels)
        elif dims == 3:
            return nn.BatchNorm3d(channels)
    elif norm_type == 'instance':
        if dims == 2:
            return nn.InstanceNorm2d(channels, eps = 1e-6, affine=False)
        elif dims == 3:
            return nn.InstanceNorm3d(channels, eps = 1e-6, affine=False)
    elif norm_type == 'layer':
        return nn.LayerNorm(channels)
    elif norm_type == 'group':
        return nn.GroupNorm(32, channels)
    elif norm_type == 'none':
        return nn.Identity()
    else:
        raise ValueError(f"Unsupported normalization type: {norm_type}")


def get_conv_layer(*args, ndim=3, use_spectral_norm=False, **kwargs):
    """返回适当维度的卷积层
    
    参数:
        *args: 传递给卷积层的位置参数
        ndim: 卷积层的维度，2为2D卷积，3为3D卷积，默认3
        use_spectral_norm: 是否使用谱归一化，默认False
        **kwargs: 传递给卷积层的关键字参数
    """
    if ndim == 2:
        if use_spectral_norm:
            return spectral_norm(nn.Conv2d(*args, **kwargs), eps=1e-04)
        else:
            return nn.Conv2d(*args, **kwargs)
    elif ndim == 3:
        if use_spectral_norm:
            return spectral_norm(nn.Conv3d(*args, **kwargs), eps=1e-04)
        else:
            return nn.Conv3d(*args, **kwargs)
    else:
        raise ValueError(f"Unsupported dimension: {ndim}")


def weights_init(net, init_type='xavier', init_gain=0.02):
    """ 
    Initialize network weights.
    :param net: is the network to be initialized
    :param init_type: is the name of an initialization method [normal | xavier | kaiming | orthogonal]
    :param init_gain: is scaling factor for [normal | xavier | orthogonal].
    """
    def init_func(m):
        classname = m.__class__.__name__
        
        # 初始化归一化层
        if classname.find('Norm') != -1:
            if hasattr(m, 'weight') and m.weight is not None:
                nn.init.normal_(m.weight.data, 1.0, init_gain)
            if hasattr(m, 'bias') and m.bias is not None:
                nn.init.constant_(m.bias.data, 0.0)
                
        # 初始化卷积层和线性层
        elif hasattr(m, 'weight') and (classname.find('Conv') != -1 or classname.find('Linear') != -1):
            if init_type == 'normal':
                nn.init.normal_(m.weight.data, 0.0, init_gain)
            elif init_type == 'xavier':
                nn.init.xavier_normal_(m.weight.data, gain=init_gain)
            elif init_type == 'kaiming':
                nn.init.kaiming_normal_(m.weight.data, a=0, mode='fan_in')
            elif init_type == 'orthogonal':
                nn.init.orthogonal_(m.weight.data, gain=init_gain)
            else:
                raise NotImplementedError(f"Initialization method {init_type} is not implemented")
                
            if hasattr(m, 'bias') and m.bias is not None:
                nn.init.constant_(m.bias.data, 0.0)
    
    # 应用初始化函数
    net.apply(init_func)
    return net


class ResBlock(nn.Module):
    """残差块，支持2D和3D输入"""
    def __init__(self, in_channels, out_channels=None, use_spectral_norm=False, 
                norm_type='instance', act_type='leaky_relu', dims=3):
        super().__init__()
        if out_channels is None:
            out_channels = in_channels
            
        # 卷积层
        self.conv1 = get_conv_layer(in_channels, out_channels, kernel_size=3, 
                                   padding=1, use_spectral_norm=use_spectral_norm, ndim=dims)
        self.conv2 = get_conv_layer(out_channels, out_channels, kernel_size=3, 
                                   padding=1, use_spectral_norm=use_spectral_norm, ndim=dims)
            
        # 归一化和激活
        self.norm1 = get_normalization(norm_type, out_channels, dims=dims)
        self.norm2 = get_normalization(norm_type, out_channels, dims=dims)
        self.act1 = get_activation(act_type)
        self.act2 = get_activation(act_type)
        
        # 残差连接
        if in_channels != out_channels:
            self.shortcut = get_conv_layer(in_channels, out_channels, kernel_size=1, 
                                          use_spectral_norm=use_spectral_norm, ndim=dims)
        else:
            self.shortcut = nn.Identity()
            
    def forward(self, x):
        residual = x
        
        out = self.conv1(x)
        out = self.norm1(out)
        out = self.act1(out)
        
        out = self.conv2(out)
        out = self.norm2(out)
        out = self.act2(out)
        
        out = out + self.shortcut(residual)
        return out


class UpBlock(nn.Module):
    """上采样块，支持2D和3D输入"""
    def __init__(self, in_channels, out_channels=None, use_spectral_norm=False, 
                norm_type='instance', act_type='leaky_relu', mode='bilinear', dims=3):
        super().__init__()
        
        # 如果out_channels为None，保持通道数不变
        if out_channels is None:
            out_channels = in_channels
        
        # 激活层
        self.act = get_activation(act_type)
        
        # 上采样层模式
        if dims == 2:
            self.upsample_mode = 'bilinear' if mode == 'trilinear' else mode
        else:
            self.upsample_mode = mode
        
        # 上采样层
        self.align_corners = False if self.upsample_mode != 'nearest' else None
        self.up = nn.Upsample(scale_factor=2, mode=self.upsample_mode, align_corners=self.align_corners)
        
        # 卷积层
        self.conv = get_conv_layer(in_channels, out_channels, kernel_size=3, 
                                  padding=1, use_spectral_norm=use_spectral_norm, ndim=dims, bias=False)
            
        # 归一化层
        # self.norm = get_normalization(norm_type, out_channels, dims=dims)
        
    def forward(self, x):
        x = self.act(x)
        x = self.up(x)
        x = self.conv(x)
        # x = self.norm(x)
        return x


class DownBlock(nn.Module):
    """下采样块，支持2D和3D输入"""
    def __init__(self, in_channels, out_channels=None, use_spectral_norm=False, 
                norm_type='instance', act_type='leaky_relu', dims=3):
        super().__init__()
        
        # 如果out_channels为None，保持通道数不变
        if out_channels is None:
            out_channels = in_channels
        
        # 卷积层 (步长为2实现下采样)
        self.conv = get_conv_layer(in_channels, out_channels, kernel_size=4, 
                                  stride=2, padding=1, use_spectral_norm=use_spectral_norm, ndim=dims, bias=False)
            
        # 归一化层
        self.norm = get_normalization(norm_type, out_channels, dims=dims)
        
        # 激活层
        self.act = get_activation(act_type)
        
    def forward(self, x):
        x = self.conv(x)
        x = self.norm(x)
        x = self.act(x)
        return x


class VAEBlock(nn.Module):
    """VAE编码块，用于处理隐变量"""
    def __init__(self, in_channels, latent_dim):
        super().__init__()
        self.fc_mu = nn.Linear(in_channels, latent_dim)
        self.fc_logvar = nn.Linear(in_channels, latent_dim)
        
    def forward(self, x):
        # 假设x是展平后的特征
        mu = self.fc_mu(x)
        logvar = self.fc_logvar(x)
        
        # 重参数化技巧
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        z = mu + eps * std
        
        return z, mu, logvar


class AdaIN(nn.Module):
    """自适应实例归一化，用于风格迁移，支持2D和3D"""
    def __init__(self, in_channels, style_dim, dims=3):
        super().__init__()
        self.dims = dims
        if dims == 2:
            self.instance_norm = nn.InstanceNorm2d(in_channels, affine=False)
        elif dims == 3:
            self.instance_norm = nn.InstanceNorm3d(in_channels, affine=False)
        else:
            raise ValueError(f"Unsupported dimension: {dims}")
            
        self.style_scale = nn.Linear(style_dim, in_channels)
        self.style_bias = nn.Linear(style_dim, in_channels)
        
    def forward(self, x, style):
        normalized = self.instance_norm(x)
        style_scale = self.style_scale(style)
        style_bias = self.style_bias(style)
        
        # 适应不同维度的扩展
        for _ in range(self.dims):
            style_scale = style_scale.unsqueeze(-1)
            style_bias = style_bias.unsqueeze(-1)
            
        return style_scale * normalized + style_bias
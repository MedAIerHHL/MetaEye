import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import os
from typing import Dict, Any, List, Tuple, Optional, Union
import logging

from loss.common_loss import get_loss_function
from . import register_model
from ._base_model import BaseModel
from .networks import ResBlock, UpBlock, DownBlock, weights_init, get_activation, get_conv_layer, get_normalization, AdaIN

logger = logging.getLogger(__name__)


class UNetEncoder(nn.Module):
    """UNet的编码器部分，包含多层下采样和特征提取，每个块的输出都会作为跳跃连接"""
    def __init__(self,
                 in_channels: int,            # 输入通道数，例如：1表示灰度图，3表示RGB图像
                 channel_mult: List[int],      # 隐藏层维度列表，例如：[64, 128, 256, 512]
                 norm_type: str = 'instance', # 归一化类型：'batch', 'instance', 'layer', 'group', 'none'
                 act_type: str = 'leaky_relu', # 激活函数：'relu', 'leaky_relu', 'elu', 'silu', 'gelu', 'none'
                 use_spectral_norm: bool = False, # 是否使用谱归一化，增强训练稳定性
                 dims: int = 3,              # 输入维度：2代表2D图像，3代表3D图像
                 num_res_blocks: int = 2):   # 每个阶段的ResBlock数量
        super().__init__()
        
        # 初始卷积层
        self.init_conv = get_conv_layer(
            in_channels, channel_mult[0], 
            kernel_size=3, padding=1, 
            use_spectral_norm=use_spectral_norm, 
            ndim=dims
        )
        
        # 编码器块
        self.encoder_blocks = nn.ModuleList()
        current_channels = channel_mult[0]
        
        # 为每个级别和每个残差块创建编码器块
        for i in range(len(channel_mult)):
            for j in range(num_res_blocks):
                block_layers = []
                
                # 除了第一级别的第一个块外，其余每级别的第一个块都进行下采样
                if i != 0 and j == 0:
                    block_layers.append(
                        DownBlock(
                            current_channels, 
                            current_channels, 
                            use_spectral_norm=use_spectral_norm,
                            norm_type=norm_type,
                            act_type=act_type,
                            dims=dims
                        )
                    )
                
                # 添加残差块
                block_layers.append(
                    ResBlock(
                        current_channels, 
                        channel_mult[i],
                        use_spectral_norm=use_spectral_norm,
                        norm_type=norm_type,
                        act_type=act_type,
                        dims=dims
                    )
                )
                current_channels = channel_mult[i]
                # 将块添加到编码器
                self.encoder_blocks.append(nn.Sequential(*block_layers))
        
        # 保存参数
        self.num_stages = len(channel_mult)
        self.num_res_blocks = num_res_blocks
        
    def forward(self, x):
        """前向传播，返回所有块的输出作为跳跃连接"""
        # 特征列表，存储所有编码器块的输出用于跳跃连接
        skip_features = []
        
        # 初始卷积
        x = self.init_conv(x)
        skip_features.append(x)  # 添加初始特征
        
        # 通过编码器块
        for block in self.encoder_blocks:
            x = block(x)
            skip_features.append(x)  # 添加每个块的输出作为跳跃连接
        
        # 返回最终特征和所有中间特征用于跳跃连接
        return x, skip_features


class EnhancedUNetEncoder(nn.Module):
    """增强版UNet编码器，将跳跃连接的特征上采样并拼接"""
    def __init__(self,
                 in_channels: int,            # 输入通道数
                 channel_mult: List[int],      # 隐藏层维度列表
                 latent_dim: Optional[int] = None,  # 潜在空间维度，如果不为None则向量化
                 norm_type: str = 'instance', 
                 act_type: str = 'leaky_relu',
                 use_spectral_norm: bool = False,
                 dims: int = 3,
                 num_res_blocks: int = 2):    # 每次下采样后的ResBlock数量
        super().__init__()
        
        # 所有处理模块按顺序组织
        self.blocks = nn.ModuleList()
        
        # 阶段1: 初始卷积层 + ResBlock (无下采样)
        # 初始卷积
        self.blocks.append(
            get_conv_layer(
                in_channels, channel_mult[0], kernel_size=3, padding=1, 
                use_spectral_norm=use_spectral_norm, dims=dims
            )
        )
        
        # 添加初始ResBlock(无下采样)
        for _ in range(num_res_blocks):
            self.blocks.append(
                ResBlock(
                    channel_mult[0], channel_mult[0], 
                    use_spectral_norm=use_spectral_norm,
                    norm_type=norm_type, 
                    act_type=act_type,
                    dims=dims
                )
            )
        
        # 阶段2~n: 下采样块 + ResBlock组合
        current_channels = channel_mult[0]
        
        # 记录每个阶段的起始索引，用于跳跃连接
        self.stage_indices = [0]  # 第一个阶段从索引0开始
        current_stage_idx = len(self.blocks)
        
        # 为每个通道多重数创建一个下采样+ResBlock组合
        for i in range(len(channel_mult) - 1):
            # 记录当前阶段的起始索引
            self.stage_indices.append(current_stage_idx)
            
            # 下采样块
            self.blocks.append(
                DownBlock(
                    current_channels, channel_mult[i + 1], 
                    use_spectral_norm=use_spectral_norm,
                    norm_type=norm_type, 
                    act_type=act_type,
                    dims=dims
                )
            )
            current_channels = channel_mult[i + 1]
            current_stage_idx += 1
            
            # 每个下采样后添加n个ResBlock
            for _ in range(num_res_blocks):
                self.blocks.append(
                    ResBlock(
                        current_channels, current_channels, 
                        use_spectral_norm=use_spectral_norm,
                        norm_type=norm_type, 
                        act_type=act_type,
                        dims=dims
                    )
                )
                current_stage_idx += 1
        
        # 保存参数
        self.num_stages = len(channel_mult)
        self.num_res_blocks = num_res_blocks
        self.channel_mult = channel_mult
        self.dims = dims
        self.latent_dim = latent_dim
        
        # 中间特征融合卷积 - 使用跳跃连接的特征总数
        total_channels = sum(channel_mult)
        self.fusion_conv = get_conv_layer(
            total_channels, channel_mult[-1], kernel_size=3, padding=1,
            use_spectral_norm=use_spectral_norm, dims=dims
        )
        self.fusion_norm = get_normalization(norm_type, channel_mult[-1], dims=dims)
        self.fusion_act = get_activation(act_type)
        
        # 如果需要向量化，添加全局池化和投影层
        self.use_vectorization = latent_dim is not None
        if self.use_vectorization:
            self.fc_mu = nn.Linear(channel_mult[-1], latent_dim)
            self.fc_logvar = nn.Linear(channel_mult[-1], latent_dim)
        
    def forward(self, x):
        features = {'input': x}
        
        # 存储每个阶段结束后的特征，用于跳跃连接
        skip_connections = []
        original_shapes = []  # 记录原始形状用于上采样
        
        # 第一阶段 (初始卷积+ResBlock)
        stage_start_idx = self.stage_indices[0]
        
        # 处理初始卷积
        x = self.blocks[stage_start_idx](x)
        features['init_conv'] = x
        
        # 处理第一阶段的ResBlock
        for i in range(stage_start_idx + 1, self.stage_indices[1]):
            x = self.blocks[i](x)
            features[f'stage0_res_{i-stage_start_idx-1}'] = x
        
        # 保存第一阶段的输出用于跳跃连接
        skip_connections.append(x)
        original_shapes.append(x.shape)
        
        # 处理剩余阶段 (下采样+ResBlock组合)
        for stage in range(1, self.num_stages):
            stage_start_idx = self.stage_indices[stage]
            
            # 下一个阶段的起始索引，如果是最后一个阶段则使用blocks的长度
            next_stage_idx = self.stage_indices[stage + 1] if stage < self.num_stages - 1 else len(self.blocks)
            
            # 下采样块
            x = self.blocks[stage_start_idx](x)
            features[f'stage{stage}_down'] = x
            
            # ResBlock处理
            for i in range(stage_start_idx + 1, next_stage_idx):
                x = self.blocks[i](x)
                features[f'stage{stage}_res_{i-stage_start_idx-1}'] = x
            
            # 保存当前阶段结束后的特征
            skip_connections.append(x)
            original_shapes.append(x.shape)
        
        # 对所有跳跃连接的特征进行上采样，使它们具有相同的空间维度
        target_shape = original_shapes[-1][2:]  # 获取最后一层的空间维度
        upsampled_features = []
        
        # 上采样并保存
        for i, feat in enumerate(skip_connections):
            if i < len(skip_connections) - 1:  # 跳过最后一个特征，它已经是目标大小
                # 创建适合2D或3D的上采样模式
                if self.dims == 2:
                    upsampled = F.interpolate(
                        feat, size=target_shape, mode='bilinear', align_corners=False
                    )
                else:  # dims == 3
                    upsampled = F.interpolate(
                        feat, size=target_shape, mode='trilinear', align_corners=False
                    )
                upsampled_features.append(upsampled)
                features[f'upsampled_feature_{i}'] = upsampled
            else:
                upsampled_features.append(feat)
        
        # 拼接所有上采样后的特征
        concat_features = torch.cat(upsampled_features, dim=1)
        features['concat_features'] = concat_features
        
        # 对拼接特征进行卷积处理
        fused_features = self.fusion_conv(concat_features)
        fused_features = self.fusion_norm(fused_features)
        fused_features = self.fusion_act(fused_features)
        features['fused_features'] = fused_features
        
        # 如果需要向量化处理
        if self.use_vectorization:
            # 全局平均池化
            if self.dims == 2:
                pooled = F.adaptive_avg_pool2d(fused_features, 1).view(fused_features.size(0), -1)
            else:  # dims == 3
                pooled = F.adaptive_avg_pool3d(fused_features, 1).view(fused_features.size(0), -1)
            
            features['pooled'] = pooled
            
            # 计算均值和对数方差
            mu = self.fc_mu(pooled)
            logvar = self.fc_logvar(pooled)
            
            features['mu'] = mu
            features['logvar'] = logvar
            
            # 采样
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            z = mu + eps * std
            
            features['z'] = z
            
            return fused_features, skip_connections, features, z, mu, logvar
        else:
            return fused_features, skip_connections, features

class BottleneckBlock(nn.Module):
    """UNet的中间瓶颈模块，连接编码器和解码器"""
    def __init__(self, 
                 channels: int,
                 norm_type: str = 'instance',
                 act_type: str = 'leaky_relu',
                 use_spectral_norm: bool = False,
                 dims: int = 3):
        super().__init__()
        
        self.res1 = ResBlock(
            channels, channels, 
            use_spectral_norm=use_spectral_norm,
            norm_type=norm_type, 
            act_type=act_type,
            dims=dims
        )
        
        self.res2 = ResBlock(
            channels, channels, 
            use_spectral_norm=use_spectral_norm,
            norm_type=norm_type, 
            act_type=act_type,
            dims=dims
        )
    
    def forward(self, x):
        features = {'input': x}
        
        x = self.res1(x)
        features['res1'] = x
        
        x = self.res2(x)
        features['res2'] = x
        
        return x, features

class UNetDecoder(nn.Module):
    """UNet的解码器部分，包含多层上采样和特征融合，使用编码器的所有特征作为跳跃连接"""
    def __init__(self,
                 out_channels: int,           # 输出通道数，例如：1表示灰度图，3表示RGB图像
                 channel_mult: List[int],      # 隐藏层维度列表，必须与编码器匹配
                 norm_type: str = 'instance', # 归一化类型
                 act_type: str = 'leaky_relu', # 激活函数
                 use_spectral_norm: bool = False, # 是否使用谱归一化
                 dims: int = 3,               # 输入维度：2代表2D图像，3代表3D图像
                 num_res_blocks: int = 2,     # 每个阶段的ResBlock数量
                 output_activation: str = 'tanh'): # 输出层激活函数
        super().__init__()
        
        # 从最深层到最浅层构建解码器
        reversed_channels = list(reversed(channel_mult))  # 反转通道列表，从最深层开始
        
        # 解码器块
        self.decoder_blocks = nn.ModuleList()
        current_channels = reversed_channels[0]
        
        # 计算编码器块的数量
        encoder_blocks_count = len(channel_mult) * num_res_blocks
        
        # 为每个级别和每个残差块创建解码器块
        for i in reversed(range(len(channel_mult))):
            for j in range(num_res_blocks):
                # 当前级别的目标通道数
                target_channels = channel_mult[i]
                
                # 解码器块
                dec_layers = []
                
                # 添加残差块，输入包括前一层的输出和对应的编码器特征
                # 因此输入通道数是当前通道数加上对应编码器特征的通道数
                dec_layers.append(
                    ResBlock(
                        current_channels + target_channels,  # 拼接后的通道数
                        target_channels,                     # 输出通道数
                        use_spectral_norm=use_spectral_norm,
                        norm_type=norm_type,
                        act_type=act_type,
                        dims=dims
                    )
                )
                current_channels = target_channels
                
                # 在最后一个残差块后，如果不是第一级别，进行上采样
                if i != 0 and j == num_res_blocks - 1:
                    dec_layers.append(
                        UpBlock(
                            current_channels,
                            current_channels,  # 保持通道数不变
                            use_spectral_norm=use_spectral_norm,
                            norm_type=norm_type,
                            act_type=act_type,
                            mode='bilinear' if dims == 2 else 'trilinear',
                            dims=dims
                        )
                    )
                
                # 将块添加到解码器
                self.decoder_blocks.append(nn.Sequential(*dec_layers))
        
        # 最终输出卷积层
        self.out_proj = nn.Sequential(
            get_conv_layer(
                channel_mult[0],  # 第一级别的通道数
                out_channels,
                kernel_size=3,
                padding=1,
                use_spectral_norm=use_spectral_norm,
                ndim=dims
            ),
            nn.Tanh() if output_activation == 'tanh' else
            nn.Sigmoid() if output_activation == 'sigmoid' else
            nn.Identity()
        )
        
        # 保存参数
        self.num_stages = len(channel_mult)
        self.num_res_blocks = num_res_blocks
    
    def forward(self, x, skip_features):
        """
        前向传播，融合所有编码器特征
        Args:
            x: 瓶颈层特征
            skip_features: 编码器所有块的特征，从浅到深排列
        """
        # 反转skip_features，使其从深到浅
        skip_features = list(reversed(skip_features))
        
        # 跳过第一个特征，因为它是瓶颈层的输出，已经作为x传入
        skip_idx = 0
        
        # 通过解码器块
        for block in self.decoder_blocks:
            # 拼接当前特征和对应的编码器特征
            skip_feature = skip_features[skip_idx]
            x = torch.cat([x, skip_feature], dim=1)
            
            # 通过当前解码器块
            x = block(x)
            
            # 更新skip索引
            skip_idx += 1
            if skip_idx >= len(skip_features):
                skip_idx = 0  # 重置，以防万一
        
        # 最终输出处理
        return self.out_proj(x), None

class EnhancedUNetDecoder(nn.Module):
    """具有AdaIN风格迁移功能的增强型UNet解码器，可用于条件生成"""
    def __init__(self,
                 out_channels: int,              # 输出通道数
                 channel_mult: List[int],         # 隐藏层维度列表
                 style_dim: int,                 # 条件向量维度
                 norm_type: str = 'instance',    # 归一化类型
                 act_type: str = 'leaky_relu',   # 激活函数
                 use_spectral_norm: bool = False,# 是否使用谱归一化
                 dims: int = 3,                  # 输入维度
                 num_res_blocks: int = 2,        # 每个阶段的ResBlock数量
                 output_activation: str = 'none'):# 输出激活函数
        super().__init__()
        
        # 从最深层到最浅层构建解码器
        reversed_channels = list(reversed(channel_mult))  # 反转通道列表,从最深层开始
        
        # 所有块按顺序排列
        self.blocks = nn.ModuleList()
        
        # 处理每个解码器阶段
        num_stages = len(reversed_channels)
        
        # 存储每个阶段的起始索引
        self.stage_indices = []
        current_stage_idx = 0
        
        # AdaIN层，用于风格迁移
        self.adain_layers = nn.ModuleList()
        
        for i in range(num_stages):
            # 记录当前阶段的起始索引
            self.stage_indices.append(current_stage_idx)
            
            # 当前通道数
            current_channels = reversed_channels[i]
            
            # 1. 添加AdaIN层，用于风格迁移
            self.adain_layers.append(
                AdaIN(current_channels, style_dim, dims=dims)
            )
            
            # 2. 添加ResBlock，维持原始通道数
            for _ in range(num_res_blocks):
                self.blocks.append(
                    ResBlock(
                        current_channels, current_channels,
                        use_spectral_norm=use_spectral_norm,
                        norm_type=norm_type,
                        act_type=act_type,
                        dims=dims
                    )
                )
                current_stage_idx += 1
            
            # 如果不是最后一个阶段，添加通道调整层（如果需要）和上采样层
            if i < num_stages - 1:
                next_channels = reversed_channels[i + 1]
                
                # 通道调整层（如果需要）
                if current_channels != next_channels:
                    self.blocks.append(
                        get_conv_layer(
                            current_channels,
                            next_channels,
                            kernel_size=1,
                            padding=0,
                            use_spectral_norm=use_spectral_norm, 
                            ndim=dims
                        )
                    )
                    current_stage_idx += 1
                    current_channels = next_channels
                
                # 上采样层（保持通道数不变）
                self.blocks.append(
                    UpBlock(
                        current_channels, 
                        current_channels,  # 保持通道数不变
                        use_spectral_norm=use_spectral_norm,
                        norm_type=norm_type,
                        act_type=act_type,
                        mode='bilinear' if dims == 2 else 'trilinear',
                        dims=dims
                    )
                )
                current_stage_idx += 1
        
        # 添加最终输出层
        self.final_conv = get_conv_layer(
            reversed_channels[-1], 
            out_channels, 
            kernel_size=3, 
            padding=1,
            use_spectral_norm=use_spectral_norm, 
            ndim=dims
        )
        
        # 输出激活函数
        if output_activation == 'tanh':
            self.output_act = nn.Tanh()
        elif output_activation == 'sigmoid':
            self.output_act = nn.Sigmoid()
        else:
            self.output_act = nn.Identity()
        
        # 保存参数
        self.num_stages = num_stages
        self.dim = dims

    def forward(self, x, skip_connections, condition=None):
        """
        前向传播，包含条件控制
        Args:
            x: 瓶颈层特征
            skip_connections: 编码器阶段的跳跃连接，从浅到深排列
            condition: 条件向量 [batch_size, style_dim]
        """
        features = {'input': x}
        
        # 处理每个阶段
        for stage in range(self.num_stages):
            stage_start_idx = self.stage_indices[stage]
            next_stage_idx = self.stage_indices[stage + 1] if stage < self.num_stages - 1 else len(self.blocks)
            
            # 先获取当前阶段对应的跳跃连接特征
            skip_idx = len(skip_connections) - stage - 1
            
            # 通过融合跳跃连接
            if stage > 0:  # 第一个阶段没有skip连接，因为它来自最深层
                x = torch.cat([x, skip_connections[skip_idx]], dim=1)
                features[f'stage{stage}_concat'] = x
                
                # 通过额外的卷积层处理拼接后的特征 - 保持通道数不变
                x = get_conv_layer(
                    x.size(1), x.size(1) // 2, 
                    kernel_size=3, padding=1, 
                    use_spectral_norm=False, 
                    ndim=x.dim() - 2
                )(x)
                features[f'stage{stage}_concat_conv'] = x
            
            # 使用AdaIN处理当前阶段的特征（如果有条件）
            if condition is not None:
                x = self.adain_layers[stage](x, condition)
                features[f'stage{stage}_adain'] = x
            
            # 通过当前阶段的所有模块
            for i in range(stage_start_idx, next_stage_idx):
                x = self.blocks[i](x)
                features[f'stage{stage}_block_{i-stage_start_idx}'] = x
        
        # 最终输出处理
        return x, features

class UNet(nn.Module):
    """
    CycleGAN生成器，基于UNet架构实现，每次下采样后和上采样前有多个ResBlock处理
    """
    def __init__(self, 
                 in_channels: int,
                 out_channels: int,
                 channel_mult: List[int],
                 norm_type: str = 'instance',
                 act_type: str = 'leaky_relu',
                 use_spectral_norm: bool = False,
                 dims: int = 3,
                 output_activation: str = 'tanh',
                 use_enhanced: bool = False, # This parameter doesn't seem to be used?
                 num_res_blocks: int = 2):
        super().__init__()
        
        # 创建编码器
        self.encoder = UNetEncoder(
            in_channels=in_channels, 
            channel_mult=channel_mult,
            norm_type=norm_type,
            act_type=act_type,
            use_spectral_norm=use_spectral_norm,
            dims=dims,
            num_res_blocks=num_res_blocks
        )
        
        # 创建中间瓶颈层
        self.bottleneck = BottleneckBlock(
            channels=channel_mult[-1],
            norm_type=norm_type,
            act_type=act_type,
            use_spectral_norm=use_spectral_norm,
            dims=dims
        )
        
        # 创建解码器
        self.decoder = UNetDecoder(
            out_channels=out_channels,
            channel_mult=channel_mult,
            norm_type=norm_type,
            act_type=act_type,
            use_spectral_norm=use_spectral_norm,
            dims=dims,
            output_activation=output_activation,
            num_res_blocks=num_res_blocks
        )
        
    def forward(self, x):
        # 编码器处理
        enc_out, skip_connections = self.encoder(x) # 10G
        
        # 中间瓶颈处理
        bottleneck_out, _ = self.bottleneck(enc_out) # Get features dict too
        
        # 解码器处理，融合跳跃连接
        output, _ = self.decoder(bottleneck_out, skip_connections) # 6G
        
        # Combine features into a dictionary
        all_features = {
            'bottleneck': bottleneck_out, # Store the tensor output of the bottleneck
            # Optionally add more detailed features if needed:
            # **{f'bottleneck_{k}': v for k, v in bottleneck_features.items()},
            # **{f'decoder_{k}': v for k, v in decoder_features.items()},
        }
        
        # Return the final output and the features dictionary
        return output, all_features

@register_model('unet')
class UNetModel(BaseModel):
    """
    UNet模型的包装类，继承自BaseModel，提供完整的训练和推理功能。
    可选择性地支持AMS功能，具体取决于配置。
    """
    def __init__(self, cfg):
        # --- Initialize Base Model ---
        # BaseModel now handles device, lr, betas, epochs, loss types, lambdas etc. from cfg
        super().__init__(cfg) 
        
        # --- UNet Specific Parameters ---
        # These are needed to build the UNet architecture
        self.in_channels = getattr(cfg.model, 'in_channels')
        # Default out_channels to in_channels if not specified
        self.out_channels = getattr(cfg.model, 'out_channels', self.in_channels) 
        self.channel_mult = getattr(cfg.model, 'channel_mult')
        self.norm_type = getattr(cfg.model, 'norm_type')
        self.act_type = getattr(cfg.model, 'act_type')
        self.use_spectral_norm = getattr(cfg.model, 'use_spectral_norm')
        self.dims = getattr(cfg.model, 'dims')
        self.output_activation = getattr(cfg.model, 'output_activation')
        self.num_res_blocks = getattr(cfg.model, 'num_res_blocks')
        
        # Visual names and Loss names are now handled dynamically by BaseModel __init__
        # based on the lambda values in cfg.trainer.loss
        
        # Example: BaseModel.__init__ will add 'con_bottleneck' to self.loss_names 
        # if cfg.trainer.loss.lambda_con_bottleneck > 0
        
        # Example: BaseModel.__init__ will add 'rec_A_anomaly' to self.visual_names
        # if any relevant AMS lambda (con_rec, sup, anomaly_rec) > 0

    def initialize_networks(self):
        """初始化UNet网络。"""
        # 创建UNet模型
        self.unet = UNet(
            in_channels=self.in_channels, 
            out_channels=self.out_channels,
            channel_mult=self.channel_mult,
            norm_type=self.norm_type,
            act_type=self.act_type,
            use_spectral_norm=self.use_spectral_norm,
            dims=self.dims,
            num_res_blocks=self.num_res_blocks,
            output_activation=self.output_activation
        ).to(self.device) # Ensure model is on the correct device upon creation
        
        # Add the network to the networks dictionary for BaseModel logic (saving, loading, etc.)
        self.networks['unet'] = self.unet
        
        self.init_weights_randomly()
        
    # initialize_optimizers is now handled by BaseModel.setup calling self.get_optimizer_parameters
    # initialize_loss_functions is now handled by BaseModel.setup
    
    # set_input is inherited from BaseModel, which handles real_A, real_A_anomaly, anomaly_mask

    def forward(self):
        """
        前向传播。
        处理正常图像 (self.real_A)。
        如果训练模式且任何AMS损失启用，则处理异常图像 (self.real_A_anomaly)。
        存储必要的输出 (rec_A, rec_A_anomaly, bottleneck features) 供损失计算使用。
        """
        # 1. Process Normal Input (Always required)
        if not hasattr(self, 'real_A'):
            raise RuntimeError("Input data not set. Call set_input() before forward().")
        
        # UNet forward now returns features dict
        self.rec_A, normal_features = self.unet(self.real_A) 
        
        
        # AMS
        if self.is_train and self.use_ams:
            
            # Store bottleneck feature if consistency loss is enabled
            if self.lambda_con_bottleneck > 0:
                # Extract bottleneck from the dictionary
                if 'bottleneck' in normal_features:
                    self.bottleneck_out_normal = normal_features['bottleneck']
                else:
                    logger.warning("'bottleneck' key not found in normal_features from UNet forward pass.")

            # 2. Process Anomaly Input (Only if training and any AMS loss is enabled)
            if not hasattr(self, 'real_A_anomaly'):
                # This should ideally be caught by set_input, but double-check
                raise RuntimeError("AMS is enabled, but real_A_anomaly is not available in forward pass.")
                
            # UNet forward now returns features dict
            self.rec_A_anomaly, anomaly_features = self.unet(self.real_A_anomaly)
            
            # Store bottleneck feature if consistency loss is enabled
            if self.lambda_con_bottleneck > 0:
                # Extract bottleneck from the dictionary
                if 'bottleneck' in anomaly_features:
                    self.bottleneck_out_anomaly = anomaly_features['bottleneck']
                else:
                    logger.warning("'bottleneck' key not found in anomaly_features from UNet forward pass.")
                    
        # Note: self.rec_A and potentially self.rec_A_anomaly, 
        # self.bottleneck_out_normal, self.bottleneck_out_anomaly are now set.
        # BaseModel.backward() will use these based on the enabled losses (lambdas > 0).
        
        # No need to call compute_losses_for_eval here.

    # forward_for_eval is inherited from BaseModel, which calls this forward method.
    # backward is inherited from BaseModel.
    # optimize_parameters is inherited from BaseModel.
    # get_current_losses, get_current_visuals etc. are inherited from BaseModel.
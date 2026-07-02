from math import nan
import os
import numpy as np
import pandas as pd
import SimpleITK as sitk
import torch
import random
from torch.utils.data import Dataset, DataLoader
from abc import ABC, abstractmethod
from .gen_anomaly import RectNoiseGenerator3D, PerlinNoiseGenerator3D, NoiseGenerator3D

# 类别标签定义
categories = {
    'NC': [1, 0],
    'PD': [0, 1],
    'AD': [0, 1],
}

class BaseDataset(Dataset, ABC):
    """
    基础数据集类
    包含通用的图像加载、预处理等功能
    """
    def __init__(
            self,
            img_size=None,
            resize_mode='padding',
            normalize=True,
    ):
        self.img_size = img_size
        self.resize_mode = resize_mode
        self.normalize = normalize
        self.data = []

    def __len__(self):
        return len(self.data)

    def _nearest_multiple(self, number, multiple):
        """将数字调整为最接近的multiple的倍数"""
        remainder = number % multiple
        if remainder == 0:
            return number
        else:
            return number + (multiple - remainder)

    def _load_and_resize_img(self, image_path, image_size, resize_mode):
        """加载并调整图像大小"""
        # 加载图像
        if 'ADNI' in image_path:
            image_path =  image_path.replace('.nii.gz', '_smoothed.nii.gz')
        image = sitk.ReadImage(image_path)
        originSize = image.GetSize()
        # print(originSize, image_path)
        image_array = sitk.GetArrayFromImage(image).astype(np.float32)

        # 确定输出大小
        if image_size is None:
            newSize = [self._nearest_multiple(originSize[0], 8),
                       self._nearest_multiple(originSize[1], 8),
                       self._nearest_multiple(originSize[2], 8)]
        else:
            newSize = image_size
        # 根据调整模式处理图像
        if resize_mode == 'interpolate' and originSize != newSize:
            # 使用插值调整大小
            newSpace = [osz * osp / nsz for osz, osp, nsz in zip(originSize, image.GetSpacing(), newSize)]
            resampler = sitk.ResampleImageFilter()
            resampler.SetOutputDirection(image.GetDirection())
            resampler.SetOutputOrigin(image.GetOrigin())
            resampler.SetSize(newSize)
            resampler.SetInterpolator(sitk.sitkLinear)
            resampler.SetOutputSpacing(newSpace)
            resampler.SetOutputPixelType(sitk.sitkFloat32)
            resized_img = resampler.Execute(image)
            resized_img_array = sitk.GetArrayFromImage(resized_img)
        elif resize_mode == 'padding':
            # 使用填充调整大小
            pad_value = image_array.min()
            padding = [
                (max(0, (newSize[i] - originSize[i]) // 2),
                 max(0, (newSize[i] - originSize[i] + 1) // 2)) for i in range(len(newSize))
            ]
            resized_img_array = np.pad(image_array, (padding[2], padding[1], padding[0]), 'constant', constant_values=pad_value)
        else:
            raise ValueError('Invalid resize mode')

        return resized_img_array, image

    def _normalize(self, image: torch.tensor, min_percentile: float = 0, max_percentile: float = 100):
        """
        规范化图像到[-1, 1]范围
        
        Returns:
            norm_image: 归一化后的图像 tensor
            min_value: 用于归一化的最小值（用于反归一化）
            max_value: 用于归一化的最大值（用于反归一化）
        """
        # 截断分位数范围外的值
        min_value = np.percentile(image.numpy(), np.max([0, min_percentile]))
        max_value = np.percentile(image.numpy(), np.min([100, max_percentile]))
        image = torch.clamp(image, min=min_value, max=max_value)
        
        # 规范化到[-1, 1]范围
        norm_image = (image - min_value) / (max_value - min_value)  # [0, 1]
        norm_image = torch.clamp(norm_image * 2 - 1, min=-1.0, max=1.0)  # [-1, 1]
        
        return norm_image, float(min_value), float(max_value)

    def _denormalize(self, norm_image: torch.Tensor, min_value: float, max_value: float):
        """
        将归一化图像反归一化到原始值域
        
        Args:
            norm_image: 归一化的图像 tensor (范围 [-1, 1])
            min_value: 原始图像的最小值
            max_value: 原始图像的最大值
            
        Returns:
            denorm_image: 反归一化后的图像 tensor
        """
        # 从 [-1, 1] 转换回 [0, 1]
        denorm_image = (norm_image + 1) / 2.0
        # 从 [0, 1] 转换回原始值域 [min_value, max_value]
        denorm_image = denorm_image * (max_value - min_value) + min_value
        
        return denorm_image

    @abstractmethod
    def __getitem__(self, index):
        pass

class UnpairedDataset(BaseDataset):
    """
    用于加载非配对数据集的类
    兼容原有代码，但添加了新的异常生成功能
    """
    def __init__(
            self,
            mode,
            data_A,
            data_B,
            is_paired='adapted',  # 'adapted', True, False
            img_size=None,
            resize_mode='interpolate',
            normalize=True,
            dim=3,
            use_anomaly=True,
            anomaly_type='rect',
            anomaly_params=None,
            anomaly_prob=1,
    ):
        super().__init__(img_size, resize_mode, normalize)
        
        self.data_dir_A = data_A['data_root']
        self.data_dir_B = data_B['data_root']
        self.A_paths = data_A['path_list']
        self.B_paths = data_B['path_list']
        self.is_paired_input = is_paired
        self.use_anomaly = use_anomaly
        self.anomaly_type = anomaly_type
        self.anomaly_prob = anomaly_prob
        
        # 根据异常类型设置默认参数
        if anomaly_type == 'rect':
            self.anomaly_params = {
                'foreground_mask_percentage': 50,
                'noise_type': 'poisson',
                'sample_rate': 4,
                'intensity': 1.0,
                'mean': 0.0,
                'std': 0.2,
                'num_rectangles': (3, 8),
                'min_size': 8,
                'max_size_ratio': 0.2,
                'transparency_range' : [0, 0.5],  # 透明度范围
            }
        else:  # 'perlin'
            self.anomaly_params = {
                'foreground_mask_percentage': 50,
                'noise_type': 'poisson',
                'sample_rate': 4,
                'perlin_scale': 0.05,
                'octaves': 6,
                'persistence': 0.5,
                'lacunarity': 2.0,
                'perlin_mask_percentage_range': [90, 98],
                'random_rotation': True,
                'transparency_range' : [0, 0.5],  
            }
            
        # 更新异常参数
        if anomaly_params:
            self.anomaly_params.update(anomaly_params)
        
        # 收集数据
        self._collect_data()
    
    def _collect_data(self):
        """收集数据路径和标签"""
        self.data = []
        
        # 提前过滤B_paths，获取有效的B路径列表
        self.valid_B_paths = []
        for path in self.B_paths:
            # 检查None和NaN
            if path is None or (isinstance(path, float) and np.isnan(path)):
                continue
                
            # 尝试确保是字符串类型
            try:
                path_str = str(path)
                self.valid_B_paths.append(path_str)
            except:
                continue
                
        if not self.valid_B_paths:
            raise ValueError("B_paths中没有有效的路径（过滤掉NaN和无效值后）")
        
        for path in self.A_paths:
            category = (path.split('/')[0] if '/' in path else path.split('\\')[1]).split('_')[0]  # 获取类别
            label = categories[category]
            img_id = path.split('/')[1] if '/' in path else path.split('\\')[1]
            img_name = f"{category}_{img_id}"
            paired_flag = None
            A_abs_path = os.path.join(self.data_dir_A, path)
            
            # 确定是否为paired数据
            is_paired = self.is_paired_input
            if is_paired == 'unpaired':
                paired_flag = False
                B_abs_path = os.path.join(self.data_dir_B, self._get_unpaired_img_path())
            elif is_paired == 'paired':
                paired_flag = True
                try:
                    B_abs_path = os.path.join(self.data_dir_B, self.B_paths[self.A_paths.index(path)])
                except (ValueError, IndexError):
                    raise ValueError(f"not found paired B path for {path}")
            elif is_paired == 'adapted':
                # 从路径中判断是否为paired数据
                path_prefix = path.split('/')[0] if '/' in path else path.split('\\')[0]
                if '_' in path_prefix:
                    pair_type = path_prefix.split('_')[1]
                    if pair_type == 'paired':
                        paired_flag = True
                        B_abs_path = os.path.join(self.data_dir_B, self.B_paths[self.A_paths.index(path)])
                    else:
                        paired_flag = False
                        B_abs_path = os.path.join(self.data_dir_B, self._get_unpaired_img_path())
            #         if pair_type == 'paired' and category == 'NC':
            #             paired_flag = True
            #         else:
            #             paired_flag = False
            #     else:
            #         raise ValueError(f"无法从路径 {path} 判断paired/unpaired状态")
            # elif is_paired == 'unpaired':
            #     paired_flag = False
            # elif is_paired == True:
            #     paired_flag = True
            
            # if paired_flag:
            #     # 如果是配对数据，获取对应的B路径
            #     try:
            #         B_abs_path = os.path.join(self.data_dir_B, self.B_paths[self.A_paths.index(path)])
            #     except (ValueError, IndexError):
            #         raise ValueError(f"找不到与 {path} 匹配的B路径")
            # else:
            #     # 否则随机选择一个B路径
            #     B_abs_path = os.path.join(self.data_dir_B, self._get_unpaired_img_path())
            
            # 检查文件是否存在
            if not os.path.exists(A_abs_path):
                raise ValueError(f"{A_abs_path} 不存在。")
            if B_abs_path is not None and not os.path.exists(B_abs_path):
                raise ValueError(f"{B_abs_path} 不存在。")
            
            self.data.append([A_abs_path, B_abs_path, label, img_name, paired_flag])
            
        # 随机打乱数据
        # random.shuffle(self.data)
    
    def _get_unpaired_img_path(self):
        """随机获取一个B路径"""
        if not self.valid_B_paths:
            raise ValueError("valid_B_paths列表为空，无法获取unpaired路径")
        
        # 从有效路径中随机选择
        index = np.random.randint(0, len(self.valid_B_paths))
        return self.valid_B_paths[index]
    
    def _create_anomaly_generator(self):
        """创建异常生成器"""
        if self.anomaly_type == 'rect':
            return RectNoiseGenerator3D(**self.anomaly_params)
        elif self.anomaly_type == 'perlin':
            return PerlinNoiseGenerator3D(**self.anomaly_params)
        else:
            raise ValueError(f"不支持的异常类型: {self.anomaly_type}")
    
    def __getitem__(self, index):
        """获取数据项，包括A和B图像"""
        # 加载图像和标签
        A_img_path, B_img_path, label, img_name, is_paired = self.data[index]
        
        # 加载并调整图像大小
        A_img_array, A_orig_img = self._load_and_resize_img(A_img_path, self.img_size, self.resize_mode)
        B_img_array, B_orig_img = self._load_and_resize_img(B_img_path, self.img_size, self.resize_mode)
        
        # 转换为Tensor
        A_img = torch.tensor(A_img_array, dtype=torch.float32).unsqueeze(0)
        B_img = torch.tensor(B_img_array, dtype=torch.float32).unsqueeze(0)
        
        # 规范化（同时获取min/max值）
        if self.normalize:
            A_img, A_min_val, A_max_val = self._normalize(A_img)
            B_img, B_min_val, B_max_val = self._normalize(B_img)
        else:
            # 如果不归一化，min/max就是实际的最小最大值
            A_min_val, A_max_val = float(A_img.min()), float(A_img.max())
            B_min_val, B_max_val = float(B_img.min()), float(B_img.max())
        
        # 初始化返回结果
        result = {
            'A_img': A_img,
            'B_img': B_img,
            'A_path': A_img_path,
            'B_path': B_img_path,
            'paired_flag': is_paired,
            'label': label,
            'img_name': str(img_name),
            'A_min_val': A_min_val,  # 添加A图像的最小值
            'A_max_val': A_max_val,  # 添加A图像的最大值
            'B_min_val': B_min_val,  # 添加B图像的最小值
            'B_max_val': B_max_val,  # 添加B图像的最大值
        }
        
        # 如果启用异常生成，处理异常
        if self.use_anomaly:
            # 准备异常标志和掩码
            A_anomaly_flag = random.random() < self.anomaly_prob
            B_anomaly_flag = random.random() < self.anomaly_prob
            
            # 根据需要创建异常生成器
            if A_anomaly_flag or B_anomaly_flag:
                generator = self._create_anomaly_generator()
            
            # 处理A图像的异常
            if A_anomaly_flag:
                # 将规范化的图像转换回[0,1]范围用于异常生成
                A_img_for_anomaly = (A_img + 1) / 2.0
                A_img_for_anomaly_np = A_img_for_anomaly.squeeze(0).numpy()
                
                # 生成异常
                A_anomaly_img, _, A_mask, _, _ = generator.generate_anomaly(A_img_for_anomaly_np)
                
                # 创建异常图像和掩码的Tensor
                A_anomaly_img_tensor = torch.tensor(A_anomaly_img, dtype=torch.float32).unsqueeze(0)
                A_mask_tensor = torch.tensor(A_mask, dtype=torch.float32).unsqueeze(0)
                
                # # 计算并打印异常区域的均值差异
                # diff = A_anomaly_img_tensor - A_img
                # mean_diff = (diff * A_mask_tensor).sum() / (A_mask_tensor.sum() + 1e-8)
                # print(f"A_img anomaly mean difference in mask: {mean_diff.item(), A_mask_tensor.sum().item()}")

                # 将异常图像和掩码添加到结果中
                result['A_anomaly'] = A_anomaly_img_tensor
                result['A_mask'] = A_mask_tensor
                result['A_anomaly_flag'] = torch.tensor([1.0], dtype=torch.float32)
            else:
                # 不生成异常
                result['A_anomaly'] = A_img.clone()  # 无异常时，异常图像就是原图
                result['A_mask'] = torch.zeros_like(A_img)
                result['A_anomaly_flag'] = torch.tensor([0.0], dtype=torch.float32)
                
            # 处理B图像的异常
            if B_anomaly_flag:
                # 将规范化的图像转换回[0,1]范围用于异常生成
                B_img_for_anomaly = (B_img + 1) / 2.0
                B_img_for_anomaly_np = B_img_for_anomaly.squeeze(0).numpy()
                
                # 生成异常
                B_anomaly_img, _, B_mask, _, _ = generator.generate_anomaly(B_img_for_anomaly_np)
                
                # 创建异常图像和掩码的Tensor
                B_anomaly_img_tensor = torch.tensor(B_anomaly_img, dtype=torch.float32).unsqueeze(0)
                B_mask_tensor = torch.tensor(B_mask, dtype=torch.float32).unsqueeze(0)
                
                # # 计算并打印异常区域的均值差异
                # diff = B_anomaly_img_tensor - B_img
                # mean_diff = (diff * B_mask_tensor).sum() / (B_mask_tensor.sum() + 1e-8)
                # print(f"B_img anomaly mean difference in mask: {mean_diff.item(), B_mask_tensor.sum().item()}")

                # 将异常图像和掩码添加到结果中
                result['B_anomaly'] = B_anomaly_img_tensor
                result['B_mask'] = B_mask_tensor
                result['B_anomaly_flag'] = torch.tensor([1.0], dtype=torch.float32)
            else:
                # 不生成异常
                result['B_anomaly'] = B_img.clone()  # 无异常时，异常图像就是原图
                result['B_mask'] = torch.zeros_like(B_img)
                result['B_anomaly_flag'] = torch.tensor([0.0], dtype=torch.float32)
        else:
            # 不使用异常生成功能
            result['A_anomaly'] = A_img.clone()
            result['B_anomaly'] = B_img.clone()
            result['A_mask'] = torch.zeros_like(A_img)
            result['B_mask'] = torch.zeros_like(B_img)
            result['A_anomaly_flag'] = torch.tensor([0.0], dtype=torch.float32)
            result['B_anomaly_flag'] = torch.tensor([0.0], dtype=torch.float32)
            
        return result
    
    def create_iterator(self, num):
        """创建数据迭代器"""
        while True:
            sample_loader = DataLoader(
                dataset=self,
                batch_size=num,
                drop_last=True,
                shuffle=True,
            )
            for item in sample_loader:
                yield item


class InfiniteSamplerWrapper(torch.utils.data.Sampler):
    """数据采样器包装类"""

    def __init__(self, data_source):
        self.num_samples = len(data_source)

    def __iter__(self):
        return iter(InfiniteSampler(self.num_samples))

    def __len__(self):
        return 2 ** 31


def InfiniteSampler(n):
    """无限数据采样器"""
    i = n - 1
    order = np.random.permutation(n)
    while True:
        yield order[i]
        i += 1
        if i >= n:
            order = np.random.permutation(n)
            i = 0


class AnomalyPETDataset(BaseDataset):
    """
    异常PET数据集类
    支持生成人工合成的异常
    """
    def __init__(
            self,
            data_A,
            img_size=None,
            resize_mode='interpolate',
            normalize=True,
            mode='NC',
            anomaly_type='rect',  # 'rect' or 'perlin'
            anomaly_params=None,
            anomaly_prob=1.0,   # 生成异常的概率
            return_mask=False,    # 是否返回异常掩码
    ):
        super().__init__(img_size, resize_mode, normalize)
        
        self.data_dir_A = data_A['data_root']
        self.A_paths = data_A['path_list']
        self.mode = mode
        self.anomaly_type = anomaly_type
        self.anomaly_prob = anomaly_prob
        self.return_mask = return_mask
        
        # 根据异常类型设置默认参数
        if anomaly_type == 'rect':
            self.anomaly_params = {
                'foreground_mask_percentage': 50,
                'noise_type': 'poisson',
                'sample_rate': 8,
                'intensity': 1.0,
                'mean': 0.0,
                'std': 0.2,
                'num_rectangles': (5, 10),
                'min_size': 8,
                'max_size_ratio': 0.2
            }
        else:  # 'perlin'
            self.anomaly_params = {
                'foreground_mask_percentage': 50,
                'noise_type': 'poisson',
                'sample_rate': 8,
                'perlin_scale': 0.05,
                'octaves': 6,
                'persistence': 0.5,
                'lacunarity': 2.0,
                'perlin_mask_percentage_range': [90, 98],
                'random_rotation': True,
                'transparency_range': [0,1] # 透明度范围
            }
        
        # 更新异常参数
        if anomaly_params:
            self.anomaly_params.update(anomaly_params)
            
        # 收集数据路径和标签
        self._collect_data()
        
    def _collect_data(self):
        """收集数据路径和标签"""
        self.data = []
        for path in self.A_paths:
            # 获取类别和标签
            category = self.mode
            label = categories[category]
            
            # 获取图像ID和名称
            img_id = path.split('/')[1] if '/' in path else path.split('\\')[1]
            img_name = f"{category}_{img_id}"
            
            # 获取图像完整路径
            A_abs_path = os.path.join(self.data_dir_A, path)
            
            # 检查文件是否存在
            if not os.path.exists(A_abs_path):
                raise ValueError(f"{A_abs_path} 不存在。")
            
            # 添加到数据列表
            self.data.append([A_abs_path, label, img_name])
            
        # 随机打乱数据
        random.shuffle(self.data)
    
    def _create_anomaly_generator(self):
        """创建异常生成器"""
        if self.anomaly_type == 'rect':
            return RectNoiseGenerator3D(**self.anomaly_params)
        elif self.anomaly_type == 'perlin':
            return PerlinNoiseGenerator3D(**self.anomaly_params)
        else:
            raise ValueError(f"不支持的异常类型: {self.anomaly_type}")
    
    def __getitem__(self, index):
        """获取数据项，包括原始图像和异常图像"""
        # 加载图像和标签
        img_path, label, img_name = self.data[index]
        img_array, original_img = self._load_and_resize_img(img_path, self.img_size, self.resize_mode)
        
        # 将图像转换为Tensor
        img = torch.tensor(img_array, dtype=torch.float32).unsqueeze(0)
        
        # 规范化图像（同时获取min/max值）
        if self.normalize:
            img, min_val, max_val = self._normalize(img)
        else:
            # 如果不归一化，min/max就是实际的最小最大值
            min_val, max_val = float(img.min()), float(img.max())
        
        # 决定是否生成异常
        generate_anomaly = random.random() < self.anomaly_prob
        
        # 准备返回结果
        result = {
            'original': img,
            'label': torch.tensor(label, dtype=torch.float32),
            'img_name': str(img_name),
            'path': img_path,
            'min_val': min_val,  # 添加图像的最小值
            'max_val': max_val,  # 添加图像的最大值
        }
        
        if generate_anomaly:
            # 创建异常生成器
            anomaly_generator = self._create_anomaly_generator()
            
            # 将规范化的图像转换回[0,1]范围用于异常生成
            img_for_anomaly = (img + 1) / 2.0
            img_for_anomaly_np = img_for_anomaly.squeeze(0).numpy()
            
            # 生成异常
            anomaly_img, anomaly_mask_img, mask, _, _ = anomaly_generator.generate_anomaly(img_for_anomaly_np)
            
            # 将异常图像转换为Tensor（已经是[-1,1]范围）
            anomaly_img_tensor = torch.tensor(anomaly_img, dtype=torch.float32).unsqueeze(0)
            mask_tensor = torch.tensor(mask, dtype=torch.float32).unsqueeze(0)
            
            # 将异常图像添加到结果中
            result['anomaly'] = anomaly_img_tensor
            result['anomaly_flag'] = torch.tensor([1.0], dtype=torch.float32)
            
            if self.return_mask:
                result['mask'] = mask_tensor
        else:
            # 不生成异常
            result['anomaly'] = img.clone()  # 无异常时，异常图像就是原图
            result['anomaly_flag'] = torch.tensor([0.0], dtype=torch.float32)
            
            if self.return_mask:
                result['mask'] = torch.zeros_like(img)
                
        return result
    
    def create_iterator(self, batch_size):
        """创建数据迭代器"""
        while True:
            sample_loader = DataLoader(
                dataset=self,
                batch_size=batch_size,
                drop_last=True,
                shuffle=True,
            )
            for item in sample_loader:
                yield item


# 测试代码
if __name__ == '__main__':
    print("测试UnpairedDataset...")
    
    # 设置示例数据
    data_A = {
        'data_root': '../data/PET_FDG_CFT',
        'path_list': ['NC-paired/36288/36288_FDG.img', 'NC-paired/32896/32896_FDG.img']
    }
    
    data_B = {
        'data_root': '../data/PET_FDG_CFT',
        'path_list': ['NC-paired/36288/36288_CFT.img', 'NC-paired/32896/32896_CFT.img']
    }
    
    # 创建数据集
    dataset = UnpairedDataset(
        data_A=data_A,
        data_B=data_B,
        is_paired='adapted',
        mode='NC',
        use_anomaly=True,
        anomaly_type='rect',
        anomaly_prob=0.8
    )
    
    # 测试数据加载
    sample = dataset[0]
    print(f"加载样本成功，样本包含键：{list(sample.keys())}")
    
    # 创建数据加载器
    dataloader = DataLoader(dataset, batch_size=2, shuffle=True)
    batch = next(iter(dataloader))
    print(f"批处理大小：{batch['A_img'].shape}")
    
    print("测试完成!")
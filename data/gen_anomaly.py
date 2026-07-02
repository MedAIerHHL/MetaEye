import os
import random
from abc import ABC, abstractmethod

import noise
import numpy as np
import torch
import SimpleITK as sitk
from scipy import ndimage
from scipy.ndimage import rotate


def lerp_np(a, b, t):
    """线性插值函数"""
    return a + t * (b - a)


def trilinear_interpolation(array: np.ndarray, new_shape: tuple):
    """三线性插值函数，将数组重采样到新的形状"""
    # 计算插值后的坐标网格
    x = np.linspace(0, array.shape[0] - 1, new_shape[0])
    y = np.linspace(0, array.shape[1] - 1, new_shape[1])
    z = np.linspace(0, array.shape[2] - 1, new_shape[2])
    x, y, z = np.meshgrid(x, y, z, indexing='ij')
    # 使用scipy的map_coordinates函数进行三线性插值
    interpolated_array = ndimage.map_coordinates(array, [x, y, z], order=1)
    return interpolated_array


def generate_3d_perlin_noise_np(
        shape: tuple,
        scale: float = 0.03,
        octaves: int = 6,
        persistence: float = 0.5,
        lacunarity: float = 2.0,
):
    """生成3D柏林噪声
    
    参数:
        shape: 噪声数组的形状
        scale: 噪声的缩放因子，较小的值会生成更平滑的噪声
        octaves: 噪声的八度数，越高越详细
        persistence: 每个八度的振幅如何变化
        lacunarity: 每个八度的频率如何变化
        
    返回:
        归一化到[0,1]范围的3D噪声数组
    """
    # 初始化一个空的3D numpy数组
    perlin_noise = np.zeros(shape)
    
    # 遍历数组的每个元素，并使用Perlin噪声函数生成噪声值
    for i in range(shape[0]):
        for j in range(shape[1]):
            for k in range(shape[2]):
                perlin_noise[i][j][k] = noise.pnoise3(
                    i * scale,
                    j * scale,
                    k * scale,
                    octaves=octaves,
                    persistence=persistence,
                    lacunarity=lacunarity,
                )
    
    # 将噪声值归一化到[0, 1]范围
    perlin_noise = (perlin_noise - np.min(perlin_noise)) / (np.max(perlin_noise) - np.min(perlin_noise))
    return perlin_noise


class NoiseGenerator3D(ABC):
    """3D噪声生成的抽象基类"""
    
    def __init__(
            self,
            foreground_mask_percentage=50,
            noise_type='poisson',
            sample_rate=8,
            intensity=1,
            mean=0,
            std=1,
            transparency_range=[0, 0.5]  # 透明度范围
    ):
        """
        初始化噪声生成器基类
        
        参数:
            foreground_mask_percentage: 前景掩码的百分比阈值
            noise_type: 噪声类型，可选'poisson'或'gaussian'
            sample_rate: 采样率，用于下采样噪声生成
            intensity: 泊松噪声的强度
            mean: 高斯噪声的均值
            std: 高斯噪声的标准差
        """
        self.foreground_mask_percentage = foreground_mask_percentage
        self.noise_type = noise_type
        self.sample_rate = sample_rate
        self.intensity = intensity
        self.mean = mean
        self.std = std
        self.transparency_range = transparency_range
    
    
    def generate_anomaly(self, img, get_mask_only=False):
        """生成异常区域
        
        参数:
            img: 输入图像
            get_mask_only: 是否只返回掩码
            
        返回:
            如果get_mask_only为True，则只返回掩码
            否则返回(异常图像, 异常掩码图像, 掩码)的元组
        """
        # 归一化图像到[-1,1]
        img = self._normalize_image(img)
        
        # 生成前景掩码
        foreground_mask = self.generate_foreground_mask(img, self.foreground_mask_percentage)
        
        # 生成特定类型的噪声掩码
        noise_mask, noise_mask_dict = self.generate_noise_mask(img.shape, foreground_mask)
        
        # 确保掩码在前景区域内
        mask = foreground_mask * noise_mask
        
        if get_mask_only:
            return mask
        
        # 生成异常源并应用到原图像
        anomaly_source_img, anoamly_source_dict  = self.generate_anomaly_source(img)
        anomaly_img, anomaly_mask_img = self.apply_anomaly(img, mask, anomaly_source_img, transparency_range = self.transparency_range)
        return anomaly_img, anomaly_mask_img, mask , noise_mask_dict, anoamly_source_dict

    def generate_foreground_mask(self, img, percentage):
        """生成目标前景掩码"""
        threshold = np.percentile(img, percentage)
        foreground_mask = img > threshold
        foreground_mask = foreground_mask.astype(np.float32)
        return foreground_mask
    
    @abstractmethod
    def generate_noise_mask(self, shape, foreground_mask):
        """生成噪声掩码，由子类实现具体策略"""
        pass

    def generate_anomaly_source(self, img):
        """生成异常源噪声"""
        anomaly_shape = img.shape
        noise_res = [i // self.sample_rate for i in anomaly_shape]
        
        # 根据指定类型生成噪声
        if self.noise_type == 'poisson':
            origin_noise = np.random.poisson(self.intensity, size=noise_res)
        elif self.noise_type == 'gaussian':
            origin_noise = np.random.normal(self.mean, self.std, size=noise_res)
        else:
            raise ValueError(f'不支持的噪声类型: {self.noise_type}，请使用 poisson 或 gaussian')
        
        # 将噪声上采样到目标大小
        noise = trilinear_interpolation(origin_noise, anomaly_shape)
        
        # 随机滚动噪声以增加变化
        roll_x = random.choice(range(anomaly_shape[0]))
        roll_y = random.choice(range(anomaly_shape[1]))
        roll_z = random.choice(range(anomaly_shape[2]))
        perturb_noise = np.roll(noise, shift=[roll_x, roll_y, roll_z], axis=[0, 1, 2])
        
        # 归一化噪声到[-1,1]
        perturb_noise = self._normalize_image(perturb_noise)
        return perturb_noise, {'origin_noise': origin_noise, 'up_sampled_noise': noise, 'perturb_noise': perturb_noise}
    
    def apply_anomaly(self, img, mask, anomaly_source_img, transparency_range=[0, 0.5]):
        """将异常源应用到图像"""
        # 随机选择透明度
        factor = np.random.uniform(*transparency_range)
        
        # 应用异常
        anomaly_mask_img = factor * (mask * anomaly_source_img) + (1 - factor) * (mask * img)
        anomaly_img = ((1 - mask) * img) + anomaly_mask_img
        
        # 归一化结果到[-1,1]
        # anomaly_img = self._normalize_image(anomaly_img)
        
        # # 归一化到[-1,1]用于某些模型输入
        # anomaly_img = anomaly_img * 2 - 1
        
        # 从异常图像中提取异常掩码区域
        anomaly_mask_img = anomaly_img * mask
        
        return anomaly_img, anomaly_mask_img

    def _normalize_image(self, img):
        """归一化图像到[-1,1]范围"""
        img = (img - np.min(img)) / (np.max(img) - np.min(img))
        img = img * 2 - 1
        return img


class RectNoiseGenerator3D(NoiseGenerator3D):
    """使用随机矩形区域生成噪声掩码的生成器"""
    
    def __init__(
            self,
            foreground_mask_percentage=50,
            noise_type='poisson',
            sample_rate=8,
            mean=0,
            std=0.2,
            num_rectangles=(1, 5),  # 矩形数量范围
            min_size=5,             # 最小尺寸
            max_size_ratio=0.2,      # 最大尺寸占比
            transparency_range = [0, 0.5], # 透明度范围
    ):
        """
        初始化矩形噪声生成器
        
        参数:
            num_rectangles: 生成矩形的数量范围(最小值, 最大值)
            min_size: 矩形的最小边长
            max_size_ratio: 矩形最大边长占图像对应维度的最大比例
        """
        super().__init__(
            foreground_mask_percentage=foreground_mask_percentage,
            noise_type=noise_type,
            sample_rate=sample_rate,
            mean=mean,
            std=std,
            transparency_range = transparency_range,
        )
        self.num_rectangles = num_rectangles
        self.min_size = min_size
        self.max_size_ratio = max_size_ratio

    def generate_noise_mask(self, shape, foreground_mask):
        """生成由多个随机矩形组成的噪声掩码"""
        mask = np.zeros(shape, dtype=np.float32)
        
        # 确定前景区域的边界
        fg_indices = np.where(foreground_mask > 0)
        if len(fg_indices[0]) == 0:  # 如果前景为空，返回空掩码
            return mask
            
        # 计算前景区域的边界
        d_min, d_max = np.min(fg_indices[0]), np.max(fg_indices[0])
        h_min, h_max = np.min(fg_indices[1]), np.max(fg_indices[1])
        w_min, w_max = np.min(fg_indices[2]), np.max(fg_indices[2])
        
        # 确定前景区域的大小
        d_range = d_max - d_min
        h_range = h_max - h_min
        w_range = w_max - w_min
        
        # 随机确定要生成的矩形数量
        num_rects = random.randint(self.num_rectangles[0], self.num_rectangles[1])
        
        for _ in range(num_rects):
            # 随机确定矩形尺寸，确保在前景区域内且不超过最大比例
            d_size = random.randint(self.min_size, max(self.min_size, int(d_range * self.max_size_ratio)))
            h_size = random.randint(self.min_size, max(self.min_size, int(h_range * self.max_size_ratio)))
            w_size = random.randint(self.min_size, max(self.min_size, int(w_range * self.max_size_ratio)))
            
            # 随机确定矩形起点，确保在前景区域内且矩形不会超出边界
            d_start = random.randint(d_min, max(d_min, d_max - d_size))
            h_start = random.randint(h_min, max(h_min, h_max - h_size))
            w_start = random.randint(w_min, max(w_min, w_max - w_size))
            
            # 在掩码中设置矩形区域为1
            mask[d_start:d_start+d_size, h_start:h_start+h_size, w_start:w_start+w_size] = 1.0
        
        # 确保掩码只在前景区域内
        mask = mask * foreground_mask
        
        return mask


class PerlinNoiseGenerator3D(NoiseGenerator3D):
    """使用Perlin噪声分布生成噪声掩码的生成器"""
    
    def __init__(
            self,
            foreground_mask_percentage=50,
            noise_type='poisson',
            sample_rate=4,
            intensity=10,
            perlin_scale=0.05,
            octaves=6,
            persistence=0.5,
            lacunarity=2.0,
            perlin_mask_percentage_range=[90, 98],
            random_rotation=True,
            transparency_range = [0, 0.5], # 透明度范围
    ):
        """
        初始化Perlin噪声生成器
        
        参数:
            perlin_scale: 柏林噪声的缩放比例
            octaves: 柏林噪声的八度数
            persistence: 柏林噪声的持续性参数
            lacunarity: 柏林噪声的间隙参数
            perlin_mask_percentage: 柏林噪声掩码的百分比阈值
            random_rotation: 是否应用随机旋转
        """
        super().__init__(
            foreground_mask_percentage=foreground_mask_percentage,
            noise_type=noise_type,
            sample_rate=sample_rate,
            intensity=intensity,
            transparency_range=transparency_range,
        )
        self.perlin_scale = perlin_scale
        self.octaves = octaves
        self.persistence = persistence
        self.lacunarity = lacunarity
        self.perlin_mask_percentage = np.abs(np.random.randint(*perlin_mask_percentage_range))
        self.random_rotation = random_rotation
    
    
    def generate_noise_mask(self, shape, foreground_mask):
        """生成基于柏林噪声的掩码"""
        # 生成柏林噪声
        perlin_noise = generate_3d_perlin_noise_np(
            shape=shape,
            scale=self.perlin_scale,
            octaves=self.octaves,
            persistence=self.persistence,
            lacunarity=self.lacunarity,
        )
        # 创建二值掩码
        perlin_noise_mask = np.where(
            perlin_noise > np.percentile(perlin_noise, self.perlin_mask_percentage), 
            1, 
            0
        )
        
        # 可选：应用随机旋转
        if self.random_rotation:
            angle = np.random.uniform(-90, 90)
            perlin_noise_mask = rotate(perlin_noise_mask, angle, axes=(1, 2), reshape=False)
        
        perlin_noise_mask = perlin_noise_mask.astype(np.float32)
        
        # 确保掩码只在前景区域内
        perlin_noise_mask = perlin_noise_mask * foreground_mask
        
        return perlin_noise_mask, {'perlin_noise': perlin_noise, 'perlin_noise_mask': perlin_noise_mask}


def save_volume(volume, output_path, reference_image=None):
    """保存体积数据为医学图像格式
    
    参数:
        volume: 要保存的体积数据
        output_path: 输出路径
        reference_image: 参考图像，用于复制元数据
    """
    volume_image = sitk.GetImageFromArray(volume)
    if reference_image is not None:
        volume_image.CopyInformation(reference_image)
    sitk.WriteImage(volume_image, output_path)


def add_noise_to_image_torch(image_tensor, noise_generator, device='cuda'):
    """将噪声添加到PyTorch张量图像
    
    参数:
        image_tensor: PyTorch张量图像
        noise_generator: 噪声生成器实例
        device: 计算设备
        
    返回:
        异常图像PyTorch张量
    """
    # 将图像从tensor转为numpy
    image_array = image_tensor.cpu().numpy()
    
    # 生成异常
    anomaly_img, anomaly_mask_img, mask = noise_generator.generate_anomaly(image_array)
    
    # 转换回PyTorch张量
    anomaly_img_tensor = torch.tensor(anomaly_img, dtype=torch.float32).to(device)
    
    return anomaly_img_tensor


# 测试代码
if __name__ == '__main__':
    # 设置seed
    seed = 1024
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    # 读取图像路径
    image_path = '../data/PET_FDG_CFT/NC_unpaired_FDG/36288/36288_FDG.img'
    # image_path exit or not
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"未找到图像文件: {image_path}")
    output_dir = os.path.dirname(image_path)
    test_output_dir = os.path.join(output_dir, 'noise_test')
    os.makedirs(test_output_dir, exist_ok=True)
    
    # 读取图像
    image = sitk.ReadImage(image_path)
    image_array = sitk.GetArrayFromImage(image)
    image_shape = image_array.shape
    
    # 归一化图像数据
    image_array = (image_array - np.min(image_array)) / (np.max(image_array) - np.min(image_array))
    image_array = image_array * 2 - 1
    
    # 保存原始图像
    save_volume(image_array, os.path.join(test_output_dir, 'original_image.nii.gz'), image)
    
    # # 测试矩形噪声生成器
    # rect_generator = RectNoiseGenerator3D(
    #     foreground_mask_percentage=50,
    #     noise_type='poisson',
    #     sample_rate=8,
    #     num_rectangles=(5, 10),
    #     min_size=8,
    #     max_size_ratio=0.2
    # )
    
    # # 生成矩形噪声异常
    # rect_anomaly_img, rect_anomaly_mask_img, rect_mask, _ = rect_generator.generate_anomaly(image_array)
    
    # # 保存矩形噪声结果
    # save_volume(rect_anomaly_img, os.path.join(test_output_dir, 'rect_anomaly.nii.gz'), image)
    # save_volume(rect_anomaly_mask_img, os.path.join(test_output_dir, 'rect_anomaly_mask.nii.gz'), image)
    # save_volume(rect_mask, os.path.join(test_output_dir, 'rect_mask.nii.gz'), image)
    
    # 测试Perlin噪声生成器
    perlin_generator = PerlinNoiseGenerator3D(
        foreground_mask_percentage=50,
        noise_type='poisson',
        sample_rate=4,
        intensity=10,
        perlin_scale=0.03,
        octaves=6,
        persistence=0.5,
        lacunarity=1.9,
        perlin_mask_percentage_range=[90, 98],
        random_rotation=False,
        transparency_range = [-0.5, 0.5], # 透明度范围
    )
    
    # 生成Perlin噪声异常
    perlin_anomaly_img, perlin_anomaly_mask_img, perlin_mask, noise_mask_dict, anoamly_source_dict = perlin_generator.generate_anomaly(image_array)
    
    # 保存Perlin噪声结果
    save_volume(perlin_anomaly_img, os.path.join(test_output_dir, 'perlin_anomaly.nii.gz'), image)
    save_volume(perlin_anomaly_mask_img, os.path.join(test_output_dir, 'perlin_anomaly_mask.nii.gz'), image)
    save_volume(perlin_mask, os.path.join(test_output_dir, 'perlin_mask.nii.gz'), image)
    # save_volume(perlin_anomaly_source_img, os.path.join(test_output_dir, 'perlin_anomaly_source.nii.gz'), image)
    save_volume(anoamly_source_dict['origin_noise'].astype(np.float64), os.path.join(test_output_dir, 'perlin_anomaly_source_origin.nii.gz'))
    save_volume(anoamly_source_dict['up_sampled_noise'].astype(np.float64),os.path.join(test_output_dir, 'perlin_anomaly_source_up_sampled.nii.gz'), image)
    save_volume(anoamly_source_dict['perturb_noise'], os.path.join(test_output_dir, 'perlin_anomaly_source_perturb.nii.gz'), image)
    save_volume(noise_mask_dict['perlin_noise'], os.path.join(test_output_dir, 'perlin_noise.nii.gz'), image)
    save_volume(noise_mask_dict['perlin_noise_mask'], os.path.join(test_output_dir, 'perlin_noise_mask.nii.gz'), image)
    print(f"处理完成。结果保存在: {test_output_dir}")
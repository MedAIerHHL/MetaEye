import argparse
from datetime import datetime
import logging
import math
import random
import os
import subprocess
import sys

import matplotlib.pyplot as plt
from pathlib import Path
import pandas as pd
import yaml
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, f1_score, confusion_matrix, roc_curve, roc_auc_score
from torch import nn as nn
from torch.optim import Adam, SGD, lr_scheduler
import torch.backends.cudnn as cudnn
from shutil import copyfile
from datetime import datetime
import cv2
import SimpleITK as sitk

# ----------------------------------------
#             Reproducibility
# ----------------------------------------
def setup_seed(seed=42):
    random.seed(seed)  # python seed
    # 设置python哈希种子，for certain hash-based operations (e.g., the item order in
    # a set or a dict）。seed为0的时候表示不用这个feature，也可以设置为整数。 有时候需要在终端执行，到脚本实行可能就迟了。
    os.environ['PYTHONHASHSEED'] = str(seed)
    # If you or any of the libraries you are using rely on NumPy,
    # 比如Sampling，或者一些augmentation。
    # 哪些是例外可以看https://pytorch.org/docs/stable/notes/randomness.html
    np.random.seed(seed)
    torch.manual_seed(seed)  # 为当前CPU设置随机种子。 pytorch官网倒是说(both CPU and CUDA)
    torch.cuda.manual_seed(seed)  # 为当前GPU设置随机种子
    torch.cuda.manual_seed_all(seed)  # 使用多块GPU时，均设置随机种子
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False  # 设置为True时，cuDNN使用非确定性算法寻找最高效算法
    torch.backends.cudnn.enabled = True  # pytorch使用CUDANN加速，即使用GPU加速


# ----------------------------------------
#          Data Type Conversion
# ----------------------------------------

def to_ndarray(tensor):
    """Converts a `torch.Tensor` to `numpy.ndarray`."""
    assert isinstance(tensor, torch.Tensor)
    return tensor.detach().cpu().numpy()

def to_tensor(array):
    """Converts a `numpy.ndarray` to `torch.Tensor`."""
    assert isinstance(array, np.ndarray)
    return torch.from_numpy(array).type(torch.FloatTensor).cuda()



# ----------------------------------------
#             YAML Parser
# ----------------------------------------

# yaml文件读取
def yaml_parser(yaml_path):
    with open(yaml_path, 'r') as file:
        opt = argparse.Namespace(**yaml.load(file.read(), Loader=yaml.FullLoader))
    opt.GLOBAL = argparse.Namespace(**opt.GLOBAL)
    opt.TRAIN = argparse.Namespace(**opt.TRAIN)
    opt.VAL = argparse.Namespace(**opt.VAL)
    opt.TEST = argparse.Namespace(**opt.TEST)
    opt.MODEL = argparse.Namespace(**opt.MODEL)
    opt.LOSS = argparse.Namespace(**opt.LOSS)
    opt.OPTIMIZER = argparse.Namespace(**opt.OPTIMIZER)

    return opt




# ----------------------------------------
#             dir setting
# ----------------------------------------
# 初始化设置
def init_setting(cfg, args):
    timestr = str(datetime.now().strftime('%Y_%m%d_%H%M'))
    experiment_dir = Path(cfg.GLOBAL.save_result_dir)
    experiment_dir.mkdir(exist_ok=True) # 保存实验结果的总目录
    experiment_dir = experiment_dir.joinpath(cfg.GLOBAL.exp_name)
    experiment_dir.mkdir(exist_ok=True)  # 每次实验的根目录
    experiment_dir = experiment_dir.joinpath(timestr)
    experiment_dir.mkdir(exist_ok=True)
    checkpoints_dir = experiment_dir.joinpath('checkpoints/')
    checkpoints_dir.mkdir(exist_ok=True)    # 保存模型的目录
    tensorboard_dir = experiment_dir.joinpath('tensorboard/')
    tensorboard_dir.mkdir(exist_ok=True)    # 保存日志的目录
    setting_dir = experiment_dir.joinpath('setting/')
    setting_dir.mkdir(exist_ok=True)            # 保存scr的目录

    copyfile(args.yaml, str(setting_dir) + '/' + os.path.basename(args.yaml))

    return experiment_dir, checkpoints_dir, tensorboard_dir




# ----------------------------------------
#                 Logging
# ----------------------------------------

# open the log file
def open_log(log_path, log_name = None):
    if not os.path.exists(log_path):
        os.makedirs(log_path)
    time_name = datetime.now().strftime('%Y-%m-%d-%H-%M-%S')
    if log_name is None:
        log_name = time_name
    else:
        log_name = log_name + '_' + time_name
    if os.path.isfile(os.path.join(log_path, '{}.log'.format(log_name))):
        os.remove(os.path.join(log_path, '{}.log'.format(log_name)))
    initLogging(os.path.join(log_path, '{}.log'.format(log_name)))

# Init for logging
def initLogging(logFilename):
    logging.basicConfig(level=logging.INFO,
                        format='[%(asctime)s-%(levelname)s] %(message)s',
                        datefmt='%y-%m-%d %H:%M:%S',
                        filename=logFilename,
                        filemode='w')
    console = logging.StreamHandler()
    console.setLevel(logging.INFO)
    formatter = logging.Formatter('[%(asctime)s-%(levelname)s] %(message)s')
    console.setFormatter(formatter)
    logging.getLogger('').addHandler(console)

#  logginge日志
class ConsoleLogger:
    def __init__(self, log_file):
        # 创建一个名为 console_logger 的 logger 对象
        self.console_logger = logging.getLogger("console_logger")
        self.console_logger.setLevel(logging.DEBUG)

        # 创建一个名为 console_handler 的控制台处理器对象，用于将日志输出到控制台
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(logging.DEBUG)

        # 创建一个名为 file_handler 的文件处理器对象，用于将日志写入到文件中
        file_handler = logging.FileHandler(log_file, mode="a")
        file_handler.setLevel(logging.DEBUG)

        # 创建一个日志格式化器对象
        formatter = logging.Formatter("%(message)s")

        # 将日志格式化器对象添加到文件处理器和控制台处理器对象中
        file_handler.setFormatter(formatter)
        console_handler.setFormatter(formatter)

        # 将控制台处理器对象和文件处理器对象添加到 logger对象中
        self.console_logger.addHandler(file_handler)

    def __enter__(self):
        # 重定向标准输出流和标准错误流
        self.original_stdout = sys.stdout
        self.original_stderr = sys.stderr
        sys.stdout = self
        sys.stderr = self
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        # 恢复标准输出流和标准错误流
        sys.stdout = self.original_stdout
        sys.stderr = self.original_stderr

    def write(self, message):
        # 将标准输出流和标准错误流的内容写入到日志中
        self.console_logger.debug(message.rstrip())

    def flush(self):
        # 确保所有日志都被写入到文件中
        for handler in self.console_logger.handlers:
            handler.flush()

# def logger(output_dir, log_file_name):
#     # 检查日志文件是否存在，如果不存在则创建
#     if not os.path.exists(output_dir):
#         os.makedirs(output_dir)
#     log_file = '{}.log'.format(log_file_name)
#     log_path = os.path.join(output_dir, log_file)
#     if not os.path.exists(log_path):
#         with open(log_path, "w"):
#             pass
#     return ConsoleLogger(log_path)

class Logger(object):
    def __init__(self, output_dir, log_file_name, stream=sys.stdout):
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
        log_file = '{}.log'.format(log_file_name)
        log_path = os.path.join(output_dir, log_file)

        self.terminal = stream
        self.log = open(log_path, 'a+')

    def __getattr__(self, attr):
        return getattr(self.terminal, attr)

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)

    def flush(self):
        pass

# def logger(result_dir, log_file_name):
#     type = sys.getfilesystemencoding()
#     # 记录正常的 print 信息
#     sys.stdout = Logger(result_dir, log_file_name, sys.stdout)
#     # 记录 traceback 异常信息
#     sys.stderr = Logger(result_dir, log_file_name, sys.stderr)




# ----------------------------------------
#                   Env
# ----------------------------------------

def get_envs():
    local_rank = int(os.getenv('LOCAL_RANK', -1))
    rank = int(os.getenv('RANK', -1))
    world_size = int(os.getenv('WORLD_SIZE', 1))
    return local_rank, rank, world_size

# GPU信息
def GPU_info(device):
    """
    Print GPU information for the specified device
    
    Args:
        device: torch.device object
    """
    if torch.cuda.is_available():
        logging.info(f'GPU is available')
        logging.info(f'Total GPU count: {torch.cuda.device_count()}')
        
        # Extract device index from the torch.device object
        if hasattr(device, 'index') and device.index is not None:
            device_idx = device.index
            logging.info(f'Using device: {device}')
            logging.info(f'Device name: {torch.cuda.get_device_name(device_idx)}')
            logging.info(f'Device memory: {torch.cuda.get_device_properties(device_idx).total_memory / 1024**3:.2f} GB')
        else:
            logging.info(f'Using device: {device}')
    else:
        logging.info(f'GPU is not available, using device: {device}')
    
    torch.cuda.empty_cache()



# early stop
class EarlyStopping():
    """
    Early stopping to stop the training when the loss does not improve after
    certain epochs.
    """
    def __init__(self, patience=5, min_delta=0):
        """
        :param patience: how many epochs to wait before stopping when loss is
               not improving
        :param min_delta: minimum difference between new loss and old loss for
               new loss to be considered as an improvement
        """
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = None
        self.early_stop = False
    def __call__(self, val_loss):
        if self.best_loss == None:
            self.best_loss = val_loss
        elif self.best_loss - val_loss > self.min_delta:
            self.best_loss = val_loss
            # reset counter if validation loss improves
            self.counter = 0
        elif self.best_loss - val_loss < self.min_delta:
            self.counter += 1
            print(f"INFO: Early stopping counter {self.counter} of {self.patience}")
            if self.counter >= self.patience:
                print('INFO: Early stopping')
                self.early_stop = True



# ----------------------------------------
#               Save Results
# ----------------------------------------

def save_model(net, net_name, save_path):
    if not os.path.exists(save_path):
        os.makedirs(save_path)
    model_name = os.path.join(save_path, net_name)
    net = net.module if isinstance(net, torch.nn.DataParallel) else net
    torch.save({'model': net.state_dict()}, model_name)

# def save_model(model, checkpoints_dir, cur_iter, net_name, best=False):
#     if best:
#         save_path = os.path.join(checkpoints_dir, '{}_best.pth'.format(net_name))
#     else:
#         save_path = os.path.join(checkpoints_dir, '{}_iter_{}.pth'.format(net_name, cur_iter))
#     model = model.module if isinstance(model, torch.nn.DataParallel) else model
#     torch.save({
#         'iter': cur_iter,
#         'model_state_dict': model.state_dict(),
#     }, save_path)
#     logging.info('INFO: Save model to {}'.format(save_path))

# def load_model(model, checkpoints_dir, net_name, best = False, optimizer=None, **kwargs):
#     if best:
#         load_path = os.path.join(checkpoints_dir, '{}_best.pth'.format(net_name))
#     else:
#         load_path = os.path.join(checkpoints_dir, '{}_iter_{}.pth'.format(net_name, kwargs['cur_iter']))
#     if not os.path.exists(load_path):
#         logging.info('WARNING: No checkpoint found at {}'.format(load_path))
#         return model, optimizer, 0
#     checkpoint = torch.load(load_path)
#     model.load_state_dict(checkpoint['model_state_dict'])
#     cur_iter = checkpoint['iter']
#     logging.info('INFO: Load model from {}'.format(load_path))
#     if optimizer is not None:
#         optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
#         logging.info('INFO: Load optimizer from {}'.format(load_path))
#     cur_iter = checkpoint['iter']
#     return model, optimizer, cur_iter

def load_model(process_net, pretrained_file):
    pretrained_dict = torch.load(pretrained_file)['model']
    process_net.load_state_dict(pretrained_dict)
    return process_net

def save_vol_image(vol_img, img_name, save_path, denormalize=True, spacing=1.0, **kwargs):
    """
    Save volume image to file.
    
    Args:
        vol_img (torch.Tensor): Volume image tensor.
        img_name (str): Image name.
        save_path (str): Save directory.
        denormalize (bool or None): Whether to denormalize.
        spacing (float): Spacing for the image if ref_img is not provided.
        **kwargs: Additional arguments, e.g., 'min', 'max', 'ref_img'.
    """
    # Create save path
    if not os.path.exists(save_path):
        os.makedirs(save_path)
    
    # Ensure extension
    if not img_name.endswith('.nii') and not img_name.endswith('.nii.gz'):
        img_name += '.nii'
        
    file_path = os.path.join(save_path, img_name)

    # Denormalization [-1, 1] --> [0, 1]/[min, max]
    if denormalize:
        if kwargs.get('min', None) is not None and kwargs.get('max', None) is not None:
            # Map from [-1, 1] to [min, max]
            # First to [0, 1]: (x + 1) / 2
            # Then to [min, max]: x * (max - min) + min
            # The provided code seems to use a map function which is not standard python map.
            # Assuming standard denormalization logic here based on previous context:
            vol_img = (vol_img + 1) / 2.0
            vol_img = vol_img * (kwargs.get('max') - kwargs.get('min')) + kwargs.get('min')
            vol_img = torch.clamp(vol_img, min=kwargs.get('min'), max=kwargs.get('max'))
        else:
            vol_img = torch.clamp((vol_img + 1) / 2, min=0.0, max=1.0)
    elif denormalize is None:
        vol_img = vol_img
    else:
        # denormalize is False (or other value treated as False but not None)
        # Assuming input is already in target range or just clamping to [0, 1]
        vol_img = torch.clamp(vol_img.clone(), min=0.0, max=1.0)

    # Tensor --> SimpleITK Image
    if isinstance(vol_img, torch.Tensor):
        vol_img_np = vol_img.squeeze().detach().cpu().numpy()
    else:
        vol_img_np = vol_img
        
    dims = len(vol_img_np.shape)
    if dims == 3:
        # Note: SimpleITK expects [z, y, x] (D, H, W), which matches numpy order for 3D
        # But sometimes we need to reverse axes depending on how data was loaded.
        # The provided snippet uses [:, :, :] which implies no reversal.
        # Previous code used [:, ::-1, :] for Y-flip. 
        # I will stick to the provided snippet: out_img = sitk.GetImageFromArray(vol_img_np[:, :, :])
        out_img = sitk.GetImageFromArray(vol_img_np)
        
        if kwargs.get('ref_img', None) is not None:
            # out_img.CopyInformation(kwargs.get('ref_img', None))
            ref_img = kwargs.get('ref_img')
            out_img.SetSpacing(ref_img.GetSpacing())
            out_img.SetDirection(ref_img.GetDirection())
            out_img.SetOrigin(ref_img.GetOrigin())
        else:
            spacings = (spacing, spacing, spacing)
            out_img.SetSpacing(spacings)
    elif dims == 2:
        out_img = sitk.GetImageFromArray(vol_img_np)
        if kwargs.get('ref_img', None) is not None:
            ref_img = kwargs.get('ref_img')
            out_img.CopyInformation(ref_img)
        else:
            spacings = (spacing, spacing)
            out_img.SetSpacing(spacings)

    # Save image
    sitk.WriteImage(out_img, file_path)


def get_error_map(gt_images, pred_images, norm_type=None):
    """
    计算预测图像与真实图像之间的误差图
    
    参数:
        pred_images (torch.Tensor): 预测图像，形状为[B, ...]
        gt_images (torch.Tensor): 真实图像，形状同pred_images
        norm_type (str): 归一化类型
            - "absolute": 绝对误差归一化到[-1, 1]
            - "relative": 相对误差归一化到[-1, 1]
            - None: 不进行归一化，直接返回gt - pred
            
    返回:
        torch.Tensor: 误差图张量，形状同输入
    """
    batch_size = gt_images.shape[0]
    error_map_list = []
    
    for i in range(batch_size):
        # 计算基本误差
        error_map = gt_images[i] - pred_images[i]
        
        # 根据归一化类型处理误差图
        if norm_type == "absolute":
            # 计算绝对误差并归一化到[-1, 1]范围
            error_map = torch.abs(error_map)
            if error_map.max() > error_map.min():  # 避免除零
                error_map_norm = (error_map - error_map.min()) / (error_map.max() - error_map.min())  # [0, 1]
                error_map_norm = torch.clamp(error_map_norm * 2 - 1, min=-1, max=1)  # [-1, 1]
            else:
                error_map_norm = torch.zeros_like(error_map)
        elif norm_type == "relative":
            # 计算相对误差并归一化到[-1, 1]范围
            end_value = torch.abs(error_map).max()
            if end_value > 0:  # 避免除零
                error_map_norm = (error_map + end_value) / (end_value * 2)
                error_map_norm = torch.clamp(error_map_norm * 2 - 1, min=-1, max=1)  # [-1, 1]
            else:
                error_map_norm = torch.zeros_like(error_map)
        else:
            # 不进行归一化
            error_map_norm = error_map
            
        error_map_list.append(error_map_norm)
        
    # 将所有误差图堆叠并移至GPU
    return torch.stack(error_map_list).cuda()

# ...existing code...

# ----------------------------------------
#              cutoff
# ----------------------------------------
# cutoff 选择
def find_best_pr_auc_cutoff(pred_proba, test_label):
    best_pr_auc = 0
    best_cutoff = 0
    for cutoff in np.linspace(0, 1, 100):
        pred = (pred_proba[:,1] > cutoff).astype(int)
        pr_auc = average_precision_score(test_label, pred_proba[:,1])
        if pr_auc > best_pr_auc:
            best_pr_auc = pr_auc
            best_cutoff = cutoff
    return best_pr_auc, best_cutoff

def find_best_f1_score_cutoff(pred_proba, test_label):
    best_f1_score = 0
    best_cutoff = 0
    for cutoff in np.linspace(0, 1, 100):
        pred = (pred_proba[:,1] > cutoff).astype(int)
        f1 = f1_score(test_label, pred)
        if f1 > best_f1_score:
            best_f1_score = f1
            best_cutoff = cutoff
    return best_f1_score, best_cutoff

def find_best_youden_index_cutoff(pred_proba, test_label):
    best_youden_index = 0
    best_cutoff = 0
    fpr, tpr, thres = roc_curve(test_label, pred_proba)
    sum_ = [tpr[i] - fpr[i] for i in range(len(thres))]
    idx = np.argmax(np.array(sum_))
    best_youden_index = idx
    best_cutoff = thres[idx]
    return best_youden_index, best_cutoff

def find_default_cutoff(pred_proba, test_label):
    return None, 0.5

def find_best_cutoff(cfg):
    if cfg.GLOBAL.cutoff_way == 'pr-auc':
        cutoff_function = find_best_pr_auc_cutoff
    elif cfg.GLOBAL.cutoff_way == 'youden-index':
        cutoff_function = find_best_youden_index_cutoff
    elif cfg.GLOBAL.cutoff_way == 'f1-score':
        cutoff_function = find_best_f1_score_cutoff
    elif cfg.GLOBAL.cutoff_way == 'default':
        cutoff_function = find_default_cutoff
    else:
        cutoff_function = None
        print('Warning: unknown cutoff function.')
        sys.exit(0)
    return cutoff_function



# 模型参数
def get_parameter_number(model):
    total_num = sum(p.numel() for p in model.parameters())
    trainable_num = sum(p.numel() for p in model.parameters() if p.requires_grad)
    info = f'Total : {str(total_num / 1000 ** 2)} M, Trainable: {str(trainable_num / 1000 ** 2)} M'
    return info


def read_split_data(cfg, mode):
    # 遍历文件夹，一个文件夹对应一个类别
    classes = [cla for cla in os.listdir(cfg.GLOBAL.TRAIN_DIR)]
    # 排序，保证顺序一致
    classes.sort()
    # 生成类别名称以及对应的数字索引
    class_indices = dict((k, v) for v, k in enumerate(classes))

    images_path = []
    images_label = []
    every_class_num = []
    
    if mode == 'train':
        for cla in classes:
            train_cla_path = os.path.join(cfg.GLOBAL.TRAIN_DIR, cla)
            images = [os.path.join(cfg.GLOBAL.TRAIN_DIR, cla, i) for i in os.listdir(train_cla_path)]
            image_class = class_indices[cla]
            every_class_num.append(len(images)) # 记录每个类别下的图片个数
            for img_path in images:
                images_path.append(img_path)
                images_label.append(image_class)
    elif mode == 'val':
        for cla in classes:
            val_cal_path = os.path.join(cfg.GLOBAL.VAL_DIR, cla)
            # 遍历获取supported支持的所有文件路径
            images = [os.path.join(cfg.GLOBAL.VAL_DIR, cla, i) for i in os.listdir(val_cal_path)]
            # 获取该类别对应的索引
            image_class = class_indices[cla]
            # 记录该类别的样本数量
            every_class_num.append(len(images))
            for img_path in images:
                images_path.append(img_path)
                images_label.append(image_class)

    return every_class_num, images_path, images_label


def plot_image(num_classes, every_class_num, experiment_dir, mode):

    plt.bar(range(len(num_classes)), every_class_num, align='center')
    # 将横坐标0,1,2,3,4替换为相应的类别名称
    plt.xticks(range(len(num_classes)), num_classes)
    # 在柱状图上添加数值标签
    for i, v in enumerate(every_class_num):
        plt.text(x=i, y=v + 5, s=str(v), ha='center')
    # 设置x坐标
    if mode == 'train':
        plt.xlabel('train image class')
    elif mode == 'val':
        plt.xlabel('val image class')
    # 设置y坐标
    plt.ylabel('number of images')
    # 设置柱状图的标题
    plt.title('class distribution')
    if mode == 'train':
        plt.savefig(os.path.join(experiment_dir, 'train_dataset.png'))
        plt.close()
    elif mode == 'val':
        plt.savefig(os.path.join(experiment_dir, 'val_dataset.png'))
        plt.close()


def build_scheduler(optimizer, cfg):
    epochs = cfg.GLOBAL.EPOCH_NUM
    if cfg.OPTIMIZER.LR_NAME == 'linear_lr':
        lf = lambda x: (1 - x / (epochs - 1)) * (1.0 - cfg.OPTIMIZER.LR_LRF) + cfg.OPTIMIZER.LR_LRF 
    elif cfg.OPTIMIZER.LR_NAME == 'cosine_lr':
        lf = lambda x: ((1 - math.cos(x * math.pi / epochs)) / 2) * (1.0 - cfg.OPTIMIZER.LR_LRF) + cfg.OPTIMIZER.LR_LRF

    scheduler = lr_scheduler.LambdaLR(optimizer, lr_lambda=lf)  # plot_lr_scheduler(optimizer, scheduler, epochs)
    return scheduler


def build_optimizer(model, cfg, logger):
    g0, g1, g2 = [], [], []  # optimizer parameter groups
    for v in model.modules():
        if hasattr(v, 'bias') and isinstance(v.bias, nn.Parameter):  # bias
            g2.append(v.bias)
        if isinstance(v, nn.BatchNorm2d):  # weight (no decay)
            g0.append(v.weight)
        elif hasattr(v, 'weight') and isinstance(v.weight, nn.Parameter):  # weight (with decay)
            g1.append(v.weight)

    if cfg.OPTIMIZER.NAME == "Adam":
        optimizer = Adam(g0, lr=cfg.OPTIMIZER.LEARNING_RATE, 
                               betas=[cfg.OPTIMIZER.BETA1, cfg.OPTIMIZER.BETA2])
        optimizer.add_param_group({'params': g1, 'weight_decay': cfg.OPTIMIZER.WEIGHT_DECAY})  # add g1 with weight_decay
        optimizer.add_param_group({'params': g2})  # add g2 (biases)
    elif cfg.OPTIMIZER.NAME == "SGD":
        optimizer = SGD(g0, lr=cfg.OPTIMIZER.LEARNING_RATE, 
                        momentum=cfg.OPTIMIZER.MOMENTUM, 
                        nesterov=cfg.OPTIMIZER.NESTEROV)
        optimizer.add_param_group({'params': g1, 'weight_decay': cfg.OPTIMIZER.WEIGHT_DECAY})  # add g1 with weight_decay
        optimizer.add_param_group({'params': g2})  # add g2 (biases)
    logger.info(f"{'optimizer:'} {type(optimizer).__name__} with parameter groups "
                f"{len(g0)} weight, {len(g1)} weight (no decay), {len(g2)} bias")
    del g0, g1, g2

    return optimizer


def weights_init(net, init_type: str='xavier', init_gain: float=0.02):
    """ Initialize network weights.
    :param net: is the network to be initialized
    :param init_type: is the name of an initialization method [normal | xavier | kaiming | orthogonal]
    :param init_gain: is scaling factor for [normal | xavier | orthogonal].
    """
    def init_func(m):
        classname = m.__class__.__name__

        if classname.find('Norm3d') != -1:
            # Weight
            if hasattr(m, 'weight') and m.weight is not None:
                nn.init.normal_(m.weight.data, 1.0, init_gain)
            # Bias
            if hasattr(m, 'bias') and m.bias is not None:
                nn.init.constant_(m.bias.data, 0.0)

        elif hasattr(m, 'weight') and classname.find('Conv') != -1 or classname.find('Linear') != -1:
            # Weight
            if init_type == 'normal':
                nn.init.normal_(m.weight.data, 0.0, init_gain)
            elif init_type == 'xavier':
                nn.init.xavier_normal_(m.weight.data, gain=init_gain)
            elif init_type == 'kaiming':
                nn.init.kaiming_normal_(m.weight.data, a=0, mode='fan_in')
            elif init_type == 'orthogonal':
                nn.init.orthogonal_(m.weight.data, gain=init_gain)
            else:
                m.reset_parameters()
            # Bias
            if hasattr(m, 'bias') and m.bias is not None:
                nn.init.constant_(m.bias.data, 0.0)

    # Apply the initialization function
    net.apply(init_func)

# ...existing code...

def get_anomaly_scores(error_maps, score_types=None, topk=10):
    """
    Compute various anomaly detection scores from error maps
    
    Args:
        error_maps: Error maps tensor of shape [B, C, D, H, W]
        score_types: List of score types to compute ('max', 'mean', etc.)
        topk: Number of top values to use for topk metrics
    
    Returns:
        Dict of score dictionaries for each type
    """
    if score_types is None:
        score_types = ['max', 'max_topk', 'min', 'min_topk', 'mean', '|mean|', '|mean|^2','range', 'range_topk']
    
    batch_size = error_maps.shape[0]
    scores = {}
    indices = {}
    
    # Initialize score dictionaries
    for score_type in score_types:
        scores[score_type] = {}
    
    # Initialize index dictionaries
    index_types = ['max', 'min']
    for index_type in index_types:
        indices[index_type] = {}
    
    # Compute scores for each sample in the batch
    for i in range(batch_size):
        error_map = error_maps[i]
        
        if 'max' in score_types:
            scores['max'][i] = torch.max(error_map).item()
            try:
                indices['max'][i] = (error_map == torch.max(error_map).item()).nonzero().cpu()[0][1:].tolist()
            except:
                indices['max'][i] = [0, 0, 0]
                
        if 'min' in score_types:
            scores['min'][i] = torch.min(error_map).item()
            try:
                indices['min'][i] = (error_map == torch.min(error_map).item()).nonzero().cpu()[0][1:].tolist()
            except:
                indices['min'][i] = [0, 0, 0]
        
        if '-min' in score_types:
            scores['-min'][i] = -(torch.min(error_map).item())
            try:
                indices['-min'][i] = (error_map == torch.min(error_map).item()).nonzero().cpu()[0][1:].tolist()
            except:
                indices['min'][i] = [0, 0, 0]
        
        if 'mean' in score_types:
            scores['mean'][i] = torch.mean(error_map).item()
        
        if '|mean|' in score_types:
            scores['|mean|'][i] = torch.mean(torch.abs(error_map)).item()
        
        if '|mean|^2' in score_types:
            scores['|mean|^2'][i] = torch.mean((torch.abs(error_map))**2).item()
            
        if 'range' in score_types:
            scores['range'][i] = torch.max(error_map).item() - torch.min(error_map).item()
            
        if 'max_topk' in score_types:
            scores['max_topk'][i] = torch.topk(error_map.flatten(), k=topk)[0].mean().item()
            
        if 'min_topk' in score_types:
            scores['min_topk'][i] = torch.topk(error_map.flatten(), k=topk, largest=False)[0].mean().item()
        
        if '-min_topk' in score_types:
            scores['-min_topk'][i] = -torch.topk(error_map.flatten(), k=topk, largest=False)[0].mean().item()
            
        if 'range_topk' in score_types:
            scores['range_topk'][i] = (
                torch.topk(error_map.flatten(), k=topk)[0].mean().item() - 
                torch.topk(error_map.flatten(), k=topk, largest=False)[0].mean().item()
            )
    
    return scores, indices

def log_metrics_to_tensorboard(writer, metrics, step, prefix=""):
    """
    Log metrics to tensorboard
    
    Args:
        writer: Tensorboard writer
        metrics: Dictionary of metrics
        step: Current step
        prefix: Prefix for metric names
    """
    for name, value in metrics.items():
        if isinstance(value, dict):
            log_metrics_to_tensorboard(writer, value, step, prefix=f"{prefix}/{name}" if prefix else name)
        else:
            writer.add_scalar(f"{prefix}/{name}" if prefix else name, value, step)

def save_evaluation_results(results, output_dir, prefix=""):
    """
    Save evaluation results to CSV
    
    Args:
        results: Dictionary with results
        output_dir: Output directory
        prefix: Prefix for filename
    """
    # Create dataframe from results
    df = pd.DataFrame()
    
    # Add all results to dataframe
    for key, value in results.items():
        if isinstance(value, dict):
            for subkey, subvalue in value.items():
                df[f"{key}_{subkey}"] = pd.Series(subvalue)
        else:
            df[key] = pd.Series(value)
    
    # Save to CSV
    os.makedirs(output_dir, exist_ok=True)
    filename = f"{prefix}_results.csv" if prefix else "results.csv"
    df.to_csv(os.path.join(output_dir, filename), index=False)
    
    return df

# Early stopping helper class
class EarlyStoppingHelper:
    """
    Early stopping helper class
    
    Args:
        patience: Number of validation steps with no improvement
        min_delta: Minimum change to qualify as improvement
        mode: 'min' or 'max' depending on whether lower or higher value is better
    """
    def __init__(self, patience=10, min_delta=0.0, mode='min'):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.mode = mode
    
    def __call__(self, score):
        if self.best_score is None:
            self.best_score = score
            return False
            
        if self.mode == 'min':
            if score < self.best_score - self.min_delta:
                self.best_score = score
                self.counter = 0
            else:
                self.counter += 1
        else:  # mode == 'max'
            if score > self.best_score + self.min_delta:
                self.best_score = score
                self.counter = 0
            else:
                self.counter += 1
                
        if self.counter >= self.patience:
            self.early_stop = True
            return True
        return False

# ----------------------------------------
#             Noise and Mask
# ----------------------------------------

def gen_random_mask(x, mask_k, mask_size, mask_prob):
    """
    生成随机掩码 (Generate random mask)
    
    Args:
        x: 输入图像/批次 [B, C, D, H, W]
        mask_k: 掩码覆盖比率
        mask_size: 掩码块大小
        mask_prob: 应用掩码的概率
        
    Returns:
        Tensor: 添加掩码后的图像
    """
    import random
    
    # 复制输入以避免修改原始数据 (Clone input to avoid modifying original data)
    masked_x = x.clone()
    batch_size = x.shape[0]
    
    for i in range(batch_size):
        if random.random() >= mask_prob:
            continue
            
        img = x[i]
        
        # 获取图像尺寸 (Get image dimensions)
        c, d, h, w = img.shape
        
        # 计算掩码块数 (Calculate number of mask blocks)
        mask_size = mask_size
        mask_count = int(mask_k * d * h * w / (mask_size ** 3))
        
        for _ in range(mask_count):
            # 随机选择掩码位置 (Randomly select mask position)
            start_d = random.randint(0, d - mask_size)
            start_h = random.randint(0, h - mask_size)
            start_w = random.randint(0, w - mask_size)
            
            # 应用掩码 (Apply mask) - 将区域置零
            masked_x[i, :, start_d:start_d+mask_size, start_h:start_h+mask_size, start_w:start_w+mask_size] = 0
    
    return masked_x

def get_random_subregion(image):
    """
    从3D图像中随机获取一个子区域 (Get random subregion from 3D image)
    
    Args:
        image: 3D图像 [C, D, H, W]
        
    Returns:
        tuple: (subregion, start, size) - 子区域张量、起始位置和尺寸
    """
    import random
    
    # 获取图像尺寸 (Get image dimensions)
    c, d, h, w = image.shape
    
    # 随机子区域尺寸 (Random subregion size) - 保持在图像尺寸的1/8到1/2之间
    size_d = random.randint(d // 8, d // 2)
    size_h = random.randint(h // 8, h // 2)
    size_w = random.randint(w // 8, w // 2)
    
    # 随机起始位置 (Random start position)
    start_d = random.randint(0, d - size_d - 1)
    start_h = random.randint(0, h - size_h - 1)
    start_w = random.randint(0, w - size_w - 1)
    
    # 提取子区域 (Extract subregion)
    subregion = image[:, start_d:start_d+size_d, start_h:start_h+size_h, start_w:start_w+size_w]
    
    return subregion, (start_d, start_h, start_w), (size_d, size_h, size_w)

def add_noise_to_subregion(image, noise_type='gaussian', noise_scale=0.1, sampling_rate=1, intensity=1, mean=0, std=0.2):
    """
    向图像的子区域添加噪声 (Add noise to a subregion of an image)
    
    Args:
        image: 3D图像 [C, D, H, W]
        noise_type: 噪声类型 ('gaussian', 'poisson', 等)
        noise_scale: 噪声强度
        sampling_rate: 采样率
        intensity: 噪声强度乘数
        mean: 高斯噪声的均值
        std: 高斯噪声的标准差
        
    Returns:
        Tensor: 添加噪声后的图像
    """
    import random
    from copy import deepcopy
    
    # 获取一个随机子区域 (Get a random subregion)
    subregion, start, size = get_random_subregion(image)
    
    # 生成噪声 (Generate noise)
    if noise_type == 'gaussian':
        noise = torch.randn_like(subregion) * std + mean
    elif noise_type == 'uniform':
        noise = torch.rand_like(subregion) * 2 - 1  # [-1, 1]
    elif noise_type == 'poisson':
        # 泊松噪声 (Poisson noise)
        subregion_np = to_ndarray(subregion)
        subregion_scaled = subregion_np * intensity * 255  # 缩放到适合泊松分布的范围
        noise_np = np.random.poisson(subregion_scaled) / (intensity * 255) - subregion_np
        noise = torch.from_numpy(noise_np).type_as(subregion)
    elif noise_type == 'perlin':
        # 柏林噪声 (Perlin noise) - 简化实现
        from torch.nn.functional import interpolate
        small_noise = torch.randn(1, 1, size[0]//sampling_rate, size[1]//sampling_rate, size[2]//sampling_rate).type_as(subregion)
        noise = interpolate(small_noise, size=size, mode='trilinear', align_corners=False)
    else:
        raise ValueError(f"Unsupported noise type: {noise_type}")
    
    # 应用噪声到子区域 (Apply noise to subregion)
    image = deepcopy(image)
    noise = noise.squeeze(0).squeeze(0)
    
    # 随机滚动噪声以增加变化 (Random roll noise to increase variation)
    roll_x = random.choice(range(size[0]))
    roll_y = random.choice(range(size[1]))
    roll_z = random.choice(range(size[2]))
    noise = torch.roll(noise, shifts=[roll_x, roll_y, roll_z], dims=[-3, -2, -1])
    
    # 添加噪声到子区域 (Add noise to subregion)
    noisy_subregion = subregion + noise * noise_scale
    image[:, start[0]:start[0]+size[0], start[1]:start[1]+size[1], start[2]:start[2]+size[2]] = noisy_subregion
    
    return image

def add_noise_to_batch(batch, noise_type='gaussian', noise_scale=0.1, sampling_rate=1, intensity=1, mean=0, std=0.2):
    """
    向批次中的每个样本添加噪声 (Add noise to each sample in a batch)
    
    Args:
        batch: 图像批次 [B, C, D, H, W]
        noise_type: 噪声类型 ('gaussian', 'poisson', 等)
        noise_scale: 噪声强度
        sampling_rate: 采样率
        intensity: 噪声强度乘数
        mean: 高斯噪声的均值
        std: 高斯噪声的标准差
        
    Returns:
        Tensor: 添加噪声后的批次
    """
    from copy import deepcopy
    
    # 复制输入以避免修改原始数据 (Clone input to avoid modifying original data)
    noisy_batch = deepcopy(batch)
    
    # 为每个样本添加噪声 (Add noise to each sample)
    for b in range(batch.shape[0]):
        for c in range(batch.shape[1]):
            noisy_batch[b, c] = add_noise_to_subregion(
                batch[b, c], noise_type, noise_scale, sampling_rate, intensity, mean, std
            )
    
    return noisy_batch

def print_model_info(model, logger):
    """
    打印模型信息（Print model information）
    
    Args:
        model: 模型实例 (Model instance)
        logger: 日志记录器 (Logger)
    """
    total_params = 0
    for name, network in model.networks.items():
        params = sum(p.numel() for p in network.parameters() if p.requires_grad)
        params_mb = params * 4 / (1024 * 1024)  # 假设每个参数为4字节(float32)
        logger.info(f"Network {name} parameters: {params:,} ({params_mb:.2f} MB)")
        total_params += params
    
    total_params_mb = total_params * 4 / (1024 * 1024)
    logger.info(f"Total model parameters: {total_params:,} ({total_params_mb:.2f} MB)") 


def get_git_revision_hash() -> str | None:
    """获取当前 Git仓库的 HEAD commit hash (完整)"""
    try:
        # 检查 .git 目录是否存在，确认是 Git 仓库
        # 通常检查脚本所在目录或其父目录
        script_dir = os.path.dirname(os.path.abspath(sys.argv[0] or __file__))
        git_dir = os.path.join(script_dir, '.git')
        # 简单向上查找 .git 目录，可以根据需要调整查找深度
        if not os.path.isdir(git_dir):
             parent_dir = os.path.dirname(script_dir)
             git_dir_parent = os.path.join(parent_dir, '.git')
             if os.path.isdir(git_dir_parent):
                 script_dir = parent_dir # 更改工作目录或传递 cwd 参数
             else:
                 # 更复杂的查找逻辑可以放在这里
                 # 为了简单起见，如果两层内找不到就不认为是git仓库
                 print("Warning: Not inside a Git repository or .git directory not found nearby.", file=sys.stderr)
                 return None

        # 执行 git rev-parse HEAD 命令
        # cwd=script_dir 确保命令在正确的目录下执行
        result = subprocess.run(
            ['git', 'rev-parse', 'HEAD'],
            capture_output=True,
            text=True, # 直接获取文本输出
            check=True, # 如果命令返回非0退出码，则抛出 CalledProcessError
            cwd=script_dir # 指定命令执行的工作目录
        )
        # 返回结果并去除末尾的换行符
        return result.stdout.strip()
    except FileNotFoundError:
        print("Error: 'git' command not found. Make sure Git is installed and in your PATH.", file=sys.stderr)
        return None
    except subprocess.CalledProcessError as e:
        # 命令执行失败 (例如，不在一个 git 仓库中)
        print(f"Error getting Git revision: {e}", file=sys.stderr)
        # 可以打印 stderr 查看具体 git 错误信息
        # print(f"Git stderr: {e.stderr}", file=sys.stderr)
        return None
    except Exception as e:
        print(f"An unexpected error occurred: {e}", file=sys.stderr)
        return None

def get_git_revision_short_hash() -> str | None:
    """获取当前 Git仓库的 HEAD commit hash (短)"""
    try:
        script_dir = os.path.dirname(os.path.abspath(sys.argv[0] or __file__))
        git_dir = os.path.join(script_dir, '.git')
        if not os.path.isdir(git_dir):
             parent_dir = os.path.dirname(script_dir)
             git_dir_parent = os.path.join(parent_dir, '.git')
             if os.path.isdir(git_dir_parent):
                 script_dir = parent_dir
             else:
                 print("Warning: Not inside a Git repository or .git directory not found nearby.", file=sys.stderr)
                 return None

        # 执行 git rev-parse --short HEAD 命令
        result = subprocess.run(
            ['git', 'rev-parse', '--short', 'HEAD'],
            capture_output=True,
            text=True,
            check=True,
            cwd=script_dir
        )
        return result.stdout.strip()
    except FileNotFoundError:
        print("Error: 'git' command not found. Make sure Git is installed and in your PATH.", file=sys.stderr)
        return None
    except subprocess.CalledProcessError as e:
        print(f"Error getting Git short revision: {e}", file=sys.stderr)
        return None
    except Exception as e:
        print(f"An unexpected error occurred: {e}", file=sys.stderr)
        return None
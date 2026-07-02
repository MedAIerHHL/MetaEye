"""
Common loss functions for medical image analysis.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

# --- Core Loss Computation Functions ---

def kl_divergence_loss(mu, logvar, reduction='batch_mean'):
    """
    Compute KL divergence loss between the given mu/logvar and standard normal distribution.
    
    Args:
        mu (torch.Tensor): Mean tensor from encoder
        logvar (torch.Tensor): Log variance tensor from encoder
        reduction (str): Reduction method, one of ['batch_mean', 'sum', 'mean', 'none']
            - 'batch_mean': Sum over dimensions, mean over batch (default in VAE)
            - 'sum': Sum over all dimensions and batch
            - 'mean': Mean over all dimensions and batch
            - 'none': No reduction
    
    Returns:
        torch.Tensor: KL divergence loss
    """
    # KL divergence formula: -0.5 * sum(1 + log(var) - mu^2 - var)
    kl_per_element = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp())
    
    if reduction == 'none':
        return kl_per_element
    elif reduction == 'sum':
        return torch.sum(kl_per_element)
    elif reduction == 'mean':
        return torch.mean(kl_per_element)
    elif reduction == 'batch_mean':
        # Sum over all dimensions except batch, then mean over batch
        kl_sum = torch.sum(kl_per_element, dim=list(range(1, len(kl_per_element.shape))))
        return torch.mean(kl_sum)
    else:
        raise ValueError(f"Unsupported reduction: {reduction}. Supported types: ['batch_mean', 'sum', 'mean', 'none']")

def kl_between_gaussians(mu1, logvar1, mu2, logvar2, reduction='batch_mean'):
    """
    Compute KL divergence between two Gaussian distributions KL(N(mu1,var1) || N(mu2,var2)).
    
    Args:
        mu1 (torch.Tensor): Mean of the first Gaussian distribution
        logvar1 (torch.Tensor): Log variance of the first Gaussian distribution
        mu2 (torch.Tensor): Mean of the second Gaussian distribution
        logvar2 (torch.Tensor): Log variance of the second Gaussian distribution
        reduction (str): Reduction method, one of ['batch_mean', 'sum', 'mean', 'none']
    
    Returns:
        torch.Tensor: KL divergence between the two distributions
    """
    # Convert log-variance to variance
    var1 = torch.exp(logvar1)
    var2 = torch.exp(logvar2)
    
    # Calculate KL divergence between two Gaussians
    # KL(p||q) = 0.5 * (log(var2/var1) + (var1 + (mu1-mu2)^2)/var2 - 1)
    kl_per_element = 0.5 * (
        logvar2 - logvar1 + 
        (var1 + (mu1 - mu2).pow(2)) / var2 - 
        1
    )
    
    if reduction == 'none':
        return kl_per_element
    elif reduction == 'sum':
        return torch.sum(kl_per_element)
    elif reduction == 'mean':
        return torch.mean(kl_per_element)
    elif reduction == 'batch_mean':
        # Sum over all dimensions except batch, then mean over batch
        kl_sum = torch.sum(kl_per_element, dim=list(range(1, len(kl_per_element.shape))))
        return torch.mean(kl_sum)
    else:
        raise ValueError(f"Unsupported reduction: {reduction}. Supported types: ['batch_mean', 'sum', 'mean', 'none']")

def kl_div_pytorch(p, q, reduction='batchmean', log_target=False):
    """
    Compute KL divergence between two probability distributions using PyTorch's F.kl_div.
    This computes KL(p||q) - the KL divergence of q from p.

    Args:
        p (torch.Tensor): Target distribution (the "true" distribution)
        q (torch.Tensor): Predicted distribution (the distribution to compare against)
        reduction (str): Reduction method, one of ['batchmean', 'sum', 'mean', 'none']
        log_target (bool): Whether target is already in log space

    Returns:
        torch.Tensor: KL divergence KL(p||q)
    """
    # Ensure inputs are flattened to 2D tensors
    if p.dim() > 2:
        p = p.view(p.size(0), -1)
    if q.dim() > 2:
        q = q.view(q.size(0), -1)

    # Add small epsilon to avoid numerical issues
    epsilon = 1e-10

    # Process inputs based on whether they're already probabilities or need conversion
    if not log_target:
        # Convert to probabilities by applying softmax along dim=1
        p_prob = F.softmax(p, dim=1) if not torch.allclose(p.sum(dim=1), torch.ones(p.size(0), device=p.device)) else p
        q_prob = F.softmax(q, dim=1) if not torch.allclose(q.sum(dim=1), torch.ones(q.size(0), device=q.device)) else q
        
        # Ensure probabilities are numerically stable
        p_prob = p_prob.clamp(min=epsilon)
        q_prob = q_prob.clamp(min=epsilon)
        
        # Convert q to log-probabilities as required by F.kl_div
        log_q = torch.log(q_prob)
        
        return F.kl_div(log_q, p_prob, reduction=reduction, log_target=False)
    else:
        # If targets are already in log space
        return F.kl_div(q, p, reduction=reduction, log_target=True)

def cosine_loss(x, y):
    """Computes the cosine similarity loss (1 - cosine_similarity)."""
    # Flatten tensors
    x_flat = x.view(x.size(0), -1)
    y_flat = y.view(y.size(0), -1)

    # Compute cosine similarity
    cos_sim = F.cosine_similarity(x_flat, y_flat, dim=1)

    # Convert to loss (1 - similarity)
    return (1 - cos_sim).mean()

def mixed_loss(x, y, l2_weight=0.5, cosine_weight=0.5):
    """Computes a mixed loss combining L2 and Cosine Similarity."""
    # L2 component
    l2_component = F.mse_loss(x, y)

    # Cosine component
    cos_component = cosine_loss(x, y)

    # Return weighted combination
    return l2_weight * l2_component + cosine_weight * cos_component

def kl_vector_loss(x, y, reduction='mean'):
    """
    Computes KL divergence between two vectors, treating them as means
    of Gaussian distributions with zero variance. Uses kl_between_gaussians.
    """
    # Reshape tensors to vectors if needed
    x_flat = x.view(x.size(0), -1)
    y_flat = y.view(y.size(0), -1)

    # Create dummy logvar tensors (zeros)
    x_logvar = torch.zeros_like(x_flat)
    y_logvar = torch.zeros_like(y_flat)
    return kl_between_gaussians(x_flat, x_logvar, y_flat, y_logvar, reduction=reduction)

# --- 统一接口函数 ---

def get_loss_function(loss_type, loss_category='primary', **kwargs):
    """
    统一的损失函数接口，返回指定类型的损失函数。

    Args:
        loss_type (str): 损失函数类型，如 'l1', 'l2', 'mse', 'bce', 'ce', 'huber', 'kl', 'cosine', 'mixed', 
                          'kl_between_gaussians', 'kl_pytorch' 等
        loss_category (str): 为保持向后兼容的参数，不再影响实际返回的损失函数
        **kwargs: 传递给损失函数的额外参数

    Returns:
        callable: 可调用的损失函数

    Examples:
        >>> # 获取基本的L1损失函数
        >>> loss_fn = get_loss_function('l1')
        >>> # 获取余弦相似度损失函数
        >>> cons_loss = get_loss_function('cosine')
        >>> # 获取带有自定义参数的混合损失函数
        >>> mixed_loss = get_loss_function('mixed', l2_weight=0.7, cosine_weight=0.3)
        >>> # 获取带有自定义衰减的KL损失
        >>> kl_loss = get_loss_function('kl', reduction='mean')
    """
    # 处理一些常见的等效名称
    if loss_type == 'mse':
        loss_type = 'l2'
    
    # 基础损失函数
    if loss_type == 'l1':
        return nn.L1Loss(**kwargs)
    elif loss_type == 'l2':
        return nn.MSELoss(**kwargs)
    elif loss_type == 'bce':
        return nn.BCEWithLogitsLoss(**kwargs)
    elif loss_type == 'ce':
        return nn.CrossEntropyLoss(**kwargs)
    elif loss_type == 'huber':
        return nn.SmoothL1Loss(**kwargs)
        
    # 高级损失函数
    elif loss_type == 'cosine':
        return cosine_loss
    elif loss_type == 'mixed':
        l2_weight = kwargs.get('l2_weight', 0.5)
        cosine_weight = kwargs.get('cosine_weight', 0.5)
        return lambda x, y: mixed_loss(x, y, l2_weight=l2_weight, cosine_weight=cosine_weight)
    
    # KL散度相关损失函数
    elif loss_type == 'kl':
        # 如果传入了两个参数，假设是用于KL散度计算
        if 'reduction' in kwargs:
            reduction = kwargs.pop('reduction')
            return lambda mu, logvar: kl_divergence_loss(mu, logvar, reduction=reduction, **kwargs)
        else:
            return lambda mu, logvar: kl_divergence_loss(mu, logvar, **kwargs)
            
    elif loss_type == 'kl_vector':
        reduction = kwargs.get('reduction', 'batch_mean')
        return lambda x, y: kl_vector_loss(x, y, reduction=reduction)
        
    elif loss_type == 'kl_between_gaussians':
        reduction = kwargs.get('reduction', 'batch_mean')
        return lambda mu1, logvar1, mu2, logvar2: kl_between_gaussians(
            mu1, logvar1, mu2, logvar2, reduction=reduction)
            
    elif loss_type == 'kl_pytorch':
        reduction = kwargs.get('reduction', 'batchmean')
        log_target = kwargs.get('log_target', False)
        return lambda p, q: kl_div_pytorch(p, q, reduction=reduction, log_target=log_target)
    
    else:
        raise ValueError(f"Unsupported loss type: {loss_type}. Supported types: ['l1', 'l2', 'mse', 'bce', 'ce', 'huber', "
                         f"'cosine', 'mixed', 'kl', 'kl_vector', 'kl_between_gaussians', 'kl_pytorch']")

get_loss_fn = get_loss_function
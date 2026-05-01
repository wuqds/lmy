"""损失函数模块"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class FocalLoss(nn.Module):
    """
    Focal Loss - 处理类别不平衡问题
    
    论文: "Focal Loss for Dense Object Detection"
    
    公式: FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)
    
    当样本被正确分类（p_t高）时，(1-p_t)^gamma接近0，降低易分类样本的权重
    当样本被错误分类（p_t低）时，损失基本不变
    """
    
    def __init__(
        self,
        alpha: Optional[torch.Tensor] = None,
        gamma: float = 2.0,
        reduction: str = 'mean'
    ):
        """
        初始化Focal Loss
        
        Args:
            alpha: 类别权重张量
            gamma: 聚焦参数，gamma越大对难分类样本的关注度越高
            reduction: 归约方式 ('mean', 'sum', 'none')
        """
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
    
    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            inputs: 模型输出logits [B, C]
            targets: 真实标签 [B]
        
        Returns:
            torch.Tensor: Focal Loss
        """
        # 计算交叉熵
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        
        # 计算概率
        pt = torch.exp(-ce_loss)
        
        # 计算focal weight
        focal_weight = (1 - pt) ** self.gamma
        
        # 应用类别权重
        if self.alpha is not None:
            if self.alpha.device != inputs.device:
                self.alpha = self.alpha.to(inputs.device)
            alpha_t = self.alpha[targets]
            focal_weight = alpha_t * focal_weight
        
        # 计算focal loss
        focal_loss = focal_weight * ce_loss
        
        # 归约
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss


class LabelSmoothingLoss(nn.Module):
    """
    标签平滑损失
    
    通过软化one-hot标签来减少过拟合
    """
    
    def __init__(self, num_classes: int, smoothing: float = 0.1):
        """
        初始化
        
        Args:
            num_classes: 类别数
            smoothing: 平滑系数
        """
        super().__init__()
        self.num_classes = num_classes
        self.smoothing = smoothing
        self.confidence = 1.0 - smoothing
    
    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            inputs: 模型输出logits [B, C]
            targets: 真实标签 [B]
        
        Returns:
            torch.Tensor: 标签平滑损失
        """
        log_probs = F.log_softmax(inputs, dim=-1)
        
        # 创建平滑标签
        targets_one_hot = torch.zeros_like(log_probs)
        targets_one_hot.fill_(self.smoothing / (self.num_classes - 1))
        targets_one_hot.scatter_(1, targets.unsqueeze(1), self.confidence)
        
        # 计算损失
        loss = (-targets_one_hot * log_probs).sum(dim=-1)
        
        return loss.mean()


def get_loss_function(
    loss_name: str = 'cross_entropy',
    num_classes: int = 2,
    class_weights: Optional[torch.Tensor] = None,
    focal_gamma: float = 2.0,
    label_smoothing: float = 0.0
) -> nn.Module:
    """
    获取损失函数
    
    Args:
        loss_name: 损失函数名称 ('cross_entropy', 'focal', 'label_smoothing')
        num_classes: 类别数
        class_weights: 类别权重
        focal_gamma: Focal Loss的gamma参数
        label_smoothing: 标签平滑系数
    
    Returns:
        nn.Module: 损失函数
    """
    if loss_name == 'cross_entropy':
        if label_smoothing > 0:
            return nn.CrossEntropyLoss(
                weight=class_weights,
                label_smoothing=label_smoothing
            )
        return nn.CrossEntropyLoss(weight=class_weights)
    
    elif loss_name == 'focal':
        return FocalLoss(alpha=class_weights, gamma=focal_gamma)
    
    elif loss_name == 'label_smoothing':
        return LabelSmoothingLoss(num_classes=num_classes, smoothing=label_smoothing)
    
    else:
        raise ValueError(f"未知的损失函数: {loss_name}")


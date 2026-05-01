"""Swin Transformer分类模型"""
import torch
import torch.nn as nn
from torchvision import models


class SwinClassifier(nn.Module):
    """
    基于Swin Transformer的肺炎分类模型
    
    特点：
    - 层级特征表示
    - 滑动窗口自注意力机制
    - 计算效率高，适合高分辨率图像
    """
    
    def __init__(
        self,
        num_classes: int = 2,
        pretrained: bool = True,
        freeze_backbone: bool = False,
        dropout: float = 0.5
    ):
        """
        初始化模型
        
        Args:
            num_classes: 分类类别数
            pretrained: 是否使用预训练权重
            freeze_backbone: 是否冻结骨干网络
            dropout: Dropout比率
        """
        super().__init__()
        
        self.num_classes = num_classes
        self.model_name = 'swin_tiny'
        
        # 加载预训练的Swin-Tiny
        if pretrained:
            weights = models.Swin_T_Weights.IMAGENET1K_V1
            self.backbone = models.swin_t(weights=weights)
        else:
            self.backbone = models.swin_t(weights=None)
        
        # 获取特征维度
        in_features = self.backbone.head.in_features
        
        # 替换分类头
        self.backbone.head = nn.Sequential(
            nn.LayerNorm(in_features),
            nn.Dropout(dropout),
            nn.Linear(in_features, 512),
            nn.GELU(),
            nn.Dropout(dropout / 2),
            nn.Linear(512, num_classes)
        )
        
        # 是否冻结骨干网络
        if freeze_backbone:
            self._freeze_backbone()
    
    def _freeze_backbone(self):
        """冻结骨干网络参数"""
        for name, param in self.backbone.named_parameters():
            if 'head' not in name:
                param.requires_grad = False
    
    def unfreeze_backbone(self):
        """解冻骨干网络参数"""
        for param in self.backbone.parameters():
            param.requires_grad = True
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 输入图像 [B, 3, H, W]
        
        Returns:
            torch.Tensor: 分类logits [B, num_classes]
        """
        return self.backbone(x)
    
    def get_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        获取特征向量
        
        Args:
            x: 输入图像
        
        Returns:
            torch.Tensor: 最后一层的特征
        """
        x = self.backbone.features(x)
        x = self.backbone.norm(x)
        x = self.backbone.permute(x)
        return x
    
    def get_target_layer(self):
        """获取Grad-CAM的目标层"""
        return self.backbone.features[-1][-1].norm2
    
    def get_classifier(self):
        """获取分类器部分"""
        return self.backbone.head


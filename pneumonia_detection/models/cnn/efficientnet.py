"""EfficientNet-B0分类模型"""
import torch
import torch.nn as nn
from torchvision import models


class EfficientNetB0Classifier(nn.Module):
    """
    基于EfficientNet-B0的肺炎分类模型
    
    特点：
    - 复合缩放策略：同时缩放深度、宽度和分辨率
    - 参数效率和准确率的最佳平衡
    - MBConv模块和SE注意力机制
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
        self.model_name = 'efficientnet_b0'
        
        # 加载预训练的EfficientNet-B0
        if pretrained:
            weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1
            self.backbone = models.efficientnet_b0(weights=weights)
        else:
            self.backbone = models.efficientnet_b0(weights=None)
        
        # 获取特征维度
        in_features = self.backbone.classifier[1].in_features
        
        # 替换分类头
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(dropout, inplace=True),
            nn.Linear(in_features, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout / 2),
            nn.Linear(512, num_classes)
        )
        
        # 是否冻结骨干网络
        if freeze_backbone:
            self._freeze_backbone()
    
    def _freeze_backbone(self):
        """冻结骨干网络参数"""
        for name, param in self.backbone.named_parameters():
            if 'classifier' not in name:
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
            torch.Tensor: 最后一层的特征图
        """
        return self.backbone.features(x)
    
    def get_target_layer(self):
        """获取Grad-CAM的目标层"""
        return self.backbone.features[-1]
    
    def get_classifier(self):
        """获取分类器部分"""
        return self.backbone.classifier


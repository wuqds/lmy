"""VGG16分类模型"""
import torch
import torch.nn as nn
from torchvision import models


class VGG16Classifier(nn.Module):
    """
    基于VGG16的肺炎分类模型
    
    特点：
    - 经典的深度卷积网络架构
    - 使用小卷积核(3x3)堆叠
    - 特征可视化友好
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
        self.model_name = 'vgg16'
        
        # 加载预训练的VGG16
        if pretrained:
            weights = models.VGG16_Weights.IMAGENET1K_V1
            self.backbone = models.vgg16(weights=weights)
        else:
            self.backbone = models.vgg16(weights=None)
        
        # 获取特征提取器
        self.features = self.backbone.features
        self.avgpool = self.backbone.avgpool
        
        # 替换分类器
        self.classifier = nn.Sequential(
            nn.Linear(512 * 7 * 7, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(4096, 1024),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(1024, num_classes)
        )
        
        # 是否冻结骨干网络
        if freeze_backbone:
            self._freeze_backbone()
    
    def _freeze_backbone(self):
        """冻结骨干网络参数"""
        for param in self.features.parameters():
            param.requires_grad = False
    
    def unfreeze_backbone(self):
        """解冻骨干网络参数"""
        for param in self.features.parameters():
            param.requires_grad = True
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 输入图像 [B, 3, H, W]
        
        Returns:
            torch.Tensor: 分类logits [B, num_classes]
        """
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x
    
    def get_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        获取特征向量
        
        Args:
            x: 输入图像
        
        Returns:
            torch.Tensor: 最后一层卷积的特征图
        """
        return self.features(x)
    
    def get_target_layer(self):
        """获取Grad-CAM的目标层"""
        return self.features[-1]
    
    def get_classifier(self):
        """获取分类器部分"""
        return self.classifier


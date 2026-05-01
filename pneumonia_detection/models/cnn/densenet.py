"""DenseNet121分类模型"""
import torch
import torch.nn as nn
from torchvision import models


class DenseNet121Classifier(nn.Module):
    """
    基于DenseNet121的肺炎分类模型
    
    特点：
    - 密集连接：每层与之前所有层相连
    - 特征复用，参数效率高
    - 适合医学图像分析
    """
    
    def __init__(
        self,
        num_classes: int = 2,
        pretrained: bool = True,
        freeze_backbone: bool = False,
        dropout: float = 0.3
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
        self.model_name = 'densenet121'
        
        # 加载预训练的DenseNet121
        if pretrained:
            weights = models.DenseNet121_Weights.IMAGENET1K_V1
            self.backbone = models.densenet121(weights=weights)
        else:
            self.backbone = models.densenet121(weights=None)
        
        # 获取特征维度
        in_features = self.backbone.classifier.in_features
        
        # 替换分类头
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(dropout),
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
            torch.Tensor: 最后一个DenseBlock的特征图
        """
        features = self.backbone.features(x)
        return features
    
    def get_target_layer(self):
        """获取Grad-CAM的目标层"""
        return self.backbone.features.denseblock4
    
    def get_classifier(self):
        """获取分类器部分"""
        return self.backbone.classifier


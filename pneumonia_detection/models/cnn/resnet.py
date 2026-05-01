"""ResNet50分类模型"""
import torch
import torch.nn as nn
from torchvision import models


class ResNet50Classifier(nn.Module):
    """
    基于ResNet50的肺炎分类模型
    
    特点：
    - 残差连接解决梯度消失问题
    - 50层深度网络作为基准模型
    - 支持预训练权重迁移学习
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
        self.model_name = 'resnet50'
        
        # 加载预训练的ResNet50
        if pretrained:
            weights = models.ResNet50_Weights.IMAGENET1K_V2
            self.backbone = models.resnet50(weights=weights)
        else:
            self.backbone = models.resnet50(weights=None)
        
        # 获取特征维度
        in_features = self.backbone.fc.in_features
        
        # 替换分类头
        self.backbone.fc = nn.Sequential(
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
            if 'fc' not in name:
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
        获取特征向量（用于Grad-CAM）
        
        Args:
            x: 输入图像
        
        Returns:
            torch.Tensor: 最后一层卷积的特征图
        """
        x = self.backbone.conv1(x)
        x = self.backbone.bn1(x)
        x = self.backbone.relu(x)
        x = self.backbone.maxpool(x)
        
        x = self.backbone.layer1(x)
        x = self.backbone.layer2(x)
        x = self.backbone.layer3(x)
        x = self.backbone.layer4(x)
        
        return x
    
    def get_target_layer(self):
        """获取Grad-CAM的目标层"""
        return self.backbone.layer4[-1]
    
    def get_classifier(self):
        """获取分类器部分"""
        return self.backbone.fc


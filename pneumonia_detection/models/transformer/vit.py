"""Vision Transformer (ViT)分类模型"""
import torch
import torch.nn as nn
from torchvision import models


class ViTClassifier(nn.Module):
    """
    基于Vision Transformer的肺炎分类模型
    
    特点：
    - 纯注意力机制，无卷积操作
    - 将图像分割为patches作为序列输入
    - 全局感受野，捕获长距离依赖
    """
    
    def __init__(
        self,
        num_classes: int = 2,
        pretrained: bool = True,
        freeze_backbone: bool = False,
        dropout: float = 0.5,
        image_size: int = 224
    ):
        """
        初始化模型
        
        Args:
            num_classes: 分类类别数
            pretrained: 是否使用预训练权重
            freeze_backbone: 是否冻结骨干网络
            dropout: Dropout比率
            image_size: 输入图像尺寸
        """
        super().__init__()
        
        self.num_classes = num_classes
        self.model_name = 'vit_base'
        
        # 加载预训练的ViT-Base
        if pretrained:
            weights = models.ViT_B_16_Weights.IMAGENET1K_V1
            self.backbone = models.vit_b_16(weights=weights)
        else:
            self.backbone = models.vit_b_16(weights=None)
        
        # 获取特征维度
        hidden_dim = self.backbone.hidden_dim
        
        # 替换分类头
        self.backbone.heads = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 512),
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
            if 'heads' not in name:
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
    
    def get_attention_maps(self, x: torch.Tensor) -> torch.Tensor:
        """
        获取注意力图
        
        Args:
            x: 输入图像
        
        Returns:
            torch.Tensor: 注意力权重
        """
        # 获取patch embeddings
        x = self.backbone._process_input(x)
        n = x.shape[0]
        
        # 添加class token
        batch_class_token = self.backbone.class_token.expand(n, -1, -1)
        x = torch.cat([batch_class_token, x], dim=1)
        
        # 通过encoder获取注意力
        attention_maps = []
        for block in self.backbone.encoder.layers:
            # 获取注意力权重
            attn = block.self_attention
            q = attn.in_proj_weight[:attn.embed_dim] @ x.transpose(-2, -1)
            k = attn.in_proj_weight[attn.embed_dim:2*attn.embed_dim] @ x.transpose(-2, -1)
            
            attn_weights = torch.softmax(q.transpose(-2, -1) @ k / (attn.embed_dim ** 0.5), dim=-1)
            attention_maps.append(attn_weights)
        
        return attention_maps
    
    def get_target_layer(self):
        """获取可视化的目标层"""
        return self.backbone.encoder.layers[-1].ln_1
    
    def get_classifier(self):
        """获取分类器部分"""
        return self.backbone.heads


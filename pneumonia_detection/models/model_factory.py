"""模型工厂模块"""
from typing import Optional
import torch.nn as nn

from .cnn.resnet import ResNet50Classifier
from .cnn.vgg import VGG16Classifier
from .cnn.densenet import DenseNet121Classifier
from .cnn.efficientnet import EfficientNetB0Classifier
from .transformer.vit import ViTClassifier
from .transformer.swin import SwinClassifier


# 模型注册表
MODEL_REGISTRY = {
    'resnet50': ResNet50Classifier,
    'vgg16': VGG16Classifier,
    'densenet121': DenseNet121Classifier,
    'efficientnet_b0': EfficientNetB0Classifier,
    'vit_base': ViTClassifier,
    'swin_tiny': SwinClassifier,
}

# 模型描述
MODEL_DESCRIPTIONS = {
    'resnet50': {
        'name': 'ResNet-50',
        'type': 'CNN',
        'params': '~25M',
        'description': '残差网络，深层网络的基准模型'
    },
    'vgg16': {
        'name': 'VGG-16',
        'type': 'CNN',
        'params': '~138M',
        'description': '经典架构，特征可视化友好'
    },
    'densenet121': {
        'name': 'DenseNet-121',
        'type': 'CNN',
        'params': '~8M',
        'description': '密集连接，参数效率高'
    },
    'efficientnet_b0': {
        'name': 'EfficientNet-B0',
        'type': 'CNN',
        'params': '~5M',
        'description': '复合缩放，效率与精度平衡'
    },
    'vit_base': {
        'name': 'ViT-Base',
        'type': 'Transformer',
        'params': '~86M',
        'description': '纯注意力机制，全局感受野'
    },
    'swin_tiny': {
        'name': 'Swin-Tiny',
        'type': 'Transformer',
        'params': '~28M',
        'description': '层级特征，窗口注意力'
    },
}


def create_model(
    model_name: str,
    num_classes: int = 2,
    pretrained: bool = True,
    freeze_backbone: bool = False,
    dropout: float = 0.5
) -> nn.Module:
    """
    创建模型
    
    Args:
        model_name: 模型名称
        num_classes: 分类类别数
        pretrained: 是否使用预训练权重
        freeze_backbone: 是否冻结骨干网络
        dropout: Dropout比率
    
    Returns:
        nn.Module: 创建的模型
    
    Raises:
        ValueError: 如果模型名称不在注册表中
    """
    if model_name not in MODEL_REGISTRY:
        available = ', '.join(MODEL_REGISTRY.keys())
        raise ValueError(
            f"未知的模型: {model_name}. 可用模型: {available}"
        )
    
    model_class = MODEL_REGISTRY[model_name]
    
    model = model_class(
        num_classes=num_classes,
        pretrained=pretrained,
        freeze_backbone=freeze_backbone,
        dropout=dropout
    )
    
    # 打印模型信息
    info = MODEL_DESCRIPTIONS.get(model_name, {})
    print(f"\n{'='*50}")
    print(f"模型: {info.get('name', model_name)}")
    print(f"类型: {info.get('type', 'Unknown')}")
    print(f"参数量: {info.get('params', 'Unknown')}")
    print(f"描述: {info.get('description', '')}")
    print(f"类别数: {num_classes}")
    print(f"预训练: {'是' if pretrained else '否'}")
    print(f"冻结骨干: {'是' if freeze_backbone else '否'}")
    print(f"{'='*50}\n")
    
    return model


def get_available_models() -> dict:
    """
    获取所有可用模型信息
    
    Returns:
        dict: 模型名称到描述的映射
    """
    return MODEL_DESCRIPTIONS.copy()


def count_parameters(model: nn.Module) -> dict:
    """
    统计模型参数量
    
    Args:
        model: 模型
    
    Returns:
        dict: 参数统计信息
    """
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen_params = total_params - trainable_params
    
    return {
        'total': total_params,
        'trainable': trainable_params,
        'frozen': frozen_params,
        'total_mb': total_params * 4 / (1024 ** 2),  # 假设float32
    }


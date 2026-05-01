"""Grad-CAM可视化模块"""
from typing import Optional, Tuple, List
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')

from PIL import Image
import cv2

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


class GradCAM:
    """
    Grad-CAM: Gradient-weighted Class Activation Mapping
    
    论文: "Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization"
    
    用于生成深度学习模型的可解释性热力图
    """
    
    def __init__(self, model: nn.Module, target_layer: nn.Module):
        """
        初始化Grad-CAM
        
        Args:
            model: 目标模型
            target_layer: 目标层（通常是最后一个卷积层）
        """
        self.model = model
        self.target_layer = target_layer
        
        self.gradients = None
        self.activations = None
        
        # 注册钩子
        self._register_hooks()
    
    def _register_hooks(self):
        """注册前向和反向传播钩子"""
        def forward_hook(module, input, output):
            self.activations = output.detach()
        
        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()
        
        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_full_backward_hook(backward_hook)
    
    def generate(
        self,
        input_tensor: torch.Tensor,
        target_class: Optional[int] = None
    ) -> np.ndarray:
        """
        生成Grad-CAM热力图
        
        Args:
            input_tensor: 输入图像张量 [1, 3, H, W]
            target_class: 目标类别（None则使用预测类别）
        
        Returns:
            np.ndarray: 热力图 [H, W]，值范围 [0, 1]
        """
        self.model.eval()
        
        # 前向传播
        output = self.model(input_tensor)
        
        if target_class is None:
            target_class = output.argmax(dim=1).item()
        
        # 反向传播
        self.model.zero_grad()
        one_hot = torch.zeros_like(output)
        one_hot[0, target_class] = 1
        output.backward(gradient=one_hot, retain_graph=True)
        
        # 计算权重
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)  # Global Average Pooling
        
        # 加权激活图
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        
        # ReLU
        cam = F.relu(cam)
        
        # 上采样到输入尺寸
        cam = F.interpolate(
            cam,
            size=input_tensor.shape[2:],
            mode='bilinear',
            align_corners=False
        )
        
        # 归一化
        cam = cam.squeeze().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        
        return cam


def visualize_gradcam(
    model: nn.Module,
    image: torch.Tensor,
    original_image: np.ndarray,
    target_layer: nn.Module,
    class_names: List[str],
    target_class: Optional[int] = None,
    save_path: Optional[str] = None,
    figsize: tuple = (12, 4),
    dpi: int = 300
) -> Tuple[plt.Figure, np.ndarray]:
    """
    可视化Grad-CAM结果
    
    Args:
        model: 模型
        image: 预处理后的图像张量 [1, 3, H, W]
        original_image: 原始图像 [H, W, 3]
        target_layer: 目标层
        class_names: 类别名称列表
        target_class: 目标类别
        save_path: 保存路径
        figsize: 图像尺寸
        dpi: 分辨率
    
    Returns:
        Tuple[plt.Figure, np.ndarray]: (图像对象, 热力图)
    """
    # 生成Grad-CAM
    gradcam = GradCAM(model, target_layer)
    cam = gradcam.generate(image, target_class)
    
    # 获取预测结果
    model.eval()
    with torch.no_grad():
        output = model(image)
        probs = F.softmax(output, dim=1)[0]
        pred_class = output.argmax(dim=1).item()
    
    if target_class is None:
        target_class = pred_class
    
    # 调整原始图像尺寸
    h, w = cam.shape
    if original_image.shape[:2] != (h, w):
        original_image = cv2.resize(original_image, (w, h))
    
    # 创建热力图叠加
    heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    
    # 叠加
    overlay = np.float32(heatmap) / 255 * 0.5 + np.float32(original_image) / 255 * 0.5
    overlay = np.uint8(255 * overlay)
    
    # 绘图
    fig, axes = plt.subplots(1, 3, figsize=figsize)
    
    # 原始图像
    axes[0].imshow(original_image)
    axes[0].set_title('原始图像', fontsize=12, fontweight='bold')
    axes[0].axis('off')
    
    # Grad-CAM热力图
    axes[1].imshow(cam, cmap='jet')
    axes[1].set_title('Grad-CAM 热力图', fontsize=12, fontweight='bold')
    axes[1].axis('off')
    
    # 叠加结果
    axes[2].imshow(overlay)
    pred_name = class_names[pred_class]
    pred_prob = probs[pred_class].item()
    axes[2].set_title(f'预测: {pred_name} ({pred_prob*100:.1f}%)', 
                      fontsize=12, fontweight='bold')
    axes[2].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=dpi, bbox_inches='tight')
        print(f"✓ Grad-CAM可视化已保存: {save_path}")
    
    return fig, cam


def visualize_gradcam_batch(
    model: nn.Module,
    images: List[torch.Tensor],
    original_images: List[np.ndarray],
    target_layer: nn.Module,
    class_names: List[str],
    save_path: Optional[str] = None,
    ncols: int = 4,
    dpi: int = 300
) -> plt.Figure:
    """
    批量可视化Grad-CAM结果
    
    Args:
        model: 模型
        images: 预处理后的图像张量列表
        original_images: 原始图像列表
        target_layer: 目标层
        class_names: 类别名称列表
        save_path: 保存路径
        ncols: 每行显示的图像数
        dpi: 分辨率
    
    Returns:
        plt.Figure: 图像对象
    """
    n_images = len(images)
    nrows = (n_images + ncols - 1) // ncols
    
    fig, axes = plt.subplots(nrows, ncols, figsize=(4*ncols, 4*nrows))
    axes = np.array(axes).flatten()
    
    gradcam = GradCAM(model, target_layer)
    model.eval()
    
    for idx, (image, orig_image) in enumerate(zip(images, original_images)):
        if idx >= len(axes):
            break
        
        # 生成CAM
        cam = gradcam.generate(image)
        
        # 获取预测
        with torch.no_grad():
            output = model(image)
            probs = F.softmax(output, dim=1)[0]
            pred_class = output.argmax(dim=1).item()
        
        # 调整尺寸
        h, w = cam.shape
        if orig_image.shape[:2] != (h, w):
            orig_image = cv2.resize(orig_image, (w, h))
        
        # 创建叠加
        heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
        heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
        overlay = np.float32(heatmap) / 255 * 0.4 + np.float32(orig_image) / 255 * 0.6
        overlay = np.uint8(255 * overlay)
        
        axes[idx].imshow(overlay)
        pred_name = class_names[pred_class]
        pred_prob = probs[pred_class].item()
        axes[idx].set_title(f'{pred_name} ({pred_prob*100:.1f}%)', fontsize=10)
        axes[idx].axis('off')
    
    # 隐藏多余的子图
    for idx in range(n_images, len(axes)):
        axes[idx].axis('off')
    
    plt.suptitle('Grad-CAM 可视化结果', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=dpi, bbox_inches='tight')
        print(f"✓ 批量Grad-CAM可视化已保存: {save_path}")
    
    return fig


def get_target_layer(model: nn.Module, model_name: str) -> nn.Module:
    """
    根据模型名称获取Grad-CAM的目标层
    
    Args:
        model: 模型
        model_name: 模型名称
    
    Returns:
        nn.Module: 目标层
    """
    target_layers = {
        'resnet50': lambda m: m.backbone.layer4[-1],
        'vgg16': lambda m: m.features[-1],
        'densenet121': lambda m: m.backbone.features.denseblock4,
        'efficientnet_b0': lambda m: m.backbone.features[-1],
        'vit_base': lambda m: m.backbone.encoder.layers[-1].ln_1,
        'swin_tiny': lambda m: m.backbone.features[-1][-1].norm2,
    }
    
    if model_name in target_layers:
        return target_layers[model_name](model)
    else:
        # 默认返回模型的目标层方法
        if hasattr(model, 'get_target_layer'):
            return model.get_target_layer()
        else:
            raise ValueError(f"无法自动获取模型 {model_name} 的目标层")



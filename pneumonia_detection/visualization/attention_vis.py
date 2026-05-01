"""注意力可视化模块"""
from typing import Optional, List
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')

import cv2

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def get_attention_maps_vit(
    model: nn.Module,
    image: torch.Tensor,
    device: torch.device
) -> List[np.ndarray]:
    """
    获取ViT模型的注意力图
    
    Args:
        model: ViT模型
        image: 输入图像张量 [1, 3, H, W]
        device: 计算设备
    
    Returns:
        List[np.ndarray]: 每层的注意力图列表
    """
    model.eval()
    attention_maps = []
    
    # 注册钩子来捕获注意力
    hooks = []
    
    def attention_hook(module, input, output):
        # ViT的注意力输出
        attention_maps.append(output.detach().cpu())
    
    # 为每个transformer块的注意力层注册钩子
    for block in model.backbone.encoder.layers:
        hook = block.self_attention.register_forward_hook(attention_hook)
        hooks.append(hook)
    
    # 前向传播
    with torch.no_grad():
        image = image.to(device)
        _ = model(image)
    
    # 移除钩子
    for hook in hooks:
        hook.remove()
    
    return attention_maps


def visualize_attention(
    model: nn.Module,
    image: torch.Tensor,
    original_image: np.ndarray,
    class_names: List[str],
    device: torch.device,
    save_path: Optional[str] = None,
    figsize: tuple = (15, 4),
    dpi: int = 300
) -> plt.Figure:
    """
    可视化ViT模型的注意力
    
    Args:
        model: ViT模型
        image: 预处理后的图像张量
        original_image: 原始图像
        class_names: 类别名称列表
        device: 计算设备
        save_path: 保存路径
        figsize: 图像尺寸
        dpi: 分辨率
    
    Returns:
        plt.Figure: 图像对象
    """
    model.eval()
    
    # 获取预测结果
    with torch.no_grad():
        output = model(image.to(device))
        probs = F.softmax(output, dim=1)[0]
        pred_class = output.argmax(dim=1).item()
    
    # 获取注意力图（这里使用简化的方法，取最后一层的CLS token注意力）
    # 由于ViT结构的复杂性，这里提供一个通用的可视化方法
    
    # 计算注意力 rollout
    attention_rollout = compute_attention_rollout(model, image, device)
    
    # 调整尺寸
    h, w = original_image.shape[:2]
    attention_map = cv2.resize(attention_rollout, (w, h))
    
    # 创建热力图
    heatmap = cv2.applyColorMap(np.uint8(255 * attention_map), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    
    # 叠加
    overlay = np.float32(heatmap) / 255 * 0.5 + np.float32(original_image) / 255 * 0.5
    overlay = np.uint8(255 * overlay)
    
    # 绘图
    fig, axes = plt.subplots(1, 4, figsize=figsize)
    
    # 原始图像
    axes[0].imshow(original_image)
    axes[0].set_title('原始图像', fontsize=11, fontweight='bold')
    axes[0].axis('off')
    
    # 注意力图
    axes[1].imshow(attention_map, cmap='jet')
    axes[1].set_title('注意力图', fontsize=11, fontweight='bold')
    axes[1].axis('off')
    
    # 叠加
    axes[2].imshow(overlay)
    axes[2].set_title('注意力叠加', fontsize=11, fontweight='bold')
    axes[2].axis('off')
    
    # 预测结果柱状图
    colors = ['green' if i == pred_class else 'blue' for i in range(len(class_names))]
    bars = axes[3].barh(class_names, probs.cpu().numpy() * 100, color=colors)
    axes[3].set_xlabel('置信度 (%)', fontsize=10)
    axes[3].set_title('预测结果', fontsize=11, fontweight='bold')
    axes[3].set_xlim(0, 100)
    
    # 在柱子上显示数值
    for bar, prob in zip(bars, probs.cpu().numpy()):
        axes[3].text(bar.get_width() + 1, bar.get_y() + bar.get_height()/2,
                    f'{prob*100:.1f}%', va='center', fontsize=9)
    
    plt.tight_layout()
    
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=dpi, bbox_inches='tight')
        print(f"✓ 注意力可视化已保存: {save_path}")
    
    return fig


def compute_attention_rollout(
    model: nn.Module,
    image: torch.Tensor,
    device: torch.device
) -> np.ndarray:
    """
    计算注意力rollout
    
    这是一种聚合多层注意力的方法，可以更好地显示模型关注的区域
    
    Args:
        model: 模型
        image: 输入图像
        device: 计算设备
    
    Returns:
        np.ndarray: 注意力图
    """
    model.eval()
    
    # 对于不同的模型架构，使用不同的方法
    model_name = getattr(model, 'model_name', '').lower()
    
    if 'vit' in model_name:
        # ViT模型
        return _compute_vit_attention(model, image, device)
    elif 'swin' in model_name:
        # Swin Transformer
        return _compute_swin_attention(model, image, device)
    else:
        # 对于CNN模型，使用CAM-like方法
        return _compute_cnn_attention(model, image, device)


def _compute_vit_attention(
    model: nn.Module,
    image: torch.Tensor,
    device: torch.device
) -> np.ndarray:
    """计算ViT的注意力"""
    image = image.to(device)
    
    # 简化版本：使用梯度作为注意力近似
    image.requires_grad = True
    output = model(image)
    pred = output.argmax(dim=1)
    
    # 反向传播
    model.zero_grad()
    one_hot = torch.zeros_like(output)
    one_hot[0, pred] = 1
    output.backward(gradient=one_hot)
    
    # 获取输入梯度
    gradients = image.grad.data.abs()
    
    # 取通道平均
    attention = gradients.mean(dim=1).squeeze().cpu().numpy()
    
    # 归一化
    attention = (attention - attention.min()) / (attention.max() - attention.min() + 1e-8)
    
    return attention


def _compute_swin_attention(
    model: nn.Module,
    image: torch.Tensor,
    device: torch.device
) -> np.ndarray:
    """计算Swin Transformer的注意力"""
    # 使用与ViT相同的梯度方法
    return _compute_vit_attention(model, image, device)


def _compute_cnn_attention(
    model: nn.Module,
    image: torch.Tensor,
    device: torch.device
) -> np.ndarray:
    """计算CNN的注意力（使用CAM方法）"""
    image = image.to(device)
    
    # 使用梯度近似
    image.requires_grad = True
    output = model(image)
    pred = output.argmax(dim=1)
    
    model.zero_grad()
    one_hot = torch.zeros_like(output)
    one_hot[0, pred] = 1
    output.backward(gradient=one_hot)
    
    gradients = image.grad.data.abs()
    attention = gradients.mean(dim=1).squeeze().cpu().numpy()
    attention = (attention - attention.min()) / (attention.max() - attention.min() + 1e-8)
    
    return attention


def visualize_multi_head_attention(
    attention_weights: torch.Tensor,
    num_heads: int = 8,
    save_path: Optional[str] = None,
    figsize: tuple = (16, 8),
    dpi: int = 300
) -> plt.Figure:
    """
    可视化多头注意力
    
    Args:
        attention_weights: 注意力权重 [batch, heads, seq, seq]
        num_heads: 要显示的头数
        save_path: 保存路径
        figsize: 图像尺寸
        dpi: 分辨率
    
    Returns:
        plt.Figure: 图像对象
    """
    # 取第一个样本
    attn = attention_weights[0].cpu().numpy()
    
    nrows = 2
    ncols = (num_heads + 1) // 2
    
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize)
    axes = axes.flatten()
    
    for i in range(min(num_heads, len(axes))):
        im = axes[i].imshow(attn[i], cmap='viridis')
        axes[i].set_title(f'Head {i+1}', fontsize=10)
        axes[i].axis('off')
        plt.colorbar(im, ax=axes[i], fraction=0.046)
    
    # 隐藏多余的子图
    for i in range(num_heads, len(axes)):
        axes[i].axis('off')
    
    plt.suptitle('多头注意力可视化', fontsize=14, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=dpi, bbox_inches='tight')
        print(f"✓ 多头注意力可视化已保存: {save_path}")
    
    return fig



"""混淆矩阵可视化模块"""
from typing import List, Optional
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')

import seaborn as sns

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def plot_confusion_matrix(
    conf_matrix: np.ndarray,
    class_names: List[str],
    save_path: Optional[str] = None,
    normalize: bool = True,
    figsize: tuple = (8, 6),
    dpi: int = 300,
    cmap: str = 'Blues',
    title: str = '混淆矩阵'
) -> plt.Figure:
    """
    绘制混淆矩阵热力图
    
    Args:
        conf_matrix: 混淆矩阵
        class_names: 类别名称列表
        save_path: 保存路径
        normalize: 是否归一化
        figsize: 图像尺寸
        dpi: 分辨率
        cmap: 颜色映射
        title: 标题
    
    Returns:
        plt.Figure: 图像对象
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    if normalize:
        # 按行归一化（每个真实类别的比例）
        conf_matrix_normalized = conf_matrix.astype('float') / conf_matrix.sum(axis=1, keepdims=True)
        conf_matrix_normalized = np.nan_to_num(conf_matrix_normalized)  # 处理除零
        display_matrix = conf_matrix_normalized
        fmt = '.2%'
        vmax = 1.0
    else:
        display_matrix = conf_matrix
        fmt = 'd'
        vmax = None
    
    # 绘制热力图
    sns.heatmap(
        display_matrix,
        annot=True,
        fmt=fmt,
        cmap=cmap,
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax,
        vmin=0,
        vmax=vmax,
        square=True,
        linewidths=0.5,
        cbar_kws={'shrink': 0.8}
    )
    
    ax.set_xlabel('预测类别', fontsize=12)
    ax.set_ylabel('真实类别', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    
    # 旋转x轴标签
    plt.setp(ax.get_xticklabels(), rotation=45, ha='right')
    plt.setp(ax.get_yticklabels(), rotation=0)
    
    plt.tight_layout()
    
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=dpi, bbox_inches='tight')
        print(f"✓ 混淆矩阵已保存: {save_path}")
    
    return fig


def plot_confusion_matrix_comparison(
    matrices: dict,
    class_names: List[str],
    save_path: Optional[str] = None,
    figsize: tuple = (15, 5),
    dpi: int = 300
) -> plt.Figure:
    """
    并排比较多个模型的混淆矩阵
    
    Args:
        matrices: 混淆矩阵字典 {模型名: 混淆矩阵}
        class_names: 类别名称列表
        save_path: 保存路径
        figsize: 图像尺寸
        dpi: 分辨率
    
    Returns:
        plt.Figure: 图像对象
    """
    n_models = len(matrices)
    fig, axes = plt.subplots(1, n_models, figsize=figsize)
    
    if n_models == 1:
        axes = [axes]
    
    for ax, (name, matrix) in zip(axes, matrices.items()):
        # 归一化
        matrix_norm = matrix.astype('float') / matrix.sum(axis=1, keepdims=True)
        matrix_norm = np.nan_to_num(matrix_norm)
        
        sns.heatmap(
            matrix_norm,
            annot=True,
            fmt='.2%',
            cmap='Blues',
            xticklabels=class_names,
            yticklabels=class_names,
            ax=ax,
            vmin=0,
            vmax=1,
            square=True,
            linewidths=0.5,
            cbar=False
        )
        
        ax.set_xlabel('预测类别', fontsize=10)
        ax.set_ylabel('真实类别', fontsize=10)
        ax.set_title(name, fontsize=12, fontweight='bold')
        
        plt.setp(ax.get_xticklabels(), rotation=45, ha='right')
        plt.setp(ax.get_yticklabels(), rotation=0)
    
    plt.suptitle('混淆矩阵对比', fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=dpi, bbox_inches='tight')
        print(f"✓ 混淆矩阵对比图已保存: {save_path}")
    
    return fig


def plot_normalized_and_raw_confusion_matrix(
    conf_matrix: np.ndarray,
    class_names: List[str],
    save_path: Optional[str] = None,
    figsize: tuple = (14, 5),
    dpi: int = 300
) -> plt.Figure:
    """
    同时显示归一化和原始混淆矩阵
    
    Args:
        conf_matrix: 混淆矩阵
        class_names: 类别名称列表
        save_path: 保存路径
        figsize: 图像尺寸
        dpi: 分辨率
    
    Returns:
        plt.Figure: 图像对象
    """
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    
    # 原始矩阵
    ax1 = axes[0]
    sns.heatmap(
        conf_matrix,
        annot=True,
        fmt='d',
        cmap='Blues',
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax1,
        square=True,
        linewidths=0.5
    )
    ax1.set_xlabel('预测类别', fontsize=11)
    ax1.set_ylabel('真实类别', fontsize=11)
    ax1.set_title('混淆矩阵 (样本数)', fontsize=12, fontweight='bold')
    plt.setp(ax1.get_xticklabels(), rotation=45, ha='right')
    
    # 归一化矩阵
    ax2 = axes[1]
    conf_matrix_norm = conf_matrix.astype('float') / conf_matrix.sum(axis=1, keepdims=True)
    conf_matrix_norm = np.nan_to_num(conf_matrix_norm)
    
    sns.heatmap(
        conf_matrix_norm,
        annot=True,
        fmt='.2%',
        cmap='Blues',
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax2,
        vmin=0,
        vmax=1,
        square=True,
        linewidths=0.5
    )
    ax2.set_xlabel('预测类别', fontsize=11)
    ax2.set_ylabel('真实类别', fontsize=11)
    ax2.set_title('混淆矩阵 (百分比)', fontsize=12, fontweight='bold')
    plt.setp(ax2.get_xticklabels(), rotation=45, ha='right')
    
    plt.tight_layout()
    
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=dpi, bbox_inches='tight')
        print(f"✓ 混淆矩阵已保存: {save_path}")
    
    return fig


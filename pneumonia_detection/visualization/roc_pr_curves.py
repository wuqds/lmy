"""ROC曲线和PR曲线可视化模块"""
from typing import List, Optional, Dict
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')

from sklearn.metrics import roc_curve, auc, precision_recall_curve, average_precision_score
from sklearn.preprocessing import label_binarize

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def plot_roc_curve(
    labels: np.ndarray,
    probs: np.ndarray,
    class_names: List[str],
    save_path: Optional[str] = None,
    figsize: tuple = (8, 6),
    dpi: int = 300
) -> plt.Figure:
    """
    绘制ROC曲线
    
    Args:
        labels: 真实标签
        probs: 预测概率 [N, num_classes]
        class_names: 类别名称列表
        save_path: 保存路径
        figsize: 图像尺寸
        dpi: 分辨率
    
    Returns:
        plt.Figure: 图像对象
    """
    n_classes = len(class_names)
    
    fig, ax = plt.subplots(figsize=figsize)
    
    if n_classes == 2:
        # 二分类
        fpr, tpr, _ = roc_curve(labels, probs[:, 1])
        roc_auc = auc(fpr, tpr)
        
        ax.plot(fpr, tpr, 'b-', linewidth=2,
                label=f'ROC曲线 (AUC = {roc_auc:.4f})')
    else:
        # 多分类 - 为每个类别绘制ROC曲线
        labels_bin = label_binarize(labels, classes=range(n_classes))
        
        colors = plt.cm.Set1(range(n_classes))
        
        for i, (name, color) in enumerate(zip(class_names, colors)):
            fpr, tpr, _ = roc_curve(labels_bin[:, i], probs[:, i])
            roc_auc = auc(fpr, tpr)
            ax.plot(fpr, tpr, color=color, linewidth=2,
                    label=f'{name} (AUC = {roc_auc:.4f})')
        
        # 计算宏平均ROC
        fpr_macro, tpr_macro = compute_macro_roc(labels_bin, probs, n_classes)
        roc_auc_macro = auc(fpr_macro, tpr_macro)
        ax.plot(fpr_macro, tpr_macro, 'k--', linewidth=2,
                label=f'宏平均 (AUC = {roc_auc_macro:.4f})')
    
    # 绘制对角线
    ax.plot([0, 1], [0, 1], 'r--', linewidth=1.5, alpha=0.7, label='随机分类器')
    
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('假阳性率 (FPR)', fontsize=12)
    ax.set_ylabel('真阳性率 (TPR)', fontsize=12)
    ax.set_title('ROC曲线', fontsize=14, fontweight='bold')
    ax.legend(loc='lower right', fontsize=10)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=dpi, bbox_inches='tight')
        print(f"✓ ROC曲线已保存: {save_path}")
    
    return fig


def plot_pr_curve(
    labels: np.ndarray,
    probs: np.ndarray,
    class_names: List[str],
    save_path: Optional[str] = None,
    figsize: tuple = (8, 6),
    dpi: int = 300
) -> plt.Figure:
    """
    绘制PR曲线（精确率-召回率曲线）
    
    Args:
        labels: 真实标签
        probs: 预测概率 [N, num_classes]
        class_names: 类别名称列表
        save_path: 保存路径
        figsize: 图像尺寸
        dpi: 分辨率
    
    Returns:
        plt.Figure: 图像对象
    """
    n_classes = len(class_names)
    
    fig, ax = plt.subplots(figsize=figsize)
    
    if n_classes == 2:
        # 二分类
        precision, recall, _ = precision_recall_curve(labels, probs[:, 1])
        ap = average_precision_score(labels, probs[:, 1])
        
        ax.plot(recall, precision, 'b-', linewidth=2,
                label=f'PR曲线 (AP = {ap:.4f})')
    else:
        # 多分类
        labels_bin = label_binarize(labels, classes=range(n_classes))
        
        colors = plt.cm.Set1(range(n_classes))
        
        for i, (name, color) in enumerate(zip(class_names, colors)):
            precision, recall, _ = precision_recall_curve(labels_bin[:, i], probs[:, i])
            ap = average_precision_score(labels_bin[:, i], probs[:, i])
            ax.plot(recall, precision, color=color, linewidth=2,
                    label=f'{name} (AP = {ap:.4f})')
    
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('召回率 (Recall)', fontsize=12)
    ax.set_ylabel('精确率 (Precision)', fontsize=12)
    ax.set_title('PR曲线', fontsize=14, fontweight='bold')
    ax.legend(loc='lower left', fontsize=10)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=dpi, bbox_inches='tight')
        print(f"✓ PR曲线已保存: {save_path}")
    
    return fig


def compute_macro_roc(labels_bin: np.ndarray, probs: np.ndarray, n_classes: int):
    """计算宏平均ROC曲线"""
    all_fpr = np.unique(np.concatenate([
        roc_curve(labels_bin[:, i], probs[:, i])[0]
        for i in range(n_classes)
    ]))
    
    mean_tpr = np.zeros_like(all_fpr)
    for i in range(n_classes):
        fpr, tpr, _ = roc_curve(labels_bin[:, i], probs[:, i])
        mean_tpr += np.interp(all_fpr, fpr, tpr)
    
    mean_tpr /= n_classes
    
    return all_fpr, mean_tpr


def plot_roc_comparison(
    results: Dict[str, Dict],
    class_names: List[str],
    save_path: Optional[str] = None,
    figsize: tuple = (8, 6),
    dpi: int = 300
) -> plt.Figure:
    """
    比较多个模型的ROC曲线
    
    Args:
        results: 模型结果字典 {模型名: {'labels': ..., 'probabilities': ...}}
        class_names: 类别名称列表
        save_path: 保存路径
        figsize: 图像尺寸
        dpi: 分辨率
    
    Returns:
        plt.Figure: 图像对象
    """
    fig, ax = plt.subplots(figsize=figsize)
    
    colors = plt.cm.tab10(range(len(results)))
    
    for (name, result), color in zip(results.items(), colors):
        labels = result['labels']
        probs = result['probabilities']
        
        if len(class_names) == 2:
            fpr, tpr, _ = roc_curve(labels, probs[:, 1])
            roc_auc = auc(fpr, tpr)
            ax.plot(fpr, tpr, color=color, linewidth=2,
                    label=f'{name} (AUC = {roc_auc:.4f})')
        else:
            labels_bin = label_binarize(labels, classes=range(len(class_names)))
            fpr_macro, tpr_macro = compute_macro_roc(labels_bin, probs, len(class_names))
            roc_auc = auc(fpr_macro, tpr_macro)
            ax.plot(fpr_macro, tpr_macro, color=color, linewidth=2,
                    label=f'{name} (AUC = {roc_auc:.4f})')
    
    ax.plot([0, 1], [0, 1], 'k--', linewidth=1.5, alpha=0.5)
    
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('假阳性率 (FPR)', fontsize=12)
    ax.set_ylabel('真阳性率 (TPR)', fontsize=12)
    ax.set_title('ROC曲线对比', fontsize=14, fontweight='bold')
    ax.legend(loc='lower right', fontsize=10)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=dpi, bbox_inches='tight')
        print(f"✓ ROC对比图已保存: {save_path}")
    
    return fig


def plot_combined_curves(
    labels: np.ndarray,
    probs: np.ndarray,
    class_names: List[str],
    save_path: Optional[str] = None,
    figsize: tuple = (14, 5),
    dpi: int = 300
) -> plt.Figure:
    """
    同时绘制ROC和PR曲线
    
    Args:
        labels: 真实标签
        probs: 预测概率
        class_names: 类别名称列表
        save_path: 保存路径
        figsize: 图像尺寸
        dpi: 分辨率
    
    Returns:
        plt.Figure: 图像对象
    """
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    
    n_classes = len(class_names)
    colors = plt.cm.Set1(range(n_classes))
    
    # ROC曲线
    ax1 = axes[0]
    if n_classes == 2:
        fpr, tpr, _ = roc_curve(labels, probs[:, 1])
        roc_auc = auc(fpr, tpr)
        ax1.plot(fpr, tpr, 'b-', linewidth=2, label=f'AUC = {roc_auc:.4f}')
    else:
        labels_bin = label_binarize(labels, classes=range(n_classes))
        for i, (name, color) in enumerate(zip(class_names, colors)):
            fpr, tpr, _ = roc_curve(labels_bin[:, i], probs[:, i])
            roc_auc = auc(fpr, tpr)
            ax1.plot(fpr, tpr, color=color, linewidth=2,
                    label=f'{name} (AUC = {roc_auc:.4f})')
    
    ax1.plot([0, 1], [0, 1], 'r--', linewidth=1.5, alpha=0.7)
    ax1.set_xlabel('假阳性率 (FPR)', fontsize=11)
    ax1.set_ylabel('真阳性率 (TPR)', fontsize=11)
    ax1.set_title('ROC曲线', fontsize=12, fontweight='bold')
    ax1.legend(loc='lower right', fontsize=9)
    ax1.grid(True, alpha=0.3)
    
    # PR曲线
    ax2 = axes[1]
    if n_classes == 2:
        precision, recall, _ = precision_recall_curve(labels, probs[:, 1])
        ap = average_precision_score(labels, probs[:, 1])
        ax2.plot(recall, precision, 'b-', linewidth=2, label=f'AP = {ap:.4f}')
    else:
        for i, (name, color) in enumerate(zip(class_names, colors)):
            precision, recall, _ = precision_recall_curve(labels_bin[:, i], probs[:, i])
            ap = average_precision_score(labels_bin[:, i], probs[:, i])
            ax2.plot(recall, precision, color=color, linewidth=2,
                    label=f'{name} (AP = {ap:.4f})')
    
    ax2.set_xlabel('召回率 (Recall)', fontsize=11)
    ax2.set_ylabel('精确率 (Precision)', fontsize=11)
    ax2.set_title('PR曲线', fontsize=12, fontweight='bold')
    ax2.legend(loc='lower left', fontsize=9)
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=dpi, bbox_inches='tight')
        print(f"✓ ROC/PR曲线已保存: {save_path}")
    
    return fig


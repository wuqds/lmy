"""训练曲线可视化模块"""
from typing import Dict, List, Optional
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # 非交互式后端


def _smooth(values: List[float], window: int = 5) -> List[float]:
    """Savitzky-Golay 平滑，数据点不足时退化为均值平滑"""
    if len(values) < window:
        return values
    try:
        from scipy.signal import savgol_filter
        return savgol_filter(values, window_length=min(window, len(values) | 1), polyorder=2).tolist()
    except ImportError:
        # 无 scipy 时用简单移动平均
        kernel = np.ones(window) / window
        padded = np.pad(values, (window // 2, window // 2), mode='edge')
        return np.convolve(padded, kernel, mode='valid').tolist()

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def plot_training_history(
    history: Dict[str, List[float]],
    save_path: Optional[str] = None,
    figsize: tuple = (14, 5),
    dpi: int = 300
) -> plt.Figure:
    """
    绘制训练历史曲线
    
    Args:
        history: 训练历史字典，包含 train_loss, val_loss, train_acc, val_acc, lr
        save_path: 保存路径
        figsize: 图像尺寸
        dpi: 分辨率
    
    Returns:
        plt.Figure: 图像对象
    """
    fig, axes = plt.subplots(1, 3, figsize=figsize)
    
    epochs = range(1, len(history['train_loss']) + 1)
    ep_list = list(epochs)

    train_loss_s = _smooth(history['train_loss'])
    val_loss_s   = _smooth(history['val_loss'])
    train_acc_s  = _smooth(history['train_acc'])
    val_acc_s    = _smooth(history['val_acc'])

    # 损失曲线
    ax1 = axes[0]
    ax1.plot(ep_list, history['train_loss'], color='#90CAF9', alpha=0.35, linewidth=1)
    ax1.plot(ep_list, history['val_loss'],   color='#EF9A9A', alpha=0.35, linewidth=1)
    ax1.plot(ep_list, train_loss_s, 'b-', label='训练损失', linewidth=2)
    ax1.plot(ep_list, val_loss_s,   'r-', label='验证损失', linewidth=2)
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('损失', fontsize=12)
    ax1.set_title('损失曲线', fontsize=14, fontweight='bold')
    ax1.legend(loc='upper right', fontsize=10)
    ax1.grid(True, alpha=0.3)

    # 标记最小验证损失
    min_val_loss_idx = history['val_loss'].index(min(history['val_loss']))
    ax1.axvline(x=min_val_loss_idx + 1, color='green', linestyle='--', alpha=0.5)
    ax1.scatter([min_val_loss_idx + 1], [history['val_loss'][min_val_loss_idx]],
                color='green', s=100, zorder=5, label=f'最佳 (Epoch {min_val_loss_idx + 1})')

    # 准确率曲线
    ax2 = axes[1]
    ax2.plot(ep_list, [a * 100 for a in history['train_acc']], color='#90CAF9', alpha=0.35, linewidth=1)
    ax2.plot(ep_list, [a * 100 for a in history['val_acc']],   color='#EF9A9A', alpha=0.35, linewidth=1)
    ax2.plot(ep_list, [a * 100 for a in train_acc_s], 'b-', label='训练准确率', linewidth=2)
    ax2.plot(ep_list, [a * 100 for a in val_acc_s],   'r-', label='验证准确率', linewidth=2)
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('准确率 (%)', fontsize=12)
    ax2.set_title('准确率曲线', fontsize=14, fontweight='bold')
    ax2.legend(loc='lower right', fontsize=10)
    ax2.grid(True, alpha=0.3)

    # 标记最高验证准确率
    max_val_acc_idx = history['val_acc'].index(max(history['val_acc']))
    ax2.scatter([max_val_acc_idx + 1], [history['val_acc'][max_val_acc_idx] * 100],
                color='green', s=100, zorder=5)
    
    # 学习率曲线
    ax3 = axes[2]
    ax3.plot(epochs, history['lr'], 'g-', linewidth=2)
    ax3.set_xlabel('Epoch', fontsize=12)
    ax3.set_ylabel('学习率', fontsize=12)
    ax3.set_title('学习率变化', fontsize=14, fontweight='bold')
    ax3.set_yscale('log')
    ax3.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=dpi, bbox_inches='tight')
        print(f"[OK] 训练曲线已保存: {save_path}", flush=True)
    
    return fig


def plot_loss_comparison(
    histories: Dict[str, Dict[str, List[float]]],
    save_path: Optional[str] = None,
    figsize: tuple = (12, 5),
    dpi: int = 300
) -> plt.Figure:
    """
    比较多个模型的损失曲线
    
    Args:
        histories: 多个模型的训练历史 {模型名: history字典}
        save_path: 保存路径
        figsize: 图像尺寸
        dpi: 分辨率
    
    Returns:
        plt.Figure: 图像对象
    """
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    
    colors = plt.cm.tab10(range(len(histories)))
    
    # 训练损失比较
    ax1 = axes[0]
    for (name, history), color in zip(histories.items(), colors):
        ep = range(1, len(history['train_loss']) + 1)
        ep_list = list(ep)
        ax1.plot(ep_list, history['train_loss'], color=color, alpha=0.25, linewidth=1)
        ax1.plot(ep_list, _smooth(history['train_loss']), color=color, label=name, linewidth=2)
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('训练损失', fontsize=12)
    ax1.set_title('训练损失对比', fontsize=14, fontweight='bold')
    ax1.legend(loc='upper right', fontsize=10)
    ax1.grid(True, alpha=0.3)

    # 验证损失比较
    ax2 = axes[1]
    for (name, history), color in zip(histories.items(), colors):
        ep = range(1, len(history['val_loss']) + 1)
        ep_list = list(ep)
        ax2.plot(ep_list, history['val_loss'], color=color, alpha=0.25, linewidth=1)
        ax2.plot(ep_list, _smooth(history['val_loss']), color=color, label=name, linewidth=2)
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('验证损失', fontsize=12)
    ax2.set_title('验证损失对比', fontsize=14, fontweight='bold')
    ax2.legend(loc='upper right', fontsize=10)
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=dpi, bbox_inches='tight')
        print(f"[OK] 损失对比图已保存: {save_path}", flush=True)
    
    return fig


def plot_metrics_bar(
    metrics_dict: Dict[str, Dict[str, float]],
    save_path: Optional[str] = None,
    figsize: tuple = (12, 6),
    dpi: int = 300
) -> plt.Figure:
    """
    绘制多个模型的指标柱状图对比
    
    Args:
        metrics_dict: 模型指标字典 {模型名: {指标名: 值}}
        save_path: 保存路径
        figsize: 图像尺寸
        dpi: 分辨率
    
    Returns:
        plt.Figure: 图像对象
    """
    import numpy as np
    
    models = list(metrics_dict.keys())
    metrics = ['accuracy', 'precision', 'recall', 'f1']
    metric_names = ['准确率', '精确率', '召回率', 'F1分数']
    
    x = np.arange(len(models))
    width = 0.2
    
    fig, ax = plt.subplots(figsize=figsize)
    
    colors = ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D']
    
    for i, (metric, name, color) in enumerate(zip(metrics, metric_names, colors)):
        values = [metrics_dict[model].get(metric, 0) * 100 for model in models]
        bars = ax.bar(x + i * width, values, width, label=name, color=color, alpha=0.8)
        
        # 在柱子上显示数值
        for bar, val in zip(bars, values):
            ax.annotate(f'{val:.1f}',
                       xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                       xytext=(0, 3),
                       textcoords="offset points",
                       ha='center', va='bottom', fontsize=8)
    
    ax.set_xlabel('模型', fontsize=12)
    ax.set_ylabel('性能 (%)', fontsize=12)
    ax.set_title('模型性能对比', fontsize=14, fontweight='bold')
    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels(models, rotation=45, ha='right')
    ax.legend(loc='upper right', fontsize=10)
    ax.grid(True, alpha=0.3, axis='y')
    ax.set_ylim(0, 105)
    
    plt.tight_layout()
    
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=dpi, bbox_inches='tight')
        print(f"[OK] 指标对比图已保存: {save_path}", flush=True)
    
    return fig


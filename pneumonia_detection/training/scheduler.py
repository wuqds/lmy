"""学习率调度器模块"""
import torch.optim as optim
from torch.optim.lr_scheduler import (
    CosineAnnealingLR,
    StepLR,
    ReduceLROnPlateau,
    OneCycleLR,
    CosineAnnealingWarmRestarts,
    LinearLR,
    SequentialLR,
)
from typing import Optional


def get_scheduler(
    optimizer: optim.Optimizer,
    scheduler_name: str = 'cosine',
    epochs: int = 50,
    steps_per_epoch: Optional[int] = None,
    **kwargs
):
    """
    获取学习率调度器
    
    Args:
        optimizer: 优化器
        scheduler_name: 调度器名称
        epochs: 总训练轮数
        steps_per_epoch: 每轮的步数（用于OneCycleLR）
        **kwargs: 其他参数
    
    Returns:
        学习率调度器
    """
    if scheduler_name == 'cosine':
        # 余弦退火调度器
        return CosineAnnealingLR(
            optimizer,
            T_max=kwargs.get('T_max', epochs),
            eta_min=kwargs.get('eta_min', 1e-6)
        )
    
    elif scheduler_name == 'warmup_cosine':
        # 线性预热 + 余弦退火（推荐用于平滑曲线）
        warmup_epochs = int(kwargs.get('warmup_epochs', 3))
        warmup = LinearLR(
            optimizer,
            start_factor=1e-3,
            end_factor=1.0,
            total_iters=warmup_epochs,
        )
        cosine = CosineAnnealingLR(
            optimizer,
            T_max=max(epochs - warmup_epochs, 1),
            eta_min=kwargs.get('eta_min', 1e-6),
        )
        return SequentialLR(
            optimizer,
            schedulers=[warmup, cosine],
            milestones=[warmup_epochs],
        )

    elif scheduler_name == 'cosine_warmup':
        # 带热重启的余弦退火
        return CosineAnnealingWarmRestarts(
            optimizer,
            T_0=kwargs.get('T_0', 10),
            T_mult=kwargs.get('T_mult', 2),
            eta_min=kwargs.get('eta_min', 1e-6)
        )
    
    elif scheduler_name == 'step':
        # 阶梯式衰减
        return StepLR(
            optimizer,
            step_size=kwargs.get('step_size', 10),
            gamma=kwargs.get('gamma', 0.1)
        )
    
    elif scheduler_name == 'plateau':
        # 自适应衰减（当指标不再改善时）
        return ReduceLROnPlateau(
            optimizer,
            mode=kwargs.get('mode', 'min'),
            factor=kwargs.get('factor', 0.5),
            patience=kwargs.get('patience', 5),
            min_lr=kwargs.get('min_lr', 1e-6),
            verbose=True
        )
    
    elif scheduler_name == 'onecycle':
        # One Cycle调度器
        if steps_per_epoch is None:
            raise ValueError("OneCycleLR需要steps_per_epoch参数")
        return OneCycleLR(
            optimizer,
            max_lr=kwargs.get('max_lr', 0.01),
            epochs=epochs,
            steps_per_epoch=steps_per_epoch,
            pct_start=kwargs.get('pct_start', 0.3),
            anneal_strategy=kwargs.get('anneal_strategy', 'cos')
        )
    
    else:
        raise ValueError(f"未知的调度器: {scheduler_name}")


class WarmupScheduler:
    """
    学习率预热包装器
    
    在训练初期线性增加学习率，避免训练不稳定
    """
    
    def __init__(
        self,
        optimizer: optim.Optimizer,
        warmup_epochs: int,
        base_scheduler,
        warmup_start_lr: float = 1e-7
    ):
        """
        初始化
        
        Args:
            optimizer: 优化器
            warmup_epochs: 预热轮数
            base_scheduler: 基础调度器
            warmup_start_lr: 预热起始学习率
        """
        self.optimizer = optimizer
        self.warmup_epochs = warmup_epochs
        self.base_scheduler = base_scheduler
        self.warmup_start_lr = warmup_start_lr
        
        # 保存目标学习率
        self.target_lrs = [group['lr'] for group in optimizer.param_groups]
        
        # 计算预热步长
        self.warmup_steps = [
            (target_lr - warmup_start_lr) / warmup_epochs
            for target_lr in self.target_lrs
        ]
        
        self.current_epoch = 0
        
        # 设置初始学习率
        for group in optimizer.param_groups:
            group['lr'] = warmup_start_lr
    
    def step(self, epoch: Optional[int] = None, metrics: Optional[float] = None):
        """
        更新学习率
        
        Args:
            epoch: 当前轮数
            metrics: 指标值（用于ReduceLROnPlateau）
        """
        if epoch is not None:
            self.current_epoch = epoch
        else:
            self.current_epoch += 1
        
        if self.current_epoch <= self.warmup_epochs:
            # 预热阶段
            for i, group in enumerate(self.optimizer.param_groups):
                group['lr'] = self.warmup_start_lr + self.warmup_steps[i] * self.current_epoch
        else:
            # 使用基础调度器
            if isinstance(self.base_scheduler, ReduceLROnPlateau) and metrics is not None:
                self.base_scheduler.step(metrics)
            else:
                self.base_scheduler.step()
    
    def get_last_lr(self):
        """获取当前学习率"""
        return [group['lr'] for group in self.optimizer.param_groups]


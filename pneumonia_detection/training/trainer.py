"""训练器模块"""
import os
import time
from typing import Dict, Optional, List, Tuple
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import numpy as np

from .losses import get_loss_function
from .scheduler import get_scheduler, WarmupScheduler


class EarlyStopping:
    """早停机制"""
    
    def __init__(
        self,
        patience: int = 10,
        min_delta: float = 0.001,
        mode: str = 'min'
    ):
        """
        初始化早停
        
        Args:
            patience: 容忍轮数
            min_delta: 最小改善量
            mode: 'min'表示监控值越小越好，'max'表示越大越好
        """
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_score = None
        self.early_stop = False
    
    def __call__(self, score: float) -> bool:
        """
        检查是否应该早停
        
        Args:
            score: 当前分数
        
        Returns:
            bool: 是否应该早停
        """
        if self.best_score is None:
            self.best_score = score
            return False
        
        if self.mode == 'min':
            improved = score < self.best_score - self.min_delta
        else:
            improved = score > self.best_score + self.min_delta
        
        if improved:
            self.best_score = score
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        
        return self.early_stop


class Trainer:
    """
    统一的训练器类
    
    支持多种模型的训练、验证和评估
    """
    
    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        device: torch.device,
        config: dict,
        checkpoint_dir: str = './outputs/checkpoints',
        log_dir: str = './outputs/logs',
        run_name: Optional[str] = None,
        create_alias_checkpoints: bool = True
    ):
        """
        初始化训练器
        
        Args:
            model: 模型
            train_loader: 训练数据加载器
            val_loader: 验证数据加载器
            device: 计算设备
            config: 配置字典
            checkpoint_dir: 模型保存目录
            log_dir: 日志保存目录
        """
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.config = config
        self.create_alias_checkpoints = create_alias_checkpoints

        model_name = getattr(self.model, 'model_name', None) or config.get('model', {}).get('name', 'model')
        now = time.strftime('%Y%m%d_%H%M%S', time.localtime())
        ms = int((time.time() * 1000) % 1000)
        default_run_name = f'{now}_{ms:03d}'
        raw_run_name = run_name or default_run_name
        safe_run_name = ''.join(ch if (ch.isalnum() or ch in ('-', '_', '.')) else '_' for ch in str(raw_run_name))
        self.run_id = f'{model_name}_{safe_run_name}'
        
        # 创建目录
        self.checkpoint_dir = Path(checkpoint_dir)
        self.log_dir = Path(log_dir) / self.run_id
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        # 训练配置
        train_cfg = config.get('training', {})
        
        # 设置优化器
        opt_cfg = train_cfg.get('optimizer', {})
        self.optimizer = self._create_optimizer(opt_cfg)
        
        # 设置学习率调度器
        sched_cfg = train_cfg.get('scheduler', {})
        self.scheduler = get_scheduler(
            self.optimizer,
            scheduler_name=sched_cfg.get('name', 'cosine'),
            epochs=train_cfg.get('epochs', 50),
            steps_per_epoch=len(train_loader),
            **sched_cfg
        )
        
        # 设置损失函数
        loss_cfg = train_cfg.get('loss', {})
        num_classes = config.get('model', {}).get('num_classes', 2)
        self.criterion = get_loss_function(
            loss_name=loss_cfg.get('name', 'cross_entropy'),
            num_classes=num_classes,
            focal_gamma=loss_cfg.get('focal_gamma', 2.0),
            label_smoothing=loss_cfg.get('label_smoothing', 0.0),
        )
        
        # 早停
        es_cfg = train_cfg.get('early_stopping', {})
        self.early_stopping = None
        if es_cfg.get('enabled', True):
            mode = 'min' if es_cfg.get('monitor', 'val_loss') == 'val_loss' else 'max'
            self.early_stopping = EarlyStopping(
                patience=es_cfg.get('patience', 10),
                min_delta=es_cfg.get('min_delta', 0.001),
                mode=mode
            )
        
        # EMA（指数移动平均）权重，用于验证时降低曲线抖动
        self.ema_decay = train_cfg.get('ema_decay', 0.999)
        self._ema_params: Dict[str, torch.Tensor] = {
            name: param.data.clone()
            for name, param in self.model.named_parameters()
            if param.requires_grad
        }
        self._backup_params: Dict[str, torch.Tensor] = {}

        # TensorBoard
        self.writer = SummaryWriter(log_dir=str(self.log_dir))

        # 训练历史
        self.history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': [],
            'lr': []
        }
        
        # 最佳模型信息
        self.best_val_loss = float('inf')
        self.best_val_acc = 0.0
        self.best_epoch = 0
    
    def _update_ema(self):
        """每个训练 step 后更新 EMA 影子权重"""
        with torch.no_grad():
            for name, param in self.model.named_parameters():
                if param.requires_grad and name in self._ema_params:
                    self._ema_params[name].mul_(self.ema_decay).add_(
                        param.data, alpha=1.0 - self.ema_decay
                    )

    def _apply_ema(self):
        """将模型权重替换为 EMA 权重（验证前调用）"""
        self._backup_params = {}
        for name, param in self.model.named_parameters():
            if param.requires_grad and name in self._ema_params:
                self._backup_params[name] = param.data.clone()
                param.data.copy_(self._ema_params[name])

    def _restore_params(self):
        """恢复训练权重（验证后调用）"""
        for name, param in self.model.named_parameters():
            if param.requires_grad and name in self._backup_params:
                param.data.copy_(self._backup_params[name])
        self._backup_params = {}

    def _create_optimizer(self, opt_cfg: dict) -> optim.Optimizer:
        """创建优化器"""
        opt_name = opt_cfg.get('name', 'adamw').lower()
        lr = opt_cfg.get('lr', 1e-4)
        weight_decay = opt_cfg.get('weight_decay', 0.01)
        
        if opt_name == 'adamw':
            return optim.AdamW(
                self.model.parameters(),
                lr=lr,
                weight_decay=weight_decay,
                betas=tuple(opt_cfg.get('betas', [0.9, 0.999]))
            )
        elif opt_name == 'adam':
            return optim.Adam(
                self.model.parameters(),
                lr=lr,
                weight_decay=weight_decay
            )
        elif opt_name == 'sgd':
            return optim.SGD(
                self.model.parameters(),
                lr=lr,
                momentum=opt_cfg.get('momentum', 0.9),
                weight_decay=weight_decay
            )
        else:
            raise ValueError(f"未知的优化器: {opt_name}")
    
    def train_epoch(self, epoch: int) -> Tuple[float, float]:
        """
        训练一个epoch
        
        Args:
            epoch: 当前epoch数
        
        Returns:
            Tuple[float, float]: (平均损失, 准确率)
        """
        self.model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        
        pbar = tqdm(self.train_loader, desc=f'Epoch {epoch} [Train]')
        
        for images, labels in pbar:
            images = images.to(self.device)
            labels = labels.to(self.device)
            
            # 前向传播
            self.optimizer.zero_grad()
            outputs = self.model(images)
            loss = self.criterion(outputs, labels)
            
            # 反向传播
            loss.backward()
            
            # 梯度裁剪
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            self.optimizer.step()
            self._update_ema()

            # 统计
            total_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            # 更新进度条
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'acc': f'{100.*correct/total:.2f}%'
            })
        
        avg_loss = total_loss / total
        accuracy = correct / total
        
        return avg_loss, accuracy
    
    @torch.no_grad()
    def validate(self, epoch: int) -> Tuple[float, float]:
        """
        验证
        
        Args:
            epoch: 当前epoch数
        
        Returns:
            Tuple[float, float]: (平均损失, 准确率)
        """
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0
        
        pbar = tqdm(self.val_loader, desc=f'Epoch {epoch} [Val]')
        
        for images, labels in pbar:
            images = images.to(self.device)
            labels = labels.to(self.device)
            
            outputs = self.model(images)
            loss = self.criterion(outputs, labels)
            
            total_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'acc': f'{100.*correct/total:.2f}%'
            })
        
        avg_loss = total_loss / total
        accuracy = correct / total
        
        return avg_loss, accuracy
    
    def train(self, epochs: int = 50) -> Dict[str, List[float]]:
        """
        完整训练流程
        
        Args:
            epochs: 训练轮数
        
        Returns:
            Dict[str, List[float]]: 训练历史
        """
        print(f"\n{'='*60}")
        print(f"开始训练 - 共 {epochs} 个 epoch")
        print(f"设备: {self.device}")
        print(f"{'='*60}\n")
        
        start_time = time.time()
        
        for epoch in range(1, epochs + 1):
            epoch_start = time.time()
            
            # 训练
            train_loss, train_acc = self.train_epoch(epoch)

            # 用 EMA 权重验证，使曲线更平滑
            self._apply_ema()
            val_loss, val_acc = self.validate(epoch)
            self._restore_params()
            
            # 更新学习率
            current_lr = self.optimizer.param_groups[0]['lr']
            if isinstance(self.scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                self.scheduler.step(val_loss)
            else:
                self.scheduler.step()
            
            # 记录历史
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)
            self.history['lr'].append(current_lr)
            
            # TensorBoard记录
            self.writer.add_scalar('Loss/train', train_loss, epoch)
            self.writer.add_scalar('Loss/val', val_loss, epoch)
            self.writer.add_scalar('Accuracy/train', train_acc, epoch)
            self.writer.add_scalar('Accuracy/val', val_acc, epoch)
            self.writer.add_scalar('Learning_Rate', current_lr, epoch)

            self._save_checkpoint(epoch, is_best=False)
            
            # 保存最佳模型
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.best_val_acc = val_acc
                self.best_epoch = epoch
                self._save_checkpoint(epoch, is_best=True, save_latest=False)
            
            # 打印epoch总结
            epoch_time = time.time() - epoch_start
            print(f"\nEpoch {epoch}/{epochs} - {epoch_time:.1f}s")
            print(f"  Train Loss: {train_loss:.4f} | Train Acc: {train_acc*100:.2f}%")
            print(f"  Val Loss: {val_loss:.4f} | Val Acc: {val_acc*100:.2f}%")
            print(f"  LR: {current_lr:.2e} | Best Val Loss: {self.best_val_loss:.4f} (Epoch {self.best_epoch})")
            
            # 早停检查
            if self.early_stopping is not None:
                if self.early_stopping(val_loss):
                    print(f"\n早停触发！在 epoch {epoch} 停止训练")
                    break
        
        # 训练完成
        total_time = time.time() - start_time
        print(f"\n{'='*60}")
        print(f"训练完成！")
        print(f"总时间: {total_time/60:.1f} 分钟")
        print(f"最佳验证损失: {self.best_val_loss:.4f} (Epoch {self.best_epoch})")
        print(f"最佳验证准确率: {self.best_val_acc*100:.2f}%")
        print(f"{'='*60}\n")
        
        self.writer.close()
        
        return self.history
    
    def _save_checkpoint(self, epoch: int, is_best: bool = False, save_latest: bool = True):
        """保存检查点"""
        model_name = getattr(self.model, 'model_name', None) or self.config.get('model', {}).get('name', 'model')
        
        checkpoint = {
            'run_id': self.run_id,
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler else None,
            'best_val_loss': self.best_val_loss,
            'best_val_acc': self.best_val_acc,
            'history': self.history,
            'config': self.config
        }
        
        if save_latest:
            latest_path = self.checkpoint_dir / f'{self.run_id}_latest.pth'
            torch.save(checkpoint, latest_path)
            if self.create_alias_checkpoints:
                alias_latest_path = self.checkpoint_dir / f'{model_name}_latest.pth'
                torch.save(checkpoint, alias_latest_path)
        
        # 保存最佳模型
        if is_best:
            best_path = self.checkpoint_dir / f'{self.run_id}_best.pth'
            torch.save(checkpoint, best_path)
            if self.create_alias_checkpoints:
                alias_best_path = self.checkpoint_dir / f'{model_name}_best.pth'
                torch.save(checkpoint, alias_best_path)
            print(f"  [OK] 保存最佳模型: {best_path}", flush=True)
    
    def load_checkpoint(self, checkpoint_path: str):
        """加载检查点"""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        if checkpoint['scheduler_state_dict'] and self.scheduler:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        self.best_val_loss = checkpoint['best_val_loss']
        self.best_val_acc = checkpoint['best_val_acc']
        self.history = checkpoint['history']
        
        print(f"[OK] 加载检查点: {checkpoint_path}", flush=True)
        print(f"  Epoch: {checkpoint['epoch']}")
        print(f"  Best Val Loss: {self.best_val_loss:.4f}")
        
        return checkpoint['epoch']


"""评估器模块"""
from typing import Dict, Optional, Tuple, List
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
from tqdm import tqdm

from .metrics import MetricsCalculator, calculate_metrics


class Evaluator:
    """
    模型评估器
    
    用于评估训练好的模型性能
    """
    
    def __init__(
        self,
        model: nn.Module,
        device: torch.device,
        num_classes: int = 2,
        class_names: Optional[List[str]] = None
    ):
        """
        初始化评估器
        
        Args:
            model: 模型
            device: 计算设备
            num_classes: 类别数
            class_names: 类别名称列表
        """
        self.model = model.to(device)
        self.device = device
        self.num_classes = num_classes
        
        if class_names is None:
            if num_classes == 2:
                self.class_names = ['正常', '肺炎']
            else:
                self.class_names = ['正常', '细菌性肺炎', '病毒性肺炎']
        else:
            self.class_names = class_names
        
        self.metrics_calculator = MetricsCalculator(
            num_classes=num_classes,
            class_names=self.class_names
        )
    
    @torch.no_grad()
    def evaluate(
        self,
        data_loader: DataLoader,
        return_predictions: bool = False
    ) -> Dict:
        """
        评估模型
        
        Args:
            data_loader: 数据加载器
            return_predictions: 是否返回预测结果
        
        Returns:
            Dict: 评估结果
        """
        self.model.eval()
        self.metrics_calculator.reset()
        
        all_labels = []
        all_preds = []
        all_probs = []
        
        pbar = tqdm(data_loader, desc='评估中')
        
        for images, labels in pbar:
            images = images.to(self.device)
            labels = labels.to(self.device)
            
            # 前向传播
            outputs = self.model(images)
            probs = torch.softmax(outputs, dim=1)
            preds = outputs.argmax(dim=1)
            
            # 收集结果
            all_labels.append(labels.cpu().numpy())
            all_preds.append(preds.cpu().numpy())
            all_probs.append(probs.cpu().numpy())
        
        # 合并结果
        all_labels = np.concatenate(all_labels)
        all_preds = np.concatenate(all_preds)
        all_probs = np.concatenate(all_probs)
        
        # 更新指标计算器
        self.metrics_calculator.update(all_labels, all_preds, all_probs)
        
        # 计算指标
        metrics = self.metrics_calculator.compute()
        
        # 获取混淆矩阵
        conf_matrix = self.metrics_calculator.get_confusion_matrix()
        
        # 获取分类报告
        report = self.metrics_calculator.get_classification_report()
        
        # 获取每类指标
        per_class = self.metrics_calculator.get_per_class_metrics()
        
        results = {
            'metrics': metrics,
            'confusion_matrix': conf_matrix,
            'classification_report': report,
            'per_class_metrics': per_class,
            'class_names': self.class_names
        }
        
        if return_predictions:
            results['labels'] = all_labels
            results['predictions'] = all_preds
            results['probabilities'] = all_probs
        
        return results
    
    def print_results(self, results: Dict):
        """
        打印评估结果
        
        Args:
            results: 评估结果字典
        """
        print("\n" + "="*60)
        print("模型评估结果")
        print("="*60)
        
        # 打印主要指标
        metrics = results['metrics']
        print(f"\n主要指标:")
        print(f"  准确率 (Accuracy): {metrics['accuracy']*100:.2f}%")
        print(f"  精确率 (Precision): {metrics['precision']*100:.2f}%")
        print(f"  召回率 (Recall): {metrics['recall']*100:.2f}%")
        print(f"  F1分数 (F1-Score): {metrics['f1']*100:.2f}%")
        if 'auc' in metrics:
            print(f"  AUC: {metrics['auc']:.4f}")
        
        # 打印每类指标
        print(f"\n各类别指标:")
        per_class = results['per_class_metrics']
        for class_name, class_metrics in per_class.items():
            print(f"  {class_name}:")
            print(f"    精确率: {class_metrics['precision']*100:.2f}%")
            print(f"    召回率: {class_metrics['recall']*100:.2f}%")
            print(f"    F1分数: {class_metrics['f1']*100:.2f}%")
        
        # 打印混淆矩阵
        print(f"\n混淆矩阵:")
        conf_matrix = results['confusion_matrix']
        class_names = results['class_names']
        
        # 表头
        header = "真实\\预测".ljust(12) + "".join([name.ljust(12) for name in class_names])
        print(f"  {header}")
        
        # 每行
        for i, row in enumerate(conf_matrix):
            row_str = class_names[i].ljust(12) + "".join([str(val).ljust(12) for val in row])
            print(f"  {row_str}")
        
        print("\n" + "="*60)
    
    @torch.no_grad()
    def predict_single(
        self,
        image: torch.Tensor
    ) -> Tuple[int, np.ndarray]:
        """
        预测单张图像
        
        Args:
            image: 输入图像张量 [1, 3, H, W]
        
        Returns:
            Tuple[int, np.ndarray]: (预测类别, 各类别概率)
        """
        self.model.eval()
        
        if image.dim() == 3:
            image = image.unsqueeze(0)
        
        image = image.to(self.device)
        outputs = self.model(image)
        probs = torch.softmax(outputs, dim=1)
        pred = outputs.argmax(dim=1)
        
        return pred.item(), probs.cpu().numpy()[0]
    
    def compare_models(
        self,
        models: Dict[str, nn.Module],
        data_loader: DataLoader
    ) -> Dict[str, Dict]:
        """
        比较多个模型的性能
        
        Args:
            models: 模型字典 {名称: 模型}
            data_loader: 数据加载器
        
        Returns:
            Dict[str, Dict]: 每个模型的评估结果
        """
        results = {}
        
        for name, model in models.items():
            print(f"\n评估模型: {name}")
            self.model = model.to(self.device)
            model_results = self.evaluate(data_loader)
            results[name] = model_results['metrics']
        
        # 打印比较表格
        print("\n" + "="*80)
        print("模型性能比较")
        print("="*80)
        
        # 表头
        header = "模型".ljust(20) + "Accuracy".ljust(12) + "Precision".ljust(12) + \
                 "Recall".ljust(12) + "F1".ljust(12) + "AUC".ljust(12)
        print(header)
        print("-"*80)
        
        # 每个模型
        for name, metrics in results.items():
            row = name.ljust(20)
            row += f"{metrics['accuracy']*100:.2f}%".ljust(12)
            row += f"{metrics['precision']*100:.2f}%".ljust(12)
            row += f"{metrics['recall']*100:.2f}%".ljust(12)
            row += f"{metrics['f1']*100:.2f}%".ljust(12)
            row += f"{metrics.get('auc', 0):.4f}".ljust(12)
            print(row)
        
        print("="*80)
        
        return results


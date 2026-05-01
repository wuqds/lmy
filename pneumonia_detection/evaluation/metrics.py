"""评估指标模块"""
from typing import Dict, List, Tuple, Optional
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix
)


class MetricsCalculator:
    """
    评估指标计算器
    
    支持多种分类评估指标的计算
    """
    
    def __init__(
        self,
        num_classes: int = 2,
        class_names: Optional[List[str]] = None,
        average: str = 'macro'
    ):
        """
        初始化
        
        Args:
            num_classes: 类别数
            class_names: 类别名称列表
            average: 多分类的平均方式 ('macro', 'micro', 'weighted')
        """
        self.num_classes = num_classes
        self.class_names = class_names or [f'Class_{i}' for i in range(num_classes)]
        self.average = average
        
        # 存储预测结果
        self.all_labels = []
        self.all_preds = []
        self.all_probs = []
    
    def reset(self):
        """重置存储"""
        self.all_labels = []
        self.all_preds = []
        self.all_probs = []
    
    def update(
        self,
        labels: np.ndarray,
        preds: np.ndarray,
        probs: Optional[np.ndarray] = None
    ):
        """
        更新预测结果
        
        Args:
            labels: 真实标签
            preds: 预测标签
            probs: 预测概率
        """
        self.all_labels.extend(labels.tolist())
        self.all_preds.extend(preds.tolist())
        if probs is not None:
            self.all_probs.extend(probs.tolist())
    
    def compute(self) -> Dict[str, float]:
        """
        计算所有指标
        
        Returns:
            Dict[str, float]: 指标字典
        """
        labels = np.array(self.all_labels)
        preds = np.array(self.all_preds)
        
        metrics = {
            'accuracy': accuracy_score(labels, preds),
            'precision': precision_score(
                labels, preds, average=self.average, zero_division=0
            ),
            'recall': recall_score(
                labels, preds, average=self.average, zero_division=0
            ),
            'f1': f1_score(
                labels, preds, average=self.average, zero_division=0
            ),
        }
        
        # 计算AUC（需要概率）
        if len(self.all_probs) > 0:
            probs = np.array(self.all_probs)
            try:
                if self.num_classes == 2:
                    # 二分类AUC
                    metrics['auc'] = roc_auc_score(labels, probs[:, 1])
                else:
                    # 多分类AUC (one-vs-rest)
                    metrics['auc'] = roc_auc_score(
                        labels, probs, multi_class='ovr', average=self.average
                    )
            except ValueError:
                metrics['auc'] = 0.0
        
        return metrics
    
    def get_confusion_matrix(self) -> np.ndarray:
        """
        获取混淆矩阵
        
        Returns:
            np.ndarray: 混淆矩阵
        """
        return confusion_matrix(self.all_labels, self.all_preds)
    
    def get_classification_report(self) -> str:
        """
        获取分类报告
        
        Returns:
            str: 分类报告文本
        """
        return classification_report(
            self.all_labels,
            self.all_preds,
            target_names=self.class_names,
            zero_division=0
        )
    
    def get_per_class_metrics(self) -> Dict[str, Dict[str, float]]:
        """
        获取每个类别的指标
        
        Returns:
            Dict[str, Dict[str, float]]: 每个类别的指标
        """
        labels = np.array(self.all_labels)
        preds = np.array(self.all_preds)
        
        precision = precision_score(labels, preds, average=None, zero_division=0)
        recall = recall_score(labels, preds, average=None, zero_division=0)
        f1 = f1_score(labels, preds, average=None, zero_division=0)
        
        per_class = {}
        for i, name in enumerate(self.class_names):
            per_class[name] = {
                'precision': precision[i],
                'recall': recall[i],
                'f1': f1[i]
            }
        
        return per_class


def calculate_metrics(
    labels: np.ndarray,
    preds: np.ndarray,
    probs: Optional[np.ndarray] = None,
    num_classes: int = 2,
    average: str = 'macro'
) -> Dict[str, float]:
    """
    快速计算评估指标
    
    Args:
        labels: 真实标签
        preds: 预测标签
        probs: 预测概率
        num_classes: 类别数
        average: 平均方式
    
    Returns:
        Dict[str, float]: 指标字典
    """
    calculator = MetricsCalculator(num_classes=num_classes, average=average)
    calculator.update(labels, preds, probs)
    return calculator.compute()


def get_optimal_threshold(
    labels: np.ndarray,
    probs: np.ndarray,
    metric: str = 'f1'
) -> Tuple[float, float]:
    """
    寻找最优分类阈值（仅用于二分类）
    
    Args:
        labels: 真实标签
        probs: 正类概率
        metric: 优化的指标 ('f1', 'accuracy', 'balanced')
    
    Returns:
        Tuple[float, float]: (最优阈值, 最优分数)
    """
    best_threshold = 0.5
    best_score = 0.0
    
    for threshold in np.arange(0.1, 0.9, 0.01):
        preds = (probs >= threshold).astype(int)
        
        if metric == 'f1':
            score = f1_score(labels, preds, zero_division=0)
        elif metric == 'accuracy':
            score = accuracy_score(labels, preds)
        elif metric == 'balanced':
            # 平衡准确率
            score = (recall_score(labels, preds, pos_label=0, zero_division=0) +
                    recall_score(labels, preds, pos_label=1, zero_division=0)) / 2
        else:
            score = f1_score(labels, preds, zero_division=0)
        
        if score > best_score:
            best_score = score
            best_threshold = threshold
    
    return best_threshold, best_score


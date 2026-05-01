"""数据集模块"""
import os
import random
from typing import Tuple, List, Dict, Optional, Callable
from collections import Counter

import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from PIL import Image
import numpy as np

from .transforms import get_train_transforms, get_test_transforms


class PneumoniaDataset(Dataset):
    """
    胸部X光肺炎分类数据集
    
    支持二分类（正常/肺炎）和三分类（正常/细菌/病毒）模式
    """
    
    # 类别映射
    BINARY_CLASSES = {
        'NORMAL': 0,
        'PNEUMONIA': 1
    }
    
    TERNARY_CLASSES = {
        'NORMAL': 0,
        'BACTERIA': 1,
        'VIRUS': 2
    }
    
    def __init__(
        self,
        root_dir: str,
        mode: str = 'binary',
        transform: Optional[Callable] = None,
        subset: Optional[List[int]] = None
    ):
        """
        初始化数据集
        
        Args:
            root_dir: 数据集根目录
            mode: 分类模式 ('binary' 或 'ternary')
            transform: 数据变换
            subset: 子集索引（用于划分训练/验证集）
        """
        self.root_dir = root_dir
        self.mode = mode
        self.transform = transform
        
        # 设置类别映射
        if mode == 'binary':
            self.classes = self.BINARY_CLASSES
            self.num_classes = 2
            self.class_names = ['正常', '肺炎']
        else:
            self.classes = self.TERNARY_CLASSES
            self.num_classes = 3
            self.class_names = ['正常', '细菌性肺炎', '病毒性肺炎']
        
        # 加载所有图像路径和标签
        self.samples = self._load_samples()
        
        # 如果指定了子集，则只使用子集
        if subset is not None:
            self.samples = [self.samples[i] for i in subset]
        
        # 计算类别权重（用于处理类别不平衡）
        self._compute_class_weights()
    
    def _load_samples(self) -> List[Tuple[str, int]]:
        """
        加载所有样本
        
        Returns:
            List[Tuple[str, int]]: (图像路径, 标签) 列表
        """
        samples = []
        
        # 遍历目录获取所有图像
        for root, _, files in os.walk(self.root_dir):
            for filename in files:
                if filename.lower().endswith(('.jpg', '.jpeg', '.png')):
                    img_path = os.path.join(root, filename)
                    label = self._get_label_from_filename(filename)
                    if label is not None:
                        samples.append((img_path, label))
        
        # 随机打乱
        random.shuffle(samples)
        
        return samples
    
    def _get_label_from_filename(self, filename: str) -> Optional[int]:
        """
        从文件名中提取标签
        
        Args:
            filename: 文件名
        
        Returns:
            int: 标签值，如果无法识别则返回None
        """
        filename_upper = filename.upper()
        
        if self.mode == 'binary':
            # 二分类：正常 vs 肺炎（细菌+病毒）
            if 'NORMAL' in filename_upper:
                return 0
            elif 'BACTERIA' in filename_upper or 'VIRUS' in filename_upper:
                return 1
        else:
            # 三分类
            if 'NORMAL' in filename_upper:
                return 0
            elif 'BACTERIA' in filename_upper:
                return 1
            elif 'VIRUS' in filename_upper:
                return 2
        
        return None
    
    def _compute_class_weights(self):
        """计算类别权重"""
        labels = [label for _, label in self.samples]
        class_counts = Counter(labels)
        
        total = len(labels)
        self.class_weights = torch.tensor([
            total / (self.num_classes * class_counts.get(i, 1))
            for i in range(self.num_classes)
        ], dtype=torch.float32)
        
        # 计算每个样本的权重（用于WeightedRandomSampler）
        self.sample_weights = [
            self.class_weights[label].item() for label in labels
        ]
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        """
        获取单个样本
        
        Args:
            idx: 索引
        
        Returns:
            Tuple[torch.Tensor, int]: (图像张量, 标签)
        """
        img_path, label = self.samples[idx]
        
        # 加载图像
        image = Image.open(img_path).convert('RGB')
        
        # 应用变换
        if self.transform:
            image = self.transform(image)
        
        return image, label
    
    def get_class_distribution(self) -> Dict[str, int]:
        """
        获取类别分布
        
        Returns:
            Dict[str, int]: 类别名称到样本数量的映射
        """
        labels = [label for _, label in self.samples]
        counts = Counter(labels)
        
        return {
            self.class_names[i]: counts.get(i, 0)
            for i in range(self.num_classes)
        }


def get_dataloaders(
    train_dir: str,
    test_dir: str = None,
    mode: str = 'binary',
    batch_size: int = 32,
    val_split: float = 0.2,
    num_workers: int = 4,
    pin_memory: bool = True,
    weighted_sampler: bool = True,
    image_size: int = 224
) -> Tuple[DataLoader, DataLoader, Optional[DataLoader]]:
    """
    创建数据加载器
    
    Args:
        train_dir: 训练数据目录
        test_dir: 测试数据目录
        mode: 分类模式
        batch_size: 批次大小
        val_split: 验证集划分比例
        num_workers: 数据加载线程数
        pin_memory: 是否固定内存
        weighted_sampler: 是否使用加权采样器
        image_size: 图像尺寸
    
    Returns:
        Tuple[DataLoader, DataLoader, Optional[DataLoader]]: 
            训练、验证、测试数据加载器
    """
    # 创建变换
    train_transform = get_train_transforms(image_size=image_size)
    test_transform = get_test_transforms(image_size=image_size)
    
    # 加载完整训练集
    full_dataset = PneumoniaDataset(
        root_dir=train_dir,
        mode=mode,
        transform=None  # 先不应用变换
    )
    
    # 划分训练集和验证集
    n_samples = len(full_dataset)
    indices = list(range(n_samples))
    random.shuffle(indices)
    
    split = int(n_samples * (1 - val_split))
    train_indices = indices[:split]
    val_indices = indices[split:]
    
    # 创建训练集
    train_dataset = PneumoniaDataset(
        root_dir=train_dir,
        mode=mode,
        transform=train_transform,
        subset=train_indices
    )
    
    # 创建验证集
    val_dataset = PneumoniaDataset(
        root_dir=train_dir,
        mode=mode,
        transform=test_transform,
        subset=val_indices
    )
    
    # 打印数据集信息
    print(f"\n{'='*50}")
    print(f"数据集信息 (模式: {mode})")
    print(f"{'='*50}")
    print(f"训练集样本数: {len(train_dataset)}")
    print(f"验证集样本数: {len(val_dataset)}")
    print(f"训练集类别分布: {train_dataset.get_class_distribution()}")
    print(f"验证集类别分布: {val_dataset.get_class_distribution()}")
    
    # 创建采样器
    if weighted_sampler:
        sampler = WeightedRandomSampler(
            weights=train_dataset.sample_weights,
            num_samples=len(train_dataset),
            replacement=True
        )
        shuffle = False
    else:
        sampler = None
        shuffle = True
    
    # 创建训练数据加载器
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=True
    )
    
    # 创建验证数据加载器
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory
    )
    
    # 创建测试数据加载器（如果提供了测试目录）
    test_loader = None
    if test_dir and os.path.exists(test_dir):
        test_dataset = PneumoniaDataset(
            root_dir=test_dir,
            mode=mode,
            transform=test_transform
        )
        print(f"测试集样本数: {len(test_dataset)}")
        print(f"测试集类别分布: {test_dataset.get_class_distribution()}")
        
        test_loader = DataLoader(
            test_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory
        )
    
    print(f"{'='*50}\n")
    
    return train_loader, val_loader, test_loader


def get_class_names(mode: str = 'binary') -> List[str]:
    """
    获取类别名称列表
    
    Args:
        mode: 分类模式
    
    Returns:
        List[str]: 类别名称列表
    """
    if mode == 'binary':
        return ['正常', '肺炎']
    else:
        return ['正常', '细菌性肺炎', '病毒性肺炎']


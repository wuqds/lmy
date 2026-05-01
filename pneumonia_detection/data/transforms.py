"""数据增强模块"""
from typing import Tuple
from torchvision import transforms


def get_train_transforms(
    image_size: int = 224,
    scale: Tuple[float, float] = (0.8, 1.0),
    horizontal_flip: float = 0.5,
    rotation: int = 15,
    color_jitter: dict = None,
    random_erasing: float = 0.1
) -> transforms.Compose:
    """
    获取训练数据增强变换
    
    Args:
        image_size: 目标图像尺寸
        scale: RandomResizedCrop的缩放范围
        horizontal_flip: 水平翻转概率
        rotation: 随机旋转角度
        color_jitter: 颜色抖动参数
        random_erasing: 随机擦除概率
    
    Returns:
        transforms.Compose: 数据增强组合
    """
    if color_jitter is None:
        color_jitter = {
            'brightness': 0.2,
            'contrast': 0.2,
            'saturation': 0.1,
            'hue': 0.1
        }
    
    transform_list = [
        # 随机裁剪并缩放
        transforms.RandomResizedCrop(
            size=image_size,
            scale=scale,
            ratio=(0.9, 1.1)
        ),
        # 随机水平翻转
        transforms.RandomHorizontalFlip(p=horizontal_flip),
        # 随机旋转
        transforms.RandomRotation(degrees=rotation),
        # 颜色抖动
        transforms.ColorJitter(
            brightness=color_jitter['brightness'],
            contrast=color_jitter['contrast'],
            saturation=color_jitter['saturation'],
            hue=color_jitter['hue']
        ),
        # 转换为张量
        transforms.ToTensor(),
        # 标准化 (ImageNet预训练模型的均值和标准差)
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
    ]
    
    # 添加随机擦除
    if random_erasing > 0:
        transform_list.append(
            transforms.RandomErasing(
                p=random_erasing,
                scale=(0.02, 0.2),
                ratio=(0.3, 3.3)
            )
        )
    
    return transforms.Compose(transform_list)


def get_test_transforms(
    image_size: int = 224,
    resize: int = 256
) -> transforms.Compose:
    """
    获取测试/验证数据变换
    
    Args:
        image_size: 中心裁剪尺寸
        resize: 缩放尺寸
    
    Returns:
        transforms.Compose: 数据变换组合
    """
    return transforms.Compose([
        transforms.Resize(resize),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
    ])


def get_inference_transforms(image_size: int = 224) -> transforms.Compose:
    """
    获取推理时的数据变换
    
    Args:
        image_size: 目标图像尺寸
    
    Returns:
        transforms.Compose: 数据变换组合
    """
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
    ])


def denormalize(tensor, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]):
    """
    反标准化图像张量，用于可视化
    
    Args:
        tensor: 标准化后的图像张量
        mean: 均值
        std: 标准差
    
    Returns:
        反标准化后的张量
    """
    import torch
    mean = torch.tensor(mean).view(3, 1, 1)
    std = torch.tensor(std).view(3, 1, 1)
    
    if tensor.device.type == 'cuda':
        mean = mean.cuda()
        std = std.cuda()
    
    return tensor * std + mean


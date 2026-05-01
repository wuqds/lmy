"""设备管理模块"""
import torch


def get_device() -> torch.device:
    """
    获取可用的计算设备
    
    Returns:
        torch.device: CUDA设备（如果可用）否则CPU
    """
    if torch.cuda.is_available():
        device = torch.device('cuda')
        gpu_name = torch.cuda.get_device_name(0)
        gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"✓ 使用GPU: {gpu_name} ({gpu_memory:.1f} GB)")
    else:
        device = torch.device('cpu')
        print("✓ 使用CPU进行计算")
    
    return device


def get_device_info() -> dict:
    """
    获取设备详细信息
    
    Returns:
        dict: 设备信息字典
    """
    info = {
        'cuda_available': torch.cuda.is_available(),
        'device_count': torch.cuda.device_count() if torch.cuda.is_available() else 0,
        'current_device': None,
        'device_name': None,
        'total_memory': None,
    }
    
    if torch.cuda.is_available():
        info['current_device'] = torch.cuda.current_device()
        info['device_name'] = torch.cuda.get_device_name(0)
        info['total_memory'] = torch.cuda.get_device_properties(0).total_memory / 1024**3
    
    return info


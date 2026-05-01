"""工具模块"""
from .seed import set_seed
from .device import get_device
from .logger import setup_logger, get_logger

__all__ = ['set_seed', 'get_device', 'setup_logger', 'get_logger']


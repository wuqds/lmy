# -*- coding: utf-8 -*-
"""
基于深度学习的X光片肺炎检测系统 - 完整版Web应用

功能：
1. 数据集管理与可视化
2. 模型训练与监控
3. 模型评估与对比
4. 单图/批量预测
5. Grad-CAM可解释性分析
"""
import os
import sys
from pathlib import Path

# 添加项目根目录
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))
os.chdir(project_root)

import streamlit as st
import torch
import torch.nn.functional as F
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False
import cv2
import time
import json
from collections import Counter
from datetime import datetime
import subprocess

# 页面配置
st.set_page_config(
    page_title="X光肺炎检测系统",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 自定义CSS
st.markdown("""
<style>
    .main-title {
        font-size: 2.5rem;
        font-weight: bold;
        text-align: center;
        background: linear-gradient(90deg, #1E88E5, #43A047);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
    }
    .sub-title {
        text-align: center;
        color: #666;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1rem;
        border-radius: 10px;
        color: white;
        text-align: center;
    }
    .success-box {
        background-color: #d4edda;
        border: 1px solid #c3e6cb;
        border-radius: 5px;
        padding: 1rem;
        margin: 1rem 0;
    }
    .warning-box {
        background-color: #fff3cd;
        border: 1px solid #ffeeba;
        border-radius: 5px;
        padding: 1rem;
        margin: 1rem 0;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        background-color: #f0f2f6;
        border-radius: 5px;
        padding: 10px 20px;
    }
    .stTabs [aria-selected="true"] {
        background-color: #1E88E5;
        color: white;
    }
</style>
""", unsafe_allow_html=True)

# ============================================
# 全局配置
# ============================================
DATA_DIR = "../zhanglabdata-chest-xray-DatasetNinja"
TRAIN_DIR = f"{DATA_DIR}/train/img"
TEST_DIR = f"{DATA_DIR}/test/img"
CHECKPOINT_DIR = "./outputs/checkpoints"
FIGURE_DIR = "./outputs/figures"

# 确保输出目录存在
os.makedirs(CHECKPOINT_DIR, exist_ok=True)
os.makedirs(FIGURE_DIR, exist_ok=True)

# ============================================
# 工具函数
# ============================================
@st.cache_data
def count_dataset(path):
    """统计数据集"""
    if not os.path.exists(path):
        return {'BACTERIA': 0, 'VIRUS': 0, 'NORMAL': 0}
    files = os.listdir(path)
    counts = {'BACTERIA': 0, 'VIRUS': 0, 'NORMAL': 0}
    for f in files:
        f_upper = f.upper()
        if 'BACTERIA' in f_upper:
            counts['BACTERIA'] += 1
        elif 'VIRUS' in f_upper:
            counts['VIRUS'] += 1
        elif 'NORMAL' in f_upper:
            counts['NORMAL'] += 1
    return counts

@st.cache_data
def get_gpu_status():
    torch_cuda_available = False
    torch_device_name = None
    torch_cuda_version = None
    nvidia_smi_available = False
    nvidia_gpu_name = None

    try:
        torch_cuda_available = torch.cuda.is_available()
        torch_cuda_version = torch.version.cuda
        if torch_cuda_available:
            torch_device_name = torch.cuda.get_device_name(0)
    except Exception:
        torch_cuda_available = False

    try:
        result = subprocess.run(
            ["nvidia-smi", "-L"],
            capture_output=True,
            text=True,
            check=False
        )
        if result.returncode == 0 and result.stdout:
            nvidia_smi_available = True
            first_line = result.stdout.strip().splitlines()[0].strip()
            nvidia_gpu_name = first_line
    except Exception:
        nvidia_smi_available = False

    return {
        "torch_cuda_available": torch_cuda_available,
        "torch_device_name": torch_device_name,
        "torch_cuda_version": torch_cuda_version,
        "nvidia_smi_available": nvidia_smi_available,
        "nvidia_gpu_name": nvidia_gpu_name,
    }

@st.cache_resource
def load_model(model_name, num_classes, checkpoint_path=None):
    """加载模型，自动检测checkpoint中的分类数"""
    from models import create_model
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 如果有checkpoint，先检测其中的分类数
    actual_num_classes = num_classes
    if checkpoint_path and os.path.exists(checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location=device)
        # 从checkpoint中检测分类数
        state_dict = checkpoint.get('model_state_dict', checkpoint)
        for key, value in state_dict.items():
            if 'fc' in key and 'weight' in key and value.dim() == 2:
                # 找到最后一层全连接层的输出维度
                if value.shape[0] in [2, 3]:  # 2分类或3分类
                    actual_num_classes = value.shape[0]
                    break
            elif 'classifier' in key and 'weight' in key and value.dim() == 2:
                if value.shape[0] in [2, 3]:
                    actual_num_classes = value.shape[0]
                    break
            elif 'head' in key and 'weight' in key and value.dim() == 2:
                if value.shape[0] in [2, 3]:
                    actual_num_classes = value.shape[0]
                    break
    
    # 显示加载状态
    with st.spinner(f"正在加载 {model_name} 模型 ({actual_num_classes}分类)..."):
        model = create_model(
            model_name=model_name,
            num_classes=actual_num_classes,
            pretrained=True if not checkpoint_path else False
        )
        
        if checkpoint_path and os.path.exists(checkpoint_path):
            model.load_state_dict(checkpoint['model_state_dict'])
        
        model = model.to(device)
        model.eval()
    
    return model, device, actual_num_classes

def get_available_checkpoints():
    """获取可用的模型检查点"""
    checkpoints = []
    if os.path.exists(CHECKPOINT_DIR):
        pths = [f for f in os.listdir(CHECKPOINT_DIR) if f.endswith('.pth')]
        pths.sort(key=lambda f: os.path.getmtime(os.path.join(CHECKPOINT_DIR, f)), reverse=True)
        checkpoints.extend(pths)
    return checkpoints

def get_available_training_runs():
    runs = []
    if os.path.exists(CHECKPOINT_DIR):
        for f in os.listdir(CHECKPOINT_DIR):
            if f.startswith('training_run_') and f.endswith('.json'):
                path = os.path.join(CHECKPOINT_DIR, f)
                try:
                    with open(path, 'r', encoding='utf-8') as fp:
                        payload = json.load(fp)
                    run_id = payload.get('run_id') or f[len('training_run_'):-len('.json')]
                    runs.append({'run_id': run_id, 'path': path, 'mtime': os.path.getmtime(path), 'payload': payload})
                except Exception:
                    continue
        legacy_path = os.path.join(CHECKPOINT_DIR, 'training_history.json')
        if os.path.exists(legacy_path):
            try:
                with open(legacy_path, 'r', encoding='utf-8') as fp:
                    history = json.load(fp)
                runs.append({'run_id': 'legacy_training_history', 'path': legacy_path, 'mtime': os.path.getmtime(legacy_path), 'payload': {'run_id': 'legacy_training_history', 'history': history}})
            except Exception:
                pass
        
        by_id = {r.get('run_id'): r for r in runs if r.get('run_id')}
        for f in os.listdir(CHECKPOINT_DIR):
            if not (f.endswith('_latest.pth') or f.endswith('_best.pth')):
                continue
            path = os.path.join(CHECKPOINT_DIR, f)
            try:
                ckpt = torch.load(path, map_location='cpu', weights_only=False)
                history = ckpt.get('history')
                if not isinstance(history, dict):
                    continue
                
                stem = f[:-len('.pth')]
                run_id = ckpt.get('run_id') or f'ckpt_{stem}'
                
                mtime = os.path.getmtime(path)
                created_at = datetime.fromtimestamp(mtime).isoformat(timespec='seconds')
                cfg = ckpt.get('config') or {}
                model = (cfg.get('model') or {}).get('name')
                payload = {
                    'run_id': run_id,
                    'created_at': created_at,
                    'model': model,
                    'best_val_loss': ckpt.get('best_val_loss'),
                    'best_val_acc': ckpt.get('best_val_acc'),
                    'best_epoch': ckpt.get('epoch'),
                    'history': history,
                    'train_config': cfg
                }
                
                existing = by_id.get(run_id)
                if existing is None:
                    by_id[run_id] = {'run_id': run_id, 'path': path, 'mtime': mtime, 'payload': payload}
                else:
                    existing_is_latest = str(existing.get('path', '')).endswith('_latest.pth')
                    current_is_latest = f.endswith('_latest.pth')
                    if (current_is_latest and not existing_is_latest) or (mtime > (existing.get('mtime') or 0)):
                        by_id[run_id] = {'run_id': run_id, 'path': path, 'mtime': mtime, 'payload': payload}
            except Exception:
                continue
        
        runs = [r for r in by_id.values() if r.get('run_id')]
    runs.sort(key=lambda r: r['mtime'], reverse=True)
    return runs

# ============================================
# 页面：首页
# ============================================
def page_home():
    st.markdown('<h1 class="main-title">🏥 X光肺炎检测系统</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-title">基于深度学习的胸部X光片肺炎智能诊断系统 | 毕业设计项目</p>', unsafe_allow_html=True)
    
    # 系统信息
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("🖼️ 训练集", f"{sum(count_dataset(TRAIN_DIR).values())} 张")
    with col2:
        st.metric("🧪 测试集", f"{sum(count_dataset(TEST_DIR).values())} 张")
    with col3:
        gpu_info = get_gpu_status()
        if gpu_info["torch_cuda_available"]:
            gpu_status = "✅ GPU可用"
        elif gpu_info["nvidia_smi_available"]:
            gpu_status = "⚠️ 检测到NVIDIA显卡，但PyTorch未启用CUDA"
        else:
            gpu_status = "⚠️ 仅CPU"
        st.metric("💻 计算设备", gpu_status)
    with col4:
        checkpoints = get_available_checkpoints()
        st.metric("📦 已训练模型", f"{len(checkpoints)} 个")
    
    st.markdown("---")
    
    # 功能介绍
    st.subheader("🚀 系统功能")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        #### 📊 数据管理
        - 数据集统计与可视化
        - 样本图像浏览
        - 类别分布分析
        
        #### 🎯 模型训练
        - 支持6种深度学习模型
        - 实时训练监控
        - 自动保存最佳模型
        """)
    
    with col2:
        st.markdown("""
        #### 🔍 智能诊断
        - 单图/批量预测
        - 实时置信度显示
        - 历史记录查询
        
        #### 🔬 可解释性
        - Grad-CAM热力图
        - 模型关注区域可视化
        - 诊断依据展示
        """)
    
    st.markdown("---")
    
    # 快速开始
    st.subheader("⚡ 快速开始")
    st.info("""
    1. **数据集**: 在左侧菜单选择"📊 数据集"查看数据
    2. **训练**: 选择"🎯 模型训练"开始训练模型
    3. **诊断**: 选择"🔍 智能诊断"上传X光片进行分析
    4. **分析**: 选择"📈 结果分析"查看模型性能
    """)

# ============================================
# 页面：数据集
# ============================================
def page_dataset():
    st.header("📊 数据集管理")
    
    # 数据集路径配置
    with st.expander("⚙️ 数据集配置", expanded=False):
        st.text_input("训练集路径", value=TRAIN_DIR, disabled=True)
        st.text_input("测试集路径", value=TEST_DIR, disabled=True)
    
    # 统计信息
    train_counts = count_dataset(TRAIN_DIR)
    test_counts = count_dataset(TEST_DIR)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("训练集统计")
        train_total = sum(train_counts.values())
        
        if train_total > 0:
            st.metric("总样本数", f"{train_total} 张")
            
            # 柱状图
            fig, ax = plt.subplots(figsize=(8, 5))
            colors = ['#e74c3c', '#3498db', '#2ecc71']
            bars = ax.bar(train_counts.keys(), train_counts.values(), color=colors)
            ax.set_ylabel('数量')
            ax.set_title('训练集类别分布')
            for bar, count in zip(bars, train_counts.values()):
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 20, 
                       str(count), ha='center', fontsize=12)
            st.pyplot(fig)
            plt.close()
        else:
            st.warning("未找到训练数据")
    
    with col2:
        st.subheader("测试集统计")
        test_total = sum(test_counts.values())
        
        if test_total > 0:
            st.metric("总样本数", f"{test_total} 张")
            
            # 饼图
            fig, ax = plt.subplots(figsize=(8, 5))
            colors = ['#e74c3c', '#3498db', '#2ecc71']
            ax.pie(test_counts.values(), labels=test_counts.keys(), 
                  autopct='%1.1f%%', colors=colors, startangle=90)
            ax.set_title('测试集类别分布')
            st.pyplot(fig)
            plt.close()
        else:
            st.warning("未找到测试数据")
    
    st.markdown("---")
    
    # 样本浏览
    st.subheader("🖼️ 样本浏览")
    
    category = st.selectbox("选择类别", ["NORMAL", "BACTERIA", "VIRUS"])
    
    if os.path.exists(TRAIN_DIR):
        files = [f for f in os.listdir(TRAIN_DIR) if category in f.upper()][:12]
        
        if files:
            cols = st.columns(4)
            for i, f in enumerate(files):
                with cols[i % 4]:
                    img = Image.open(os.path.join(TRAIN_DIR, f))
                    st.image(img, caption=f[:20]+"...", width='stretch')
        else:
            st.info(f"没有找到 {category} 类别的图像")

# ============================================
# 页面：模型训练
# ============================================
def page_training():
    st.header("🎯 模型训练")
    
    col1, col2 = st.columns([1, 2])
    
    with col1:
        st.subheader("训练配置")
        
        # 模型选择
        model_options = {
            'ResNet-50': 'resnet50',
            'VGG-16': 'vgg16',
            'DenseNet-121': 'densenet121',
            'EfficientNet-B0': 'efficientnet_b0',
            'ViT-Base': 'vit_base',
            'Swin-Tiny': 'swin_tiny'
        }
        selected_model = st.selectbox("选择模型", list(model_options.keys()))
        model_name = model_options[selected_model]
        
        # 分类模式
        mode = st.radio("分类模式", ["binary", "ternary"], 
                       format_func=lambda x: "二分类 (正常/肺炎)" if x == "binary" else "三分类 (正常/细菌/病毒)")
        
        # 训练参数
        epochs = st.slider("训练轮数", 5, 100, 30)
        batch_size = st.selectbox("批次大小", [8, 16, 32, 64], index=2)
        learning_rate = st.select_slider("学习率", 
                                         options=[1e-5, 5e-5, 1e-4, 5e-4, 1e-3],
                                         value=1e-4,
                                         format_func=lambda x: f"{x:.0e}")
        
        st.markdown("---")
        
        # 开始训练按钮
        if st.button("🚀 开始训练", type="primary", width='stretch'):
            st.session_state['training'] = True
            st.session_state['train_config'] = {
                'model': model_name,
                'mode': mode,
                'epochs': epochs,
                'batch_size': batch_size,
                'lr': learning_rate
            }
    
    with col2:
        st.subheader("训练状态")
        
        if st.session_state.get('training', False):
            config = st.session_state['train_config']
            
            st.info(f"""
            **模型**: {config['model']}  
            **模式**: {config['mode']}  
            **轮数**: {config['epochs']}  
            **批次**: {config['batch_size']}  
            **学习率**: {config['lr']}
            """)
            
            # 模拟训练进度
            progress_bar = st.progress(0)
            status_text = st.empty()
            metrics_placeholder = st.empty()
            
            # 实际训练代码
            try:
                from utils import set_seed
                from data import get_dataloaders
                from models import create_model
                from training import Trainer
                
                set_seed(42)
                device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
                num_classes = 2 if config['mode'] == 'binary' else 3
                
                status_text.text("正在加载数据集...")
                train_loader, val_loader, _ = get_dataloaders(
                    train_dir=TRAIN_DIR,
                    test_dir=TEST_DIR,
                    mode=config['mode'],
                    batch_size=config['batch_size'],
                    val_split=0.2,
                    num_workers=0
                )
                
                status_text.text("正在创建模型...")
                model = create_model(
                    model_name=config['model'],
                    num_classes=num_classes,
                    pretrained=True
                )
                
                # 训练配置
                train_config = {
                    'model': {'name': config['model'], 'num_classes': num_classes},
                    'training': {
                        'epochs': config['epochs'],
                        'optimizer': {'name': 'adamw', 'lr': config['lr'], 'weight_decay': 0.01},
                        'scheduler': {'name': 'cosine', 'T_max': config['epochs']},
                        'loss': {'name': 'cross_entropy'},
                        'early_stopping': {'enabled': True, 'patience': 10}
                    }
                }
                
                trainer = Trainer(
                    model=model,
                    train_loader=train_loader,
                    val_loader=val_loader,
                    device=device,
                    config=train_config,
                    checkpoint_dir=CHECKPOINT_DIR,
                    log_dir='./outputs/logs'
                )
                
                # 开始训练
                status_text.text("正在训练...")
                history = None
                train_error = None
                try:
                    history = trainer.train(epochs=config['epochs'])
                except Exception as e:
                    train_error = str(e)
                    history = getattr(trainer, 'history', None)
                    raise
                
                progress_bar.progress(100)
                status_text.text("✅ 训练完成!")
                
                # 显示最终结果
                metrics_placeholder.success(f"""
                **训练完成!**
                - 最佳验证损失: {trainer.best_val_loss:.4f}
                - 最佳验证准确率: {trainer.best_val_acc*100:.2f}%
                - 模型已保存至: {CHECKPOINT_DIR}
                """)
                
                st.session_state['training'] = False
                st.session_state['last_history'] = history
                st.session_state['last_run_id'] = trainer.run_id
                
                # 保存训练历史到文件
                payload = {
                    'run_id': trainer.run_id,
                    'created_at': datetime.now().isoformat(timespec='seconds'),
                    'model': config['model'],
                    'mode': config['mode'],
                    'epochs': config['epochs'],
                    'batch_size': config['batch_size'],
                    'lr': config['lr'],
                    'best_val_loss': float(trainer.best_val_loss),
                    'best_val_acc': float(trainer.best_val_acc),
                    'best_epoch': int(trainer.best_epoch),
                    'history': history,
                    'train_config': train_config,
                    'error': train_error
                }
                history_file = os.path.join(CHECKPOINT_DIR, f"training_run_{trainer.run_id}.json")
                with open(history_file, 'w', encoding='utf-8') as f:
                    json.dump(payload, f, indent=2, ensure_ascii=False)
                
            except Exception as e:
                st.error(f"训练出错: {str(e)}")
                st.session_state['training'] = False
        
        else:
            st.info("👆 配置参数后点击「开始训练」按钮")
            
            # 显示已有模型
            checkpoints = get_available_checkpoints()
            if checkpoints:
                st.subheader("📦 已训练的模型")
                for ckpt in checkpoints:
                    st.text(f"• {ckpt}")

# ============================================
# 页面：智能诊断
# ============================================
def page_diagnosis():
    st.header("🔍 智能诊断")
    
    # 侧边配置
    with st.sidebar:
        st.subheader("诊断设置")
        
        # 分类模式
        mode = st.radio("分类模式", ["binary", "ternary"],
                       format_func=lambda x: "二分类" if x == "binary" else "三分类")
        num_classes = 2 if mode == 'binary' else 3
        class_names = ['正常', '肺炎'] if mode == 'binary' else ['正常', '细菌性肺炎', '病毒性肺炎']
        
        # 模型选择
        model_options = {
            'ResNet-50': 'resnet50',
            'VGG-16': 'vgg16', 
            'DenseNet-121': 'densenet121',
            'EfficientNet-B0': 'efficientnet_b0',
            'ViT-Base': 'vit_base',
            'Swin-Tiny': 'swin_tiny'
        }
        selected_model = st.selectbox("选择模型", list(model_options.keys()))
        model_name = model_options[selected_model]
        
        # 检查点选择
        checkpoints = get_available_checkpoints()
        checkpoint_path = None
        if checkpoints:
            selected_ckpt = st.selectbox("选择模型权重", ["使用预训练权重"] + checkpoints)
            if selected_ckpt != "使用预训练权重":
                checkpoint_path = os.path.join(CHECKPOINT_DIR, selected_ckpt)
        
        # Grad-CAM开关
        enable_gradcam = st.checkbox("启用 Grad-CAM", value=True)
    
    # 主区域
    uploaded_files = st.file_uploader(
        "上传X光图像（支持多张）",
        type=['jpg', 'jpeg', 'png'],
        accept_multiple_files=True
    )
    
    if uploaded_files:
        # 加载模型
        with st.spinner("正在加载模型..."):
            model, device, actual_num_classes = load_model(model_name, num_classes, checkpoint_path)
        
        # 使用模型实际的分类数
        if actual_num_classes != num_classes:
            st.info(f"ℹ️ 检测到模型为{actual_num_classes}分类，已自动调整")
            class_names = ['正常', '肺炎'] if actual_num_classes == 2 else ['正常', '细菌性肺炎', '病毒性肺炎']
        
        st.success(f"✅ 模型 {selected_model} 加载成功 ({actual_num_classes}分类)")
        
        # 处理每张图像
        for uploaded_file in uploaded_files:
            st.markdown("---")
            
            col1, col2 = st.columns([1, 1])
            
            with col1:
                # 显示原图
                image = Image.open(uploaded_file).convert('RGB')
                st.image(image, caption=f"📷 {uploaded_file.name}", width='stretch')
            
            with col2:
                # 预测
                from data.transforms import get_inference_transforms
                
                transform = get_inference_transforms()
                image_tensor = transform(image).unsqueeze(0).to(device)
                
                with torch.no_grad():
                    output = model(image_tensor)
                    probs = F.softmax(output, dim=1)[0]
                    pred_class = output.argmax(dim=1).item()
                
                pred_name = class_names[pred_class]
                confidence = probs[pred_class].item()
                
                # 显示结果
                is_normal = pred_name == '正常'
                
                if is_normal:
                    st.success(f"### ✅ 诊断结果: {pred_name}")
                else:
                    st.error(f"### ⚠️ 诊断结果: {pred_name}")
                
                st.metric("置信度", f"{confidence*100:.1f}%")
                
                # 概率分布
                st.subheader("各类别概率")
                for i, (name, prob) in enumerate(zip(class_names, probs.cpu().numpy())):
                    st.progress(float(prob), text=f"{name}: {prob*100:.1f}%")
            
            # Grad-CAM
            if enable_gradcam:
                st.subheader("🔬 Grad-CAM 可解释性分析")
                
                try:
                    from visualization.gradcam import GradCAM, get_target_layer
                    
                    target_layer = get_target_layer(model, model_name)
                    gradcam = GradCAM(model, target_layer)
                    cam = gradcam.generate(image_tensor)
                    
                    # 处理热力图
                    original = np.array(image)
                    h, w = original.shape[:2]
                    cam_resized = cv2.resize(cam, (w, h))
                    
                    heatmap = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
                    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
                    
                    overlay = np.float32(heatmap) / 255 * 0.5 + np.float32(original) / 255 * 0.5
                    overlay = np.uint8(255 * overlay)
                    
                    # 显示
                    cam_col1, cam_col2, cam_col3 = st.columns(3)
                    with cam_col1:
                        st.image(original, caption="原始图像", width='stretch')
                    with cam_col2:
                        st.image(heatmap, caption="Grad-CAM热力图", width='stretch')
                    with cam_col3:
                        st.image(overlay, caption="叠加结果", width='stretch')
                    
                    st.info("💡 红色区域表示模型重点关注的区域，是做出诊断的主要依据")
                    
                except Exception as e:
                    st.warning(f"Grad-CAM生成失败: {str(e)}")
    
    else:
        st.info("👆 请上传X光图像进行诊断")
        
        # 示例说明
        st.markdown("""
        ### 使用说明
        
        1. 在左侧选择分类模式和模型
        2. 上传一张或多张胸部X光图像
        3. 系统会自动进行分析并显示结果
        4. 启用Grad-CAM可查看模型关注区域
        
        ### ⚠️ 免责声明
        
        本系统仅供研究和学习使用，诊断结果仅供参考，不能替代专业医生的诊断。
        """)

# ============================================
# 页面：结果分析
# ============================================
def page_analysis():
    st.header("📈 结果分析")
    
    tab1, tab2, tab3 = st.tabs(["📊 模型对比", "📈 训练曲线", "🎯 混淆矩阵"])
    
    with tab1:
        st.subheader("模型性能对比")
        
        # 示例数据（实际使用时从训练结果加载）
        results = {
            'ResNet-50': {'Accuracy': 92.0, 'Precision': 91.0, 'Recall': 93.0, 'F1': 92.0, 'AUC': 96.0},
            'VGG-16': {'Accuracy': 89.0, 'Precision': 88.0, 'Recall': 90.0, 'F1': 89.0, 'AUC': 93.0},
            'DenseNet-121': {'Accuracy': 93.0, 'Precision': 92.0, 'Recall': 94.0, 'F1': 93.0, 'AUC': 97.0},
            'EfficientNet-B0': {'Accuracy': 94.0, 'Precision': 93.0, 'Recall': 95.0, 'F1': 94.0, 'AUC': 97.0},
            'ViT-Base': {'Accuracy': 91.0, 'Precision': 90.0, 'Recall': 92.0, 'F1': 91.0, 'AUC': 95.0},
            'Swin-Tiny': {'Accuracy': 93.0, 'Precision': 92.0, 'Recall': 94.0, 'F1': 93.0, 'AUC': 96.0}
        }
        
        df = pd.DataFrame(results).T
        
        # 表格显示
        st.dataframe(df.style.format("{:.1f}%").background_gradient(cmap='RdYlGn', axis=0),
                    width='stretch')
        
        # 柱状图
        fig, ax = plt.subplots(figsize=(12, 6))
        x = np.arange(len(results))
        width = 0.15
        metrics = ['Accuracy', 'Precision', 'Recall', 'F1']
        colors = ['#3498db', '#e74c3c', '#2ecc71', '#9b59b6']
        
        for i, (metric, color) in enumerate(zip(metrics, colors)):
            values = [results[m][metric] for m in results.keys()]
            ax.bar(x + i * width, values, width, label=metric, color=color)
        
        ax.set_ylabel('性能 (%)')
        ax.set_title('模型性能对比')
        ax.set_xticks(x + width * 1.5)
        ax.set_xticklabels(results.keys(), rotation=45, ha='right')
        ax.legend()
        ax.set_ylim(80, 100)
        ax.grid(axis='y', alpha=0.3)
        
        st.pyplot(fig)
        plt.close()
    
    with tab2:
        st.subheader("训练曲线")
        
        runs = get_available_training_runs()
        if runs:
            run_by_id = {r['run_id']: r for r in runs}
            run_ids = [r['run_id'] for r in runs]
            
            def _run_label(run_id: str) -> str:
                r = run_by_id.get(run_id, {})
                payload = r.get('payload', {}) or {}
                model = payload.get('model')
                mode = payload.get('mode')
                created_at = payload.get('created_at')
                best_acc = payload.get('best_val_acc')
                best_loss = payload.get('best_val_loss')
                parts = [run_id]
                if model or mode:
                    parts.append(f"{model or '-'} / {mode or '-'}")
                if created_at:
                    parts.append(str(created_at))
                if best_acc is not None and best_loss is not None:
                    try:
                        parts.append(f"best_acc={float(best_acc)*100:.2f}% best_loss={float(best_loss):.4f}")
                    except Exception:
                        pass
                return " | ".join(parts)
            
            default_run_ids = []
            if st.session_state.get('last_run_id') in run_by_id:
                default_run_ids = [st.session_state['last_run_id']]
            else:
                default_run_ids = [run_ids[0]]
            
            selected_run_ids = st.multiselect(
                "选择要展示的训练记录（可多选对比）",
                options=run_ids,
                default=default_run_ids,
                format_func=_run_label
            )
            
            selected_run_ids = [rid for rid in selected_run_ids if rid in run_by_id]
            if not selected_run_ids:
                selected_run_ids = default_run_ids
            
            rows = []
            for rid in selected_run_ids:
                payload = (run_by_id[rid].get('payload', {}) or {})
                rows.append({
                    'run_id': rid,
                    'created_at': payload.get('created_at'),
                    'model': payload.get('model'),
                    'mode': payload.get('mode'),
                    'epochs': payload.get('epochs'),
                    'batch_size': payload.get('batch_size'),
                    'lr': payload.get('lr'),
                    'best_epoch': payload.get('best_epoch'),
                    'best_val_loss': payload.get('best_val_loss'),
                    'best_val_acc(%)': (float(payload['best_val_acc']) * 100) if payload.get('best_val_acc') is not None else None
                })
            if rows:
                st.dataframe(pd.DataFrame(rows), width='stretch')
            
            histories = []
            for rid in selected_run_ids:
                payload = (run_by_id[rid].get('payload', {}) or {})
                history = payload.get('history')
                if isinstance(history, dict) and 'train_loss' in history and 'val_loss' in history:
                    histories.append((rid, history))
            
            if len(histories) == 1:
                rid, history = histories[0]
                fig, axes = plt.subplots(1, 2, figsize=(14, 5))
                epochs = range(1, len(history['train_loss']) + 1)
                
                axes[0].plot(epochs, history['train_loss'], 'b-', label='训练损失', marker='o', markersize=4)
                axes[0].plot(epochs, history['val_loss'], 'r-', label='验证损失', marker='o', markersize=4)
                axes[0].set_xlabel('Epoch')
                axes[0].set_ylabel('Loss')
                axes[0].set_title(f'损失曲线 ({rid})')
                axes[0].legend()
                axes[0].grid(alpha=0.3)
                
                axes[1].plot(epochs, [a*100 for a in history['train_acc']], 'b-', label='训练准确率', marker='o', markersize=4)
                axes[1].plot(epochs, [a*100 for a in history['val_acc']], 'r-', label='验证准确率', marker='o', markersize=4)
                axes[1].set_xlabel('Epoch')
                axes[1].set_ylabel('Accuracy (%)')
                axes[1].set_title(f'准确率曲线 ({rid})')
                axes[1].legend()
                axes[1].grid(alpha=0.3)
                
                st.pyplot(fig)
                plt.close()
            elif len(histories) > 1:
                fig, axes = plt.subplots(1, 2, figsize=(14, 5))
                
                for rid, history in histories:
                    epochs = range(1, len(history['val_loss']) + 1)
                    axes[0].plot(epochs, history['val_loss'], label=rid, marker='o', markersize=4)
                    axes[1].plot(epochs, [a*100 for a in history['val_acc']], label=rid, marker='o', markersize=4)
                
                axes[0].set_xlabel('Epoch')
                axes[0].set_ylabel('Val Loss')
                axes[0].set_title('验证损失对比')
                axes[0].legend()
                axes[0].grid(alpha=0.3)
                
                axes[1].set_xlabel('Epoch')
                axes[1].set_ylabel('Val Accuracy (%)')
                axes[1].set_title('验证准确率对比')
                axes[1].legend()
                axes[1].grid(alpha=0.3)
                
                st.pyplot(fig)
                plt.close()
            else:
                st.info("已找到训练记录文件，但未读取到可用的曲线数据")
        else:
            history = st.session_state.get('last_history')
            if history is None:
                checkpoints = get_available_checkpoints()
                for ckpt in checkpoints:
                    if 'best' in ckpt:
                        try:
                            ckpt_path = os.path.join(CHECKPOINT_DIR, ckpt)
                            checkpoint = torch.load(ckpt_path, map_location='cpu', weights_only=False)
                            if 'history' in checkpoint:
                                history = checkpoint['history']
                                break
                        except Exception:
                            pass
            
            if history:
                fig, axes = plt.subplots(1, 2, figsize=(14, 5))
                epochs = range(1, len(history['train_loss']) + 1)
                
                axes[0].plot(epochs, history['train_loss'], 'b-', label='训练损失', marker='o', markersize=4)
                axes[0].plot(epochs, history['val_loss'], 'r-', label='验证损失', marker='o', markersize=4)
                axes[0].set_xlabel('Epoch')
                axes[0].set_ylabel('Loss')
                axes[0].set_title('损失曲线')
                axes[0].legend()
                axes[0].grid(alpha=0.3)
                
                axes[1].plot(epochs, [a*100 for a in history['train_acc']], 'b-', label='训练准确率', marker='o', markersize=4)
                axes[1].plot(epochs, [a*100 for a in history['val_acc']], 'r-', label='验证准确率', marker='o', markersize=4)
                axes[1].set_xlabel('Epoch')
                axes[1].set_ylabel('Accuracy (%)')
                axes[1].set_title('准确率曲线')
                axes[1].legend()
                axes[1].grid(alpha=0.3)
                
                st.pyplot(fig)
                plt.close()
            else:
                st.info("暂无训练记录，请先在「模型训练」页面训练模型")
    
    with tab3:
        st.subheader("混淆矩阵")
        
        # 示例混淆矩阵
        mode = st.radio("分类模式", ["二分类", "三分类"], horizontal=True)
        
        if mode == "二分类":
            cm = np.array([[450, 50], [30, 470]])
            labels = ['正常', '肺炎']
        else:
            cm = np.array([[300, 20, 15], [25, 280, 30], [10, 35, 285]])
            labels = ['正常', '细菌', '病毒']
        
        fig, ax = plt.subplots(figsize=(8, 6))
        im = ax.imshow(cm, cmap='Blues')
        
        ax.set_xticks(range(len(labels)))
        ax.set_yticks(range(len(labels)))
        ax.set_xticklabels(labels)
        ax.set_yticklabels(labels)
        ax.set_xlabel('预测类别')
        ax.set_ylabel('真实类别')
        ax.set_title('混淆矩阵')
        
        for i in range(len(labels)):
            for j in range(len(labels)):
                ax.text(j, i, str(cm[i, j]), ha='center', va='center', 
                       color='white' if cm[i, j] > cm.max()/2 else 'black', fontsize=14)
        
        plt.colorbar(im)
        st.pyplot(fig)
        plt.close()

# ============================================
# 页面：关于
# ============================================
def page_about():
    st.header("ℹ️ 关于系统")
    
    st.markdown("""
    ## 基于深度学习的X光片肺炎检测算法研究与实现
    
    ### 项目简介
    
    本项目是一个基于深度学习的胸部X光片肺炎智能诊断系统，作为毕业设计项目实现。
    
    ### 技术栈
    
    - **深度学习框架**: PyTorch
    - **Web框架**: Streamlit
    - **模型**: ResNet50, VGG16, DenseNet121, EfficientNet-B0, ViT, Swin Transformer
    - **可解释性**: Grad-CAM
    
    ### 数据集
    
    使用 ZhangLabData: Chest X-Ray 数据集
    - 总计 5,856 张胸部X光图像
    - 包含正常、细菌性肺炎、病毒性肺炎三类
    
    ### 免责声明
    
    ⚠️ 本系统仅供研究和学习使用，诊断结果仅供参考，不能替代专业医生的诊断。
    如有健康问题，请及时就医。
    
    ---
    
    **版本**: 1.0.0  
    **更新日期**: 2025年12月
    """)

# ============================================
# 主程序
# ============================================
def main():
    # 侧边栏导航
    st.sidebar.title("🏥 导航菜单")
    
    pages = {
        "🏠 首页": page_home,
        "📊 数据集": page_dataset,
        "🎯 模型训练": page_training,
        "🔍 智能诊断": page_diagnosis,
        "📈 结果分析": page_analysis,
        "ℹ️ 关于": page_about
    }
    
    selection = st.sidebar.radio("选择页面", list(pages.keys()))
    
    # 系统状态
    st.sidebar.markdown("---")
    st.sidebar.subheader("💻 系统状态")
    
    gpu_info = get_gpu_status()
    if gpu_info["torch_cuda_available"]:
        st.sidebar.success(f"GPU: {gpu_info['torch_device_name']}")
        if gpu_info["torch_cuda_version"]:
            st.sidebar.caption(f"CUDA: {gpu_info['torch_cuda_version']}")
    else:
        if gpu_info["nvidia_smi_available"]:
            st.sidebar.warning("检测到NVIDIA显卡，但当前PyTorch为CPU版")
            if gpu_info["nvidia_gpu_name"]:
                st.sidebar.caption(gpu_info["nvidia_gpu_name"])
            st.sidebar.info("可用“启动系统.bat”自动安装CUDA版PyTorch后重启")
        else:
            st.sidebar.warning("仅CPU模式")
    
    # 运行选中的页面
    pages[selection]()

if __name__ == "__main__":
    main()

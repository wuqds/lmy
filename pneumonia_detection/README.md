# 基于深度学习的X光片肺炎检测系统

## 项目简介

基于深度学习的胸部X光片肺炎智能诊断系统，支持6种深度学习模型，提供完整的Web界面进行所有操作。

## 功能特性

- 🏠 **首页**: 系统概览、数据集统计
- 📊 **数据集**: 数据可视化、样本浏览
- 🎯 **模型训练**: 在线训练、参数配置
- 🔍 **智能诊断**: 上传图片、实时预测、Grad-CAM分析
- 📈 **结果分析**: 模型对比、训练曲线、混淆矩阵

## 支持的模型

| 模型 | 类型 | 特点 |
|------|------|------|
| ResNet-50 | CNN | 残差网络，深层基准模型 |
| VGG-16 | CNN | 经典架构 |
| DenseNet-121 | CNN | 密集连接，参数效率高 |
| EfficientNet-B0 | CNN | 效率与精度平衡 |
| ViT-Base | Transformer | 纯注意力机制 |
| Swin-Tiny | Transformer | 窗口注意力 |

## 快速启动

**双击 `启动系统.bat` 即可启动！**

或在终端运行：
```bash
cd pneumonia_detection
streamlit run web/app.py
```

启动后浏览器会自动打开 http://localhost:8501

## 数据集

使用 ZhangLabData: Chest X-Ray 数据集
- 训练集: 5232 张
- 测试集: 624 张
- 类别: NORMAL, BACTERIA, VIRUS

## 环境要求

- Python 3.8+
- PyTorch (推荐CUDA版本)
- Streamlit

安装依赖：
```bash
pip install -r requirements.txt
```

## 项目结构

```
pneumonia_detection/
├── web/app.py          # Web界面主程序
├── models/             # 深度学习模型
├── data/               # 数据处理
├── training/           # 训练模块
├── evaluation/         # 评估模块
├── visualization/      # 可视化模块
├── config/             # 配置文件
├── outputs/            # 输出目录
├── requirements.txt    # 依赖包
├── 启动系统.bat        # 一键启动
└── README.md           # 说明文档
```

## 免责声明

⚠️ 本系统仅供研究和学习使用，诊断结果仅供参考，不能替代专业医生的诊断。

---

**毕业设计项目** | 2025

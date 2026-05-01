"""结果显示组件"""
import streamlit as st
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from typing import List, Dict


def display_prediction_result(
    result: Dict,
    class_names: List[str]
):
    """
    显示预测结果
    
    Args:
        result: 预测结果字典
        class_names: 类别名称列表
    """
    pred_class = result['class_name']
    confidence = result['confidence']
    all_probs = result['all_probs']
    
    # 判断是否正常
    is_normal = pred_class == '正常'
    
    # 创建结果卡片
    if is_normal:
        st.success(f"""
        ### ✅ 诊断结果: {pred_class}
        
        **置信度**: {confidence*100:.1f}%
        
        肺部影像未发现明显异常。
        """)
    else:
        st.error(f"""
        ### ⚠️ 诊断结果: {pred_class}
        
        **置信度**: {confidence*100:.1f}%
        
        检测到疑似肺炎征象，建议进一步检查。
        """)
    
    # 概率分布图
    fig = go.Figure(data=[
        go.Bar(
            x=class_names,
            y=all_probs * 100,
            marker_color=['#4CAF50' if name == '正常' else '#F44336' 
                         for name in class_names],
            text=[f'{p*100:.1f}%' for p in all_probs],
            textposition='auto'
        )
    ])
    
    fig.update_layout(
        title='各类别预测概率',
        xaxis_title='类别',
        yaxis_title='概率 (%)',
        yaxis_range=[0, 100],
        showlegend=False,
        height=300
    )
    
    st.plotly_chart(fig, width='stretch')


def display_confidence_gauge(confidence: float, class_name: str):
    """
    显示置信度仪表盘
    
    Args:
        confidence: 置信度
        class_name: 类别名称
    """
    is_normal = class_name == '正常'
    color = '#4CAF50' if is_normal else '#F44336'
    
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=confidence * 100,
        title={'text': f"置信度 - {class_name}"},
        gauge={
            'axis': {'range': [0, 100]},
            'bar': {'color': color},
            'steps': [
                {'range': [0, 50], 'color': '#f8f9fa'},
                {'range': [50, 75], 'color': '#e9ecef'},
                {'range': [75, 100], 'color': '#dee2e6'}
            ],
            'threshold': {
                'line': {'color': 'black', 'width': 2},
                'thickness': 0.75,
                'value': confidence * 100
            }
        }
    ))
    
    fig.update_layout(height=250)
    st.plotly_chart(fig, width='stretch')


def display_comparison_chart(
    results: Dict[str, Dict],
    class_names: List[str]
):
    """
    显示多模型比较图表
    
    Args:
        results: 各模型结果 {模型名: result}
        class_names: 类别名称列表
    """
    model_names = list(results.keys())
    
    # 准备数据
    data = []
    for model_name, result in results.items():
        for i, class_name in enumerate(class_names):
            data.append({
                'Model': model_name,
                'Class': class_name,
                'Probability': result['all_probs'][i] * 100
            })
    
    import pandas as pd
    df = pd.DataFrame(data)
    
    fig = px.bar(
        df,
        x='Model',
        y='Probability',
        color='Class',
        barmode='group',
        title='多模型预测结果对比'
    )
    
    fig.update_layout(
        yaxis_title='概率 (%)',
        yaxis_range=[0, 100],
        legend_title='类别'
    )
    
    st.plotly_chart(fig, width='stretch')


def display_metrics_cards(metrics: Dict[str, float]):
    """
    显示评估指标卡片
    
    Args:
        metrics: 指标字典
    """
    cols = st.columns(4)
    
    metric_names = ['accuracy', 'precision', 'recall', 'f1']
    metric_labels = ['准确率', '精确率', '召回率', 'F1分数']
    
    for col, name, label in zip(cols, metric_names, metric_labels):
        value = metrics.get(name, 0)
        col.metric(label, f"{value*100:.1f}%")



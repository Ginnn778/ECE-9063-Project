"""
异常值检测分析
比较 Z-Score 和 IQR 方法
"""

import pandas as pd
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns

# 设置样式
plt.rcParams['font.family'] = 'Arial'
sns.set_style("whitegrid")

def load_and_clean_data():
    """加载并基础清洗数据"""
    base_path = Path(__file__).parent / 'Home Health Agency Cost Report'
    
    # 加载数据
    data_2020 = pd.read_csv(base_path / '2020' / 'CostReporthha_Final_20.csv', low_memory=False)
    data_2021 = pd.read_csv(base_path / '2021' / 'CostReporthha_Final_21.csv', low_memory=False)
    data_2022 = pd.read_csv(base_path / '2022' / 'CostReporthha_Final_22.csv', low_memory=False)
    
    data_2020['Year'] = 2020
    data_2021['Year'] = 2021
    data_2022['Year'] = 2022
    
    combined = pd.concat([data_2020, data_2021, data_2022], ignore_index=True)
    
    # 基础清洗（移除75%以上缺失的行）
    total_columns = len(combined.columns)
    missing_per_row = combined.isnull().sum(axis=1)
    missing_percentage = (missing_per_row / total_columns) * 100
    combined = combined[missing_percentage <= 75].copy()
    
    return combined

def detect_outliers_zscore(data, column, threshold=3):
    """使用Z-Score方法检测异常值"""
    col_data = data[column].dropna()
    if len(col_data) == 0:
        return pd.Series(dtype=bool)
    
    mean = col_data.mean()
    std = col_data.std()
    
    if std == 0:
        return pd.Series([False] * len(col_data))
    
    z_scores = np.abs((col_data - mean) / std)
    outliers = z_scores > threshold
    
    return outliers

def detect_outliers_iqr(data, column, multiplier=1.5):
    """使用IQR方法检测异常值"""
    col_data = data[column].dropna()
    if len(col_data) == 0:
        return pd.Series(dtype=bool)
    
    Q1 = col_data.quantile(0.25)
    Q3 = col_data.quantile(0.75)
    IQR = Q3 - Q1
    
    lower_bound = Q1 - multiplier * IQR
    upper_bound = Q3 + multiplier * IQR
    
    outliers = (col_data < lower_bound) | (col_data > upper_bound)
    
    return outliers

def analyze_outliers(data):
    """分析关键列的异常值"""
    
    print("="*80)
    print("异常值检测分析报告")
    print("="*80)
    
    # 选择关键数值列
    key_columns = [
        'Total Cost',
        'Total Charges',
        'Total, Medicare Title XVIII Visits',
        'Net Patient Revenues (line 1 minus line 2) Total',
        'Net Income or Loss for the period (line 18 plus line 32)',
        'Total Episodes-Total Visits'
    ]
    
    available_columns = [col for col in key_columns if col in data.columns]
    
    print(f"\n分析的列数: {len(available_columns)}")
    print(f"总记录数: {len(data):,}\n")
    
    results = []
    
    for col in available_columns:
        col_data = data[col].dropna()
        
        if len(col_data) == 0:
            continue
        
        # 基础统计
        mean_val = col_data.mean()
        median_val = col_data.median()
        std_val = col_data.std()
        min_val = col_data.min()
        max_val = col_data.max()
        
        # Z-Score 异常值检测
        z_outliers = detect_outliers_zscore(data, col, threshold=3)
        z_outlier_count = z_outliers.sum()
        z_outlier_pct = (z_outlier_count / len(col_data)) * 100
        
        # IQR 异常值检测
        iqr_outliers = detect_outliers_iqr(data, col, multiplier=1.5)
        iqr_outlier_count = iqr_outliers.sum()
        iqr_outlier_pct = (iqr_outlier_count / len(col_data)) * 100
        
        # 计算偏度
        skewness = col_data.skew()
        
        # 计算变异系数
        cv = (std_val / mean_val) * 100 if mean_val != 0 else 0
        
        results.append({
            'column': col,
            'mean': mean_val,
            'median': median_val,
            'std': std_val,
            'min': min_val,
            'max': max_val,
            'skewness': skewness,
            'cv': cv,
            'z_outliers': z_outlier_count,
            'z_outlier_pct': z_outlier_pct,
            'iqr_outliers': iqr_outlier_count,
            'iqr_outlier_pct': iqr_outlier_pct
        })
    
    # 打印详细结果
    print("-"*80)
    for i, result in enumerate(results, 1):
        print(f"\n{i}. {result['column']}")
        print(f"   {'='*76}")
        print(f"   基础统计:")
        print(f"     均值: {result['mean']:,.2f}")
        print(f"     中位数: {result['median']:,.2f}")
        print(f"     标准差: {result['std']:,.2f}")
        print(f"     最小值: {result['min']:,.2f}")
        print(f"     最大值: {result['max']:,.2f}")
        print(f"     偏度 (Skewness): {result['skewness']:.2f}")
        print(f"     变异系数 (CV): {result['cv']:.2f}%")
        print(f"   ")
        print(f"   异常值检测:")
        print(f"     Z-Score (|z| > 3): {result['z_outliers']:,} ({result['z_outlier_pct']:.2f}%)")
        print(f"     IQR (1.5×IQR): {result['iqr_outliers']:,} ({result['iqr_outlier_pct']:.2f}%)")
        print(f"   ")
        
        # 判断数据分布类型
        if abs(result['skewness']) < 0.5:
            distribution = "近似正态分布 → 推荐使用 Z-Score"
        elif abs(result['skewness']) < 1:
            distribution = "轻度偏态 → Z-Score 和 IQR 都可以"
        else:
            distribution = "严重偏态 → 强烈推荐使用 IQR"
        
        print(f"   分布特征: {distribution}")
        print(f"   {'='*76}")
    
    # 总结推荐
    print("\n" + "="*80)
    print("总体推荐")
    print("="*80)
    
    avg_skewness = np.mean([r['skewness'] for r in results])
    avg_z_pct = np.mean([r['z_outlier_pct'] for r in results])
    avg_iqr_pct = np.mean([r['iqr_outlier_pct'] for r in results])
    
    print(f"\n平均偏度: {avg_skewness:.2f}")
    print(f"Z-Score 平均检出率: {avg_z_pct:.2f}%")
    print(f"IQR 平均检出率: {avg_iqr_pct:.2f}%")
    
    print("\n📊 方法对比:")
    print("\n1. Z-Score 方法 (标准化方法)")
    print("   优点:")
    print("   ✓ 适合正态分布数据")
    print("   ✓ 基于均值和标准差，统计意义明确")
    print("   ✓ 阈值可调（通常用3）")
    print("   缺点:")
    print("   ✗ 对偏态分布敏感")
    print("   ✗ 受极端值影响大")
    
    print("\n2. IQR 方法 (四分位距方法)")
    print("   优点:")
    print("   ✓ 对偏态分布鲁棒")
    print("   ✓ 不受极端值影响")
    print("   ✓ 基于中位数，更稳健")
    print("   缺点:")
    print("   ✗ 可能过于保守")
    print("   ✗ 检出率通常较高")
    
    print("\n🎯 最终推荐:")
    if abs(avg_skewness) > 1:
        print("   ⭐ 强烈推荐使用 IQR 方法")
        print(f"   原因: 数据严重偏态 (平均偏度 = {avg_skewness:.2f})")
        print("   建议参数: multiplier = 1.5 (标准) 或 3.0 (宽松)")
    elif abs(avg_skewness) > 0.5:
        print("   ⭐ 推荐使用 IQR 方法")
        print(f"   原因: 数据有一定偏态 (平均偏度 = {avg_skewness:.2f})")
        print("   备选: Z-Score 方法也可接受")
    else:
        print("   ⭐ 可以使用 Z-Score 方法")
        print(f"   原因: 数据接近正态分布 (平均偏度 = {avg_skewness:.2f})")
        print("   备选: IQR 方法会更保守")
    
    print("\n💡 实施建议:")
    print("   1. 建议使用 IQR 方法，multiplier=3.0（宽松处理）")
    print("   2. 这样可以移除极端异常值，但保留合理的极值")
    print("   3. 对于医疗数据，过度清洗可能丢失重要信息")
    print("="*80)
    
    return results

def main():
    print("加载数据...")
    data = load_and_clean_data()
    print(f"数据加载完成: {len(data):,} 条记录\n")
    
    # 分析异常值
    results = analyze_outliers(data)
    
    print("\n分析完成!")

if __name__ == "__main__":
    main()

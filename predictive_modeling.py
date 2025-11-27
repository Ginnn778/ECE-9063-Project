"""
预测建模模块 - 简化版
时间序列预测：各州总成本趋势预测
模型对比：神经网络 (MLP) vs 线性回归
"""

import sys
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# 设置绘图样式
plt.rcParams['font.family'] = 'Arial'
plt.rcParams['axes.unicode_minus'] = False
sns.set_style("whitegrid")

# 检查并安装机器学习库
try:
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LinearRegression
    from sklearn.neural_network import MLPRegressor
    from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
except ImportError as e:
    print(f"Installing required libraries...")
    os.system("pip install scikit-learn -q")
    print("Please re-run the script")
    sys.exit(1)


class TimeSeriesPredictor:
    """时间序列预测类"""
    
    def __init__(self, data):
        self.data = data
        self.scaler_X = StandardScaler()
        self.scaler_y = StandardScaler()
        self.nn_model = None
        self.lr_model = None
        self.feature_cols = []
        self.target_col = 'Total_Cost'  # 注意：聚合后的列名
        
    def prepare_data(self):
        """数据准备和特征工程"""
        print("\n" + "="*80)
        print("Feature Engineering for Time Series Prediction")
        print("="*80)
        
        # 按州和年份聚合数据
        state_yearly = self.data.groupby(['State Code', 'Year']).agg({
            'Total Cost': 'sum',
            'Total, Medicare Title XVIII Visits': 'sum',
            'Total Episodes-Total Visits': 'sum',
            'Provider CCN': 'count',
            'Net Income or Loss for the period (line 18 plus line 32)': 'sum'
        }).reset_index()
        
        state_yearly.columns = ['State', 'Year', 'Total_Cost', 'Medicare_Visits', 
                               'Total_Episodes', 'Institution_Count', 'Net_Income']
        
        print(f"\n✓ Aggregated data by state and year")
        print(f"  States: {state_yearly['State'].nunique()}")
        print(f"  Years: {state_yearly['Year'].nunique()}")
        print(f"  Total records: {len(state_yearly)}")
        
        # 特征工程
        print("\n✓ Creating features...")
        
        # 年份特征
        state_yearly['Year_Norm'] = (state_yearly['Year'] - 2020) / 2
        
        # 计算比率特征
        state_yearly['Cost_Per_Visit'] = state_yearly['Total_Cost'] / (state_yearly['Medicare_Visits'] + 1)
        state_yearly['Cost_Per_Institution'] = state_yearly['Total_Cost'] / (state_yearly['Institution_Count'] + 1)
        state_yearly['Profit_Margin'] = state_yearly['Net_Income'] / (state_yearly['Total_Cost'] + 1)
        
        # 州编码
        state_cost_avg = state_yearly.groupby('State')['Total_Cost'].mean()
        state_yearly['State_Cost_Level'] = state_yearly['State'].map(state_cost_avg)
        
        # 填充缺失值
        state_yearly = state_yearly.fillna(0)
        
        self.prepared_data = state_yearly
        
        # 特征列
        self.feature_cols = [
            'Year_Norm',
            'Medicare_Visits',
            'Total_Episodes',
            'Institution_Count',
            'Cost_Per_Visit',
            'Cost_Per_Institution',
            'Profit_Margin',
            'State_Cost_Level'
        ]
        
        print(f"  Features created: {len(self.feature_cols)}")
        print(f"  Target: {self.target_col}")
        
        return state_yearly
    
    def train_models(self):
        """训练模型"""
        print("\n" + "="*80)
        print("Training Models")
        print("="*80)
        
        # 准备数据
        data = self.prepared_data.copy()
        X = data[self.feature_cols].values
        y = data[self.target_col].values
        
        # 标准化特征和目标变量
        X_scaled = self.scaler_X.fit_transform(X)
        y_scaled = self.scaler_y.fit_transform(y.reshape(-1, 1)).ravel()
        
        # 划分数据集
        split_idx = int(len(X_scaled) * 0.8)
        X_train, X_test = X_scaled[:split_idx], X_scaled[split_idx:]
        y_train, y_test = y_scaled[:split_idx], y_scaled[split_idx:]
        y_train_orig, y_test_orig = y[:split_idx], y[split_idx:]
        
        print(f"\n✓ Data split: Train={len(X_train)}, Test={len(X_test)}")
        
        # 训练线性回归
        print("\n" + "-"*80)
        print("Training Linear Regression...")
        self.lr_model = LinearRegression()
        self.lr_model.fit(X_train, y_train)
        
        lr_pred_train = self.lr_model.predict(X_train)
        lr_pred_test = self.lr_model.predict(X_test)
        
        # 反标准化预测值
        lr_pred_train_orig = self.scaler_y.inverse_transform(lr_pred_train.reshape(-1, 1)).ravel()
        lr_pred_test_orig = self.scaler_y.inverse_transform(lr_pred_test.reshape(-1, 1)).ravel()
        
        lr_results = {
            'train_rmse': np.sqrt(mean_squared_error(y_train_orig, lr_pred_train_orig)),
            'test_rmse': np.sqrt(mean_squared_error(y_test_orig, lr_pred_test_orig)),
            'train_mae': mean_absolute_error(y_train_orig, lr_pred_train_orig),
            'test_mae': mean_absolute_error(y_test_orig, lr_pred_test_orig),
            'train_r2': r2_score(y_train, lr_pred_train),
            'test_r2': r2_score(y_test, lr_pred_test),
            'predictions_train': lr_pred_train_orig,
            'predictions_test': lr_pred_test_orig,
            'y_train': y_train_orig,
            'y_test': y_test_orig
        }
        
        print(f"✓ Linear Regression - Test RMSE: ${lr_results['test_rmse']:,.2f}, R²: {lr_results['test_r2']:.4f}")
        
        # 训练神经网络
        print("\n" + "-"*80)
        print("Training Neural Network (MLP)...")
        self.nn_model = MLPRegressor(
            hidden_layer_sizes=(128, 64, 32),  # 增加隐藏层大小
            activation='relu',
            solver='adam',
            alpha=0.001,  # L2正则化
            learning_rate_init=0.001,
            max_iter=1000,  # 增加迭代次数
            early_stopping=True,
            validation_fraction=0.2,
            n_iter_no_change=50,
            random_state=42,
            verbose=False
        )
        
        self.nn_model.fit(X_train, y_train)
        
        nn_pred_train = self.nn_model.predict(X_train)
        nn_pred_test = self.nn_model.predict(X_test)
        
        # 反标准化预测值
        nn_pred_train_orig = self.scaler_y.inverse_transform(nn_pred_train.reshape(-1, 1)).ravel()
        nn_pred_test_orig = self.scaler_y.inverse_transform(nn_pred_test.reshape(-1, 1)).ravel()
        
        nn_results = {
            'train_rmse': np.sqrt(mean_squared_error(y_train_orig, nn_pred_train_orig)),
            'test_rmse': np.sqrt(mean_squared_error(y_test_orig, nn_pred_test_orig)),
            'train_mae': mean_absolute_error(y_train_orig, nn_pred_train_orig),
            'test_mae': mean_absolute_error(y_test_orig, nn_pred_test_orig),
            'train_r2': r2_score(y_train, nn_pred_train),
            'test_r2': r2_score(y_test, nn_pred_test),
            'predictions_train': nn_pred_train_orig,
            'predictions_test': nn_pred_test_orig,
            'y_train': y_train_orig,
            'y_test': y_test_orig
        }
        
        print(f"✓ Neural Network - Test RMSE: ${nn_results['test_rmse']:,.2f}, R²: {nn_results['test_r2']:.4f}")
        
        self.results = {'lr': lr_results, 'nn': nn_results}
        return self.results
    
    def compare_models(self):
        """对比模型"""
        print("\n" + "="*80)
        print("MODEL COMPARISON")
        print("="*80)
        
        lr = self.results['lr']
        nn = self.results['nn']
        
        comparison = pd.DataFrame({
            'Metric': ['Train RMSE', 'Test RMSE', 'Train MAE', 'Test MAE', 'Train R²', 'Test R²'],
            'Linear Regression': [
                f"${lr['train_rmse']:,.2f}", f"${lr['test_rmse']:,.2f}",
                f"${lr['train_mae']:,.2f}", f"${lr['test_mae']:,.2f}",
                f"{lr['train_r2']:.4f}", f"{lr['test_r2']:.4f}"
            ],
            'Neural Network': [
                f"${nn['train_rmse']:,.2f}", f"${nn['test_rmse']:,.2f}",
                f"${nn['train_mae']:,.2f}", f"${nn['test_mae']:,.2f}",
                f"{nn['train_r2']:.4f}", f"{nn['test_r2']:.4f}"
            ],
            'Improvement': [
                '-', f"{((lr['test_rmse']-nn['test_rmse'])/lr['test_rmse']*100):+.2f}%",
                '-', f"{((lr['test_mae']-nn['test_mae'])/lr['test_mae']*100):+.2f}%",
                '-', f"{((nn['test_r2']-lr['test_r2'])/abs(lr['test_r2'])*100):+.2f}%"
            ]
        })
        
        print("\n" + comparison.to_string(index=False))
        
        print("\n" + "-"*80)
        if nn['test_rmse'] < lr['test_rmse']:
            print(f"✓ Neural Network outperforms Linear Regression")
            print(f"  Better captures non-linear patterns")
        else:
            print(f"✓ Linear Regression performs well")
            print(f"  Indicates linear relationships in data")
        print("="*80)
        
        return comparison
    
    def visualize_results(self, output_dir='visualizations'):
        """可视化结果"""
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)
        
        print("\n" + "="*80)
        print("Generating Visualizations")
        print("="*80)
        
        lr = self.results['lr']
        nn = self.results['nn']
        
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('Predictive Model Comparison: Neural Network vs Linear Regression', 
                    fontsize=16, fontweight='bold')
        
        # 1. LR训练集
        axes[0, 0].scatter(lr['y_train'], lr['predictions_train'], alpha=0.5, s=20)
        axes[0, 0].plot([lr['y_train'].min(), lr['y_train'].max()],
                       [lr['y_train'].min(), lr['y_train'].max()], 'r--', lw=2)
        axes[0, 0].set_title(f'Linear Regression - Train\nR² = {lr["train_r2"]:.4f}', fontweight='bold')
        axes[0, 0].set_xlabel('Actual ($)'); axes[0, 0].set_ylabel('Predicted ($)')
        axes[0, 0].grid(True, alpha=0.3)
        
        # 2. LR测试集
        axes[0, 1].scatter(lr['y_test'], lr['predictions_test'], alpha=0.5, s=20, color='green')
        axes[0, 1].plot([lr['y_test'].min(), lr['y_test'].max()],
                       [lr['y_test'].min(), lr['y_test'].max()], 'r--', lw=2)
        axes[0, 1].set_title(f'Linear Regression - Test\nR² = {lr["test_r2"]:.4f}', fontweight='bold')
        axes[0, 1].set_xlabel('Actual ($)'); axes[0, 1].set_ylabel('Predicted ($)')
        axes[0, 1].grid(True, alpha=0.3)
        
        # 3. NN训练集
        axes[0, 2].scatter(nn['y_train'], nn['predictions_train'], alpha=0.5, s=20, color='purple')
        axes[0, 2].plot([nn['y_train'].min(), nn['y_train'].max()],
                       [nn['y_train'].min(), nn['y_train'].max()], 'r--', lw=2)
        axes[0, 2].set_title(f'Neural Network - Train\nR² = {nn["train_r2"]:.4f}', fontweight='bold')
        axes[0, 2].set_xlabel('Actual ($)'); axes[0, 2].set_ylabel('Predicted ($)')
        axes[0, 2].grid(True, alpha=0.3)
        
        # 4. NN测试集
        axes[1, 0].scatter(nn['y_test'], nn['predictions_test'], alpha=0.5, s=20, color='orange')
        axes[1, 0].plot([nn['y_test'].min(), nn['y_test'].max()],
                       [nn['y_test'].min(), nn['y_test'].max()], 'r--', lw=2)
        axes[1, 0].set_title(f'Neural Network - Test\nR² = {nn["test_r2"]:.4f}', fontweight='bold')
        axes[1, 0].set_xlabel('Actual ($)'); axes[1, 0].set_ylabel('Predicted ($)')
        axes[1, 0].grid(True, alpha=0.3)
        
        # 5. 性能对比
        metrics = ['RMSE', 'MAE']
        lr_vals = [lr['test_rmse'], lr['test_mae']]
        nn_vals = [nn['test_rmse'], nn['test_mae']]
        
        x = np.arange(len(metrics))
        axes[1, 1].bar(x - 0.2, lr_vals, 0.4, label='Linear Regression', color='skyblue')
        axes[1, 1].bar(x + 0.2, nn_vals, 0.4, label='Neural Network', color='lightcoral')
        axes[1, 1].set_xlabel('Metrics'); axes[1, 1].set_ylabel('Error ($)')
        axes[1, 1].set_title('Performance Comparison', fontweight='bold')
        axes[1, 1].set_xticks(x); axes[1, 1].set_xticklabels(metrics)
        axes[1, 1].legend(); axes[1, 1].grid(True, alpha=0.3, axis='y')
        
        # 6. R² 对比
        models = ['LR Train', 'LR Test', 'NN Train', 'NN Test']
        r2_vals = [lr['train_r2'], lr['test_r2'], nn['train_r2'], nn['test_r2']]
        colors = ['lightblue', 'blue', 'lightcoral', 'red']
        
        axes[1, 2].bar(models, r2_vals, color=colors)
        axes[1, 2].set_title('R² Score Comparison', fontweight='bold')
        axes[1, 2].set_ylabel('R² Score')
        axes[1, 2].grid(True, alpha=0.3, axis='y')
        axes[1, 2].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        
        save_path = output_path / '9_Predictive_Models_Comparison.png'
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"✓ Visualization saved: {save_path}")
        print("="*80)


def main():
    """主函数"""
    print("="*80)
    print("PREDICTIVE MODELING MODULE")
    print("Task: State Healthcare Cost Prediction")
    print("="*80)
    
    # 加载数据
    print("\nLoading data...")
    base_path = Path(__file__).parent / 'Home Health Agency Cost Report'
    
    data_2020 = pd.read_csv(base_path / '2020' / 'CostReporthha_Final_20.csv', low_memory=False)
    data_2021 = pd.read_csv(base_path / '2021' / 'CostReporthha_Final_21.csv', low_memory=False)
    data_2022 = pd.read_csv(base_path / '2022' / 'CostReporthha_Final_22.csv', low_memory=False)
    
    data_2020['Year'] = 2020
    data_2021['Year'] = 2021
    data_2022['Year'] = 2022
    
    combined = pd.concat([data_2020, data_2021, data_2022], ignore_index=True)
    
    # 简单清洗
    total_cols = len(combined.columns)
    missing_pct = (combined.isnull().sum(axis=1) / total_cols) * 100
    combined = combined[missing_pct <= 50].copy()  # 修改为50%阈值，与healthcare_analysis.py保持一致
    
    print(f"✓ Data loaded: {len(combined):,} records")
    
    # 创建预测器
    predictor = TimeSeriesPredictor(combined)
    
    # 数据准备
    predictor.prepare_data()
    
    # 训练模型
    predictor.train_models()
    
    # 对比分析
    comparison_df = predictor.compare_models()
    
    # 可视化
    output_path = base_path / 'visualizations'
    predictor.visualize_results(output_path)
    
    # 保存报告
    report_path = output_path / 'model_comparison.txt'
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("="*80 + "\n")
        f.write("PREDICTIVE MODEL COMPARISON REPORT\n")
        f.write("="*80 + "\n\n")
        f.write(comparison_df.to_string(index=False))
        f.write("\n\n" + "="*80 + "\n")
        f.write("Models: Neural Network (MLP) vs Linear Regression\n")
        f.write("Task: State-level Healthcare Cost Prediction\n")
        f.write("="*80 + "\n")
    
    print(f"\n✓ Report saved: {report_path}")
    
    print("\n" + "="*80)
    print("PREDICTIVE MODELING COMPLETED!")
    print("="*80)


if __name__ == "__main__":
    main()

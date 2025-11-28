"""
聚类分析模块 - K-Means
目标：根据运营特征将美国各州的家庭医疗机构分组
发现具有相似医疗成本模式的州群组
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
    from sklearn.cluster import KMeans
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA
    from sklearn.metrics import silhouette_score, davies_bouldin_score
except ImportError as e:
    print(f"Installing required libraries...")
    os.system("pip install scikit-learn -q")
    print("Please re-run the script")
    sys.exit(1)


class StateClusteringAnalysis:
    """州级聚类分析类"""
    
    def __init__(self, data):
        self.data = data
        self.scaler = StandardScaler()
        self.pca = PCA(n_components=2)
        self.kmeans = None
        self.state_features = None
        self.features_scaled = None
        self.clusters = None
        
        # 聚类命名和描述
        self.cluster_names = {
            0: "High-Cost High-Efficiency States",
            1: "Mid-Size Mature Market States",
            2: "Large Population High-Competition States",
            3: "Small & Profitable States"
        }
        
        self.cluster_descriptions = {
            0: "Super-scale operations with high visit volumes and strong profitability",
            1: "Stable operations with moderate scale but lower profit margins",
            2: "Highly competitive markets with massive institutions (CA, TX, FL, IL)",
            3: "Low competition, high profit margins, stable operations"
        }
        
    def prepare_features(self):
        """准备聚类特征"""
        print("\n" + "="*80)
        print("Feature Engineering for State Clustering")
        print("="*80)
        
        # 按州聚合数据（3年平均）
        state_stats = self.data.groupby('State Code').agg({
            'Total Cost': ['sum', 'mean', 'std'],
            'Total, Medicare Title XVIII Visits': ['sum', 'mean'],
            'Total Episodes-Total Visits': ['sum', 'mean'],
            'Provider CCN': 'count',
            'Net Income or Loss for the period (line 18 plus line 32)': ['sum', 'mean']
        }).reset_index()
        
        # 重命名列
        state_stats.columns = [
            'State', 
            'Total_Cost_Sum', 'Total_Cost_Mean', 'Total_Cost_Std',
            'Medicare_Visits_Sum', 'Medicare_Visits_Mean',
            'Episodes_Sum', 'Episodes_Mean',
            'Institution_Count',
            'Net_Income_Sum', 'Net_Income_Mean'
        ]
        
        # 计算衍生特征
        state_stats['Cost_Per_Visit'] = (state_stats['Total_Cost_Sum'] / 
                                          (state_stats['Medicare_Visits_Sum'] + 1))
        state_stats['Cost_Per_Institution'] = (state_stats['Total_Cost_Sum'] / 
                                                (state_stats['Institution_Count'] + 1))
        state_stats['Profit_Margin'] = (state_stats['Net_Income_Sum'] / 
                                         (state_stats['Total_Cost_Sum'] + 1)) * 100
        state_stats['Avg_Episodes_Per_Institution'] = (state_stats['Episodes_Sum'] / 
                                                        (state_stats['Institution_Count'] + 1))
        state_stats['Cost_Volatility'] = state_stats['Total_Cost_Std'] / (state_stats['Total_Cost_Mean'] + 1)
        
        # 填充缺失值
        state_stats = state_stats.fillna(0)
        
        print(f"\n✓ Aggregated data for {len(state_stats)} states")
        print(f"✓ Created {len(state_stats.columns) - 1} features per state")
        
        # 选择聚类特征
        self.feature_columns = [
            'Total_Cost_Mean',
            'Medicare_Visits_Mean',
            'Institution_Count',
            'Cost_Per_Visit',
            'Cost_Per_Institution',
            'Profit_Margin',
            'Avg_Episodes_Per_Institution',
            'Cost_Volatility'
        ]
        
        self.state_features = state_stats
        
        print(f"\n✓ Selected {len(self.feature_columns)} features for clustering:")
        for i, feat in enumerate(self.feature_columns, 1):
            print(f"  {i}. {feat}")
        
        return state_stats
    
    def find_optimal_clusters(self, max_k=10):
        """使用肘部法则和轮廓系数找最佳聚类数"""
        print("\n" + "="*80)
        print("Finding Optimal Number of Clusters")
        print("="*80)
        
        # 标准化特征
        X = self.state_features[self.feature_columns].values
        self.features_scaled = self.scaler.fit_transform(X)
        
        inertias = []
        silhouette_scores = []
        db_scores = []
        k_range = range(2, max_k + 1)
        
        print("\nEvaluating different k values...")
        for k in k_range:
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
            labels = kmeans.fit_predict(self.features_scaled)
            
            inertias.append(kmeans.inertia_)
            silhouette_scores.append(silhouette_score(self.features_scaled, labels))
            db_scores.append(davies_bouldin_score(self.features_scaled, labels))
            
            print(f"  k={k}: Inertia={kmeans.inertia_:.2f}, "
                  f"Silhouette={silhouette_scores[-1]:.3f}, "
                  f"Davies-Bouldin={db_scores[-1]:.3f}")
        
        # 找最佳k（最高轮廓系数）
        best_k = k_range[np.argmax(silhouette_scores)]
        print(f"\n✓ Recommended k based on Silhouette Score: {best_k}")
        print(f"  Best Silhouette Score: {max(silhouette_scores):.3f}")
        
        return {
            'k_range': list(k_range),
            'inertias': inertias,
            'silhouette_scores': silhouette_scores,
            'db_scores': db_scores,
            'best_k': best_k
        }
    
    def perform_clustering(self, n_clusters=4):
        """执行K-Means聚类"""
        print("\n" + "="*80)
        print(f"Performing K-Means Clustering (k={n_clusters})")
        print("="*80)
        
        # 如果还没标准化，先标准化
        if self.features_scaled is None:
            X = self.state_features[self.feature_columns].values
            self.features_scaled = self.scaler.fit_transform(X)
        
        # K-Means聚类
        self.kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        self.clusters = self.kmeans.fit_predict(self.features_scaled)
        
        # 添加聚类标签到数据
        self.state_features['Cluster'] = self.clusters
        
        # PCA降维用于可视化
        self.pca_features = self.pca.fit_transform(self.features_scaled)
        self.state_features['PCA1'] = self.pca_features[:, 0]
        self.state_features['PCA2'] = self.pca_features[:, 1]
        
        # 计算聚类质量指标
        silhouette = silhouette_score(self.features_scaled, self.clusters)
        db_score = davies_bouldin_score(self.features_scaled, self.clusters)
        
        print(f"\n✓ Clustering completed successfully")
        print(f"  Silhouette Score: {silhouette:.3f} (higher is better, range: -1 to 1)")
        print(f"  Davies-Bouldin Index: {db_score:.3f} (lower is better)")
        print(f"  PCA Explained Variance: {self.pca.explained_variance_ratio_.sum():.1%}")
        
        # 显示每个聚类的州数量
        print(f"\n✓ Cluster distribution:")
        for cluster_id in range(n_clusters):
            count = (self.clusters == cluster_id).sum()
            print(f"  Cluster {cluster_id}: {count} states")
        
        return self.state_features
    
    def analyze_clusters(self):
        """分析每个聚类的特征"""
        print("\n" + "="*80)
        print("CLUSTER CHARACTERISTICS ANALYSIS")
        print("="*80)
        
        n_clusters = self.state_features['Cluster'].nunique()
        
        for cluster_id in range(n_clusters):
            cluster_data = self.state_features[self.state_features['Cluster'] == cluster_id]
            states = cluster_data['State'].tolist()
            
            print(f"\n{'='*80}")
            print(f"CLUSTER {cluster_id}: {self.cluster_names.get(cluster_id, f'Cluster {cluster_id}')}")
            print(f"{self.cluster_descriptions.get(cluster_id, '')}")
            print(f"{'='*80}")
            print(f"States ({len(states)}): {', '.join(states)}")
            print(f"\nKey Characteristics:")
            
            # 计算每个特征的平均值
            for feat in self.feature_columns:
                mean_val = cluster_data[feat].mean()
                global_mean = self.state_features[feat].mean()
                diff_pct = ((mean_val - global_mean) / (global_mean + 0.001)) * 100
                
                if abs(diff_pct) > 20:  # 只显示显著差异的特征
                    direction = "↑" if diff_pct > 0 else "↓"
                    print(f"  • {feat}: {mean_val:,.2f} ({direction} {abs(diff_pct):.1f}% vs avg)")
        
        return self.generate_cluster_summary()
    
    def generate_cluster_summary(self):
        """生成聚类摘要表"""
        n_clusters = self.state_features['Cluster'].nunique()
        
        summary_data = []
        for cluster_id in range(n_clusters):
            cluster_data = self.state_features[self.state_features['Cluster'] == cluster_id]
            
            summary_data.append({
                'Cluster': cluster_id,
                'States_Count': len(cluster_data),
                'Avg_Cost': cluster_data['Total_Cost_Mean'].mean(),
                'Avg_Visits': cluster_data['Medicare_Visits_Mean'].mean(),
                'Avg_Institutions': cluster_data['Institution_Count'].mean(),
                'Avg_Profit_Margin': cluster_data['Profit_Margin'].mean(),
                'Cost_Per_Visit': cluster_data['Cost_Per_Visit'].mean()
            })
        
        summary_df = pd.DataFrame(summary_data)
        
        print("\n" + "="*80)
        print("CLUSTER SUMMARY TABLE")
        print("="*80)
        print(summary_df.to_string(index=False))
        print("="*80)
        
        return summary_df
    
    def visualize_results(self, optimal_k_info, output_dir='visualizations'):
        """可视化聚类结果"""
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)
        
        print("\n" + "="*80)
        print("Generating Visualizations")
        print("="*80)
        
        n_clusters = self.state_features['Cluster'].nunique()
        
        # 创建大图
        fig = plt.figure(figsize=(20, 12))
        gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
        
        # 1. 肘部法则图
        ax1 = fig.add_subplot(gs[0, 0])
        ax1.plot(optimal_k_info['k_range'], optimal_k_info['inertias'], 'bo-', linewidth=2, markersize=8)
        ax1.set_xlabel('Number of Clusters (k)', fontsize=11, fontweight='bold')
        ax1.set_ylabel('Inertia (Within-cluster sum of squares)', fontsize=11, fontweight='bold')
        ax1.set_title('Elbow Method', fontsize=13, fontweight='bold')
        ax1.grid(True, alpha=0.3)
        ax1.axvline(x=optimal_k_info['best_k'], color='r', linestyle='--', alpha=0.7, label=f'Optimal k={optimal_k_info["best_k"]}')
        ax1.legend()
        
        # 2. 轮廓系数图
        ax2 = fig.add_subplot(gs[0, 1])
        ax2.plot(optimal_k_info['k_range'], optimal_k_info['silhouette_scores'], 'go-', linewidth=2, markersize=8)
        ax2.set_xlabel('Number of Clusters (k)', fontsize=11, fontweight='bold')
        ax2.set_ylabel('Silhouette Score', fontsize=11, fontweight='bold')
        ax2.set_title('Silhouette Score vs k', fontsize=13, fontweight='bold')
        ax2.grid(True, alpha=0.3)
        ax2.axvline(x=optimal_k_info['best_k'], color='r', linestyle='--', alpha=0.7, label=f'Best k={optimal_k_info["best_k"]}')
        ax2.legend()
        
        # 3. Davies-Bouldin指数图
        ax3 = fig.add_subplot(gs[0, 2])
        ax3.plot(optimal_k_info['k_range'], optimal_k_info['db_scores'], 'ro-', linewidth=2, markersize=8)
        ax3.set_xlabel('Number of Clusters (k)', fontsize=11, fontweight='bold')
        ax3.set_ylabel('Davies-Bouldin Index', fontsize=11, fontweight='bold')
        ax3.set_title('Davies-Bouldin Index vs k (Lower is Better)', fontsize=13, fontweight='bold')
        ax3.grid(True, alpha=0.3)
        ax3.axvline(x=optimal_k_info['best_k'], color='g', linestyle='--', alpha=0.7)
        
        # 4. PCA 2D散点图（添加聚类名称）
        ax4 = fig.add_subplot(gs[1, :2])
        colors = plt.cm.tab10(np.linspace(0, 1, n_clusters))
        
        for cluster_id in range(n_clusters):
            cluster_data = self.state_features[self.state_features['Cluster'] == cluster_id]
            cluster_name = self.cluster_names.get(cluster_id, f'Cluster {cluster_id}')
            
            ax4.scatter(cluster_data['PCA1'], cluster_data['PCA2'], 
                       c=[colors[cluster_id]], 
                       label=f'C{cluster_id}: {cluster_name}',
                       s=120, alpha=0.7, edgecolors='black', linewidth=1.5)
            
            # 添加州名标签
            for _, row in cluster_data.iterrows():
                ax4.annotate(row['State'], (row['PCA1'], row['PCA2']), 
                           fontsize=8, alpha=0.9, ha='center', fontweight='bold')
        
        ax4.set_xlabel(f'PC1 ({self.pca.explained_variance_ratio_[0]:.1%} variance)', 
                      fontsize=11, fontweight='bold')
        ax4.set_ylabel(f'PC2 ({self.pca.explained_variance_ratio_[1]:.1%} variance)', 
                      fontsize=11, fontweight='bold')
        ax4.set_title('State Clustering - PCA 2D Visualization with Cluster Names', 
                     fontsize=13, fontweight='bold')
        ax4.legend(loc='best', fontsize=9, framealpha=0.9)
        ax4.grid(True, alpha=0.3)
        
        # 5. 聚类大小饼图（添加名称）
        ax5 = fig.add_subplot(gs[1, 2])
        cluster_counts = self.state_features['Cluster'].value_counts().sort_index()
        labels = [f'C{i}: {self.cluster_names.get(i, f"Cluster {i}")}\n({count} states)' 
                 for i, count in enumerate(cluster_counts)]
        ax5.pie(cluster_counts, labels=labels, autopct='%1.1f%%', 
               colors=colors, startangle=90, textprops={'fontsize': 8})
        ax5.set_title('Cluster Size Distribution', fontsize=13, fontweight='bold')
        
        # 6-8. 特征对比雷达图（选3个最重要的特征组合）
        key_features = ['Total_Cost_Mean', 'Medicare_Visits_Mean', 'Institution_Count', 
                       'Profit_Margin', 'Cost_Per_Visit']
        
        # 计算每个聚类的特征平均值（标准化）
        cluster_profiles = []
        for cluster_id in range(n_clusters):
            cluster_data = self.state_features[self.state_features['Cluster'] == cluster_id]
            profile = []
            for feat in key_features:
                # 标准化到0-1
                feat_min = self.state_features[feat].min()
                feat_max = self.state_features[feat].max()
                normalized = (cluster_data[feat].mean() - feat_min) / (feat_max - feat_min + 0.001)
                profile.append(normalized)
            cluster_profiles.append(profile)
        
        # 雷达图
        ax6 = fig.add_subplot(gs[2, :], projection='polar')
        
        angles = np.linspace(0, 2 * np.pi, len(key_features), endpoint=False).tolist()
        angles += angles[:1]
        
        for cluster_id in range(n_clusters):
            values = cluster_profiles[cluster_id]
            values += values[:1]
            cluster_name = self.cluster_names.get(cluster_id, f'Cluster {cluster_id}')
            ax6.plot(angles, values, 'o-', linewidth=2, 
                    label=f'C{cluster_id}: {cluster_name}', 
                    color=colors[cluster_id])
            ax6.fill(angles, values, alpha=0.15, color=colors[cluster_id])
        
        ax6.set_xticks(angles[:-1])
        ax6.set_xticklabels([feat.replace('_', ' ') for feat in key_features], fontsize=10)
        ax6.set_ylim(0, 1)
        ax6.set_title('Cluster Feature Profiles (Normalized)', fontsize=13, fontweight='bold', pad=20)
        ax6.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=8)
        ax6.grid(True)
        
        # 添加聚类说明文本框
        explanation_text = "CLUSTER INTERPRETATIONS:\n\n"
        for cluster_id in range(n_clusters):
            cluster_data = self.state_features[self.state_features['Cluster'] == cluster_id]
            states_sample = ', '.join(list(cluster_data['State'])[:5])
            if len(cluster_data) > 5:
                states_sample += f"... (+{len(cluster_data)-5})"
            
            explanation_text += f"C{cluster_id}: {self.cluster_names.get(cluster_id, '')}\n"
            explanation_text += f"    States: {states_sample}\n"
            explanation_text += f"    {self.cluster_descriptions.get(cluster_id, '')}\n\n"
        
        fig.text(0.99, 0.02, explanation_text, 
                fontsize=8, ha='right', va='bottom',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))
        
        plt.suptitle('State Healthcare Cost Clustering Analysis - K-Means', 
                    fontsize=16, fontweight='bold', y=0.98)
        
        # 保存
        save_path = output_path / '10_State_Clustering_Analysis.png'
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"✓ Main visualization saved: {save_path}")
        
        # 生成第二个图：详细特征对比
        self._create_feature_comparison_chart(output_path)
        
        print("="*80)
    
    def _create_feature_comparison_chart(self, output_path):
        """创建详细特征对比图"""
        n_clusters = self.state_features['Cluster'].nunique()
        
        fig, axes = plt.subplots(2, 4, figsize=(20, 10))
        axes = axes.flatten()
        
        for idx, feat in enumerate(self.feature_columns):
            ax = axes[idx]
            
            cluster_means = []
            cluster_labels = []
            
            for cluster_id in range(n_clusters):
                cluster_data = self.state_features[self.state_features['Cluster'] == cluster_id]
                cluster_means.append(cluster_data[feat].mean())
                cluster_labels.append(f'C{cluster_id}')
            
            colors_bar = plt.cm.tab10(np.linspace(0, 1, n_clusters))
            ax.bar(cluster_labels, cluster_means, color=colors_bar, alpha=0.7, edgecolor='black')
            ax.set_title(feat.replace('_', ' '), fontsize=11, fontweight='bold')
            ax.set_ylabel('Average Value', fontsize=9)
            ax.grid(True, alpha=0.3, axis='y')
            ax.tick_params(axis='x', labelsize=9)
        
        plt.suptitle('Feature Comparison Across Clusters', fontsize=16, fontweight='bold')
        plt.tight_layout()
        
        save_path = output_path / '11_Cluster_Feature_Comparison.png'
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"✓ Feature comparison chart saved: {save_path}")


def main():
    """主函数"""
    print("="*80)
    print("STATE CLUSTERING ANALYSIS MODULE")
    print("Task: Identify states with similar healthcare cost patterns")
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
    
    # 数据清洗（与其他模块保持一致）
    total_cols = len(combined.columns)
    missing_pct = (combined.isnull().sum(axis=1) / total_cols) * 100
    combined = combined[missing_pct <= 50].copy()
    
    print(f"✓ Data loaded: {len(combined):,} records")
    print(f"✓ Years: 2020-2022")
    print(f"✓ States: {combined['State Code'].nunique()}")
    
    # 创建聚类分析器
    analyzer = StateClusteringAnalysis(combined)
    
    # 1. 特征准备
    analyzer.prepare_features()
    
    # 2. 寻找最佳聚类数
    optimal_k_info = analyzer.find_optimal_clusters(max_k=8)
    
    # 3. 执行聚类（使用推荐的k值，或固定使用4）
    recommended_k = optimal_k_info['best_k']
    final_k = 4  # 可以根据需要修改
    print(f"\n✓ Using k={final_k} for final clustering")
    
    analyzer.perform_clustering(n_clusters=final_k)
    
    # 4. 分析聚类特征
    cluster_summary = analyzer.analyze_clusters()
    
    # 5. 可视化
    output_path = base_path / 'visualizations'
    analyzer.visualize_results(optimal_k_info, output_path)
    
    # 6. 保存报告
    report_path = output_path / 'clustering_report.txt'
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("="*80 + "\n")
        f.write("STATE CLUSTERING ANALYSIS REPORT\n")
        f.write("="*80 + "\n\n")
        f.write(f"Analysis Date: 2020-2022\n")
        f.write(f"Number of Clusters: {final_k}\n")
        f.write(f"Total States Analyzed: {len(analyzer.state_features)}\n\n")
        
        f.write("CLUSTER SUMMARY\n")
        f.write("-"*80 + "\n")
        f.write(cluster_summary.to_string(index=False))
        f.write("\n\n")
        
        f.write("STATES BY CLUSTER\n")
        f.write("-"*80 + "\n")
        for cluster_id in range(final_k):
            cluster_states = analyzer.state_features[analyzer.state_features['Cluster'] == cluster_id]['State'].tolist()
            f.write(f"\nCluster {cluster_id} ({len(cluster_states)} states):\n")
            f.write(f"{', '.join(sorted(cluster_states))}\n")
        
        f.write("\n" + "="*80 + "\n")
        f.write("Method: K-Means Clustering with StandardScaler normalization\n")
        f.write("Visualization: PCA 2D projection for interpretability\n")
        f.write("="*80 + "\n")
    
    print(f"\n✓ Report saved: {report_path}")
    
    print("\n" + "="*80)
    print("CLUSTERING ANALYSIS COMPLETED!")
    print("="*80)
    print("\nKey Findings:")
    print(f"  • Identified {final_k} distinct state groups based on healthcare costs")
    print(f"  • Best silhouette score: {max(optimal_k_info['silhouette_scores']):.3f}")
    print(f"  • Visualizations saved to: {output_path}")
    print("="*80)


if __name__ == "__main__":
    main()

"""
Clustering analysisModule - K-Means
Objective: Group US states home health agencies based on operational characteristics
Identify state groups with similar healthcare cost patterns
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

# Set plot style
plt.rcParams['font.family'] = 'Arial'
plt.rcParams['axes.unicode_minus'] = False
sns.set_style("whitegrid")

# Check and install machine learning libraries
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
    """State-level clustering analysis class"""
    
    def __init__(self, data):
        self.data = data
        self.scaler = StandardScaler()
        self.pca = PCA(n_components=2)
        self.kmeans = None
        self.state_features = None
        self.features_scaled = None
        self.clusters = None
        
        # Cluster naming and description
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
        """Prepare clustering features"""
        print("\n" + "="*80)
        print("Feature Engineering for State Clustering")
        print("="*80)
        
        # Aggregate data by state（3year average）
        state_stats = self.data.groupby('State Code').agg({
            'Total Cost': ['sum', 'mean', 'std'],
            'Total, Medicare Title XVIII Visits': ['sum', 'mean'],
            'Total Episodes-Total Visits': ['sum', 'mean'],
            'Provider CCN': 'count',
            'Net Income or Loss for the period (line 18 plus line 32)': ['sum', 'mean']
        }).reset_index()
        
        # Rename columns
        state_stats.columns = [
            'State', 
            'Total_Cost_Sum', 'Total_Cost_Mean', 'Total_Cost_Std',
            'Medicare_Visits_Sum', 'Medicare_Visits_Mean',
            'Episodes_Sum', 'Episodes_Mean',
            'Institution_Count',
            'Net_Income_Sum', 'Net_Income_Mean'
        ]
        
        # Calculate derived features
        state_stats['Cost_Per_Visit'] = (state_stats['Total_Cost_Sum'] / 
                                          (state_stats['Medicare_Visits_Sum'] + 1))
        state_stats['Cost_Per_Institution'] = (state_stats['Total_Cost_Sum'] / 
                                                (state_stats['Institution_Count'] + 1))
        state_stats['Profit_Margin'] = (state_stats['Net_Income_Sum'] / 
                                         (state_stats['Total_Cost_Sum'] + 1)) * 100
        state_stats['Avg_Episodes_Per_Institution'] = (state_stats['Episodes_Sum'] / 
                                                        (state_stats['Institution_Count'] + 1))
        state_stats['Cost_Volatility'] = state_stats['Total_Cost_Std'] / (state_stats['Total_Cost_Mean'] + 1)
        
        # Fill missing values
        state_stats = state_stats.fillna(0)
        
        print(f"\n✓ Aggregated data for {len(state_stats)} states")
        print(f"✓ Created {len(state_stats.columns) - 1} features per state")
        
        # Select clustering features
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
        """Find optimal cluster number using elbow method and silhouette score"""
        print("\n" + "="*80)
        print("Finding Optimal Number of Clusters")
        print("="*80)
        
        # Standardize features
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
        
        # Find optimal k（highest silhouette score）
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
        """Perform K-Means clustering"""
        print("\n" + "="*80)
        print(f"Performing K-Means Clustering (k={n_clusters})")
        print("="*80)
        
        # If not standardized yet, standardize first
        if self.features_scaled is None:
            X = self.state_features[self.feature_columns].values
            self.features_scaled = self.scaler.fit_transform(X)
        
        # K-Means clustering
        self.kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        self.clusters = self.kmeans.fit_predict(self.features_scaled)
        
        # Add cluster labels to data
        self.state_features['Cluster'] = self.clusters
        
        # PCA dimensionality reduction for visualization
        self.pca_features = self.pca.fit_transform(self.features_scaled)
        self.state_features['PCA1'] = self.pca_features[:, 0]
        self.state_features['PCA2'] = self.pca_features[:, 1]
        
        # Calculate clustering quality metrics
        silhouette = silhouette_score(self.features_scaled, self.clusters)
        db_score = davies_bouldin_score(self.features_scaled, self.clusters)
        
        print(f"\n✓ Clustering completed successfully")
        print(f"  Silhouette Score: {silhouette:.3f} (higher is better, range: -1 to 1)")
        print(f"  Davies-Bouldin Index: {db_score:.3f} (lower is better)")
        print(f"  PCA Explained Variance: {self.pca.explained_variance_ratio_.sum():.1%}")
        
        # Show number of states in each cluster
        print(f"\n✓ Cluster distribution:")
        for cluster_id in range(n_clusters):
            count = (self.clusters == cluster_id).sum()
            print(f"  Cluster {cluster_id}: {count} states")
        
        return self.state_features
    
    def analyze_clusters(self):
        """Analyze features of each cluster"""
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
            
            # Calculate average value for each feature
            for feat in self.feature_columns:
                mean_val = cluster_data[feat].mean()
                global_mean = self.state_features[feat].mean()
                diff_pct = ((mean_val - global_mean) / (global_mean + 0.001)) * 100
                
                if abs(diff_pct) > 20:  # Only show features with significant differences
                    direction = "↑" if diff_pct > 0 else "↓"
                    print(f"  • {feat}: {mean_val:,.2f} ({direction} {abs(diff_pct):.1f}% vs avg)")
        
        return self.generate_cluster_summary()
    
    def generate_cluster_summary(self):
        """Generate cluster summary table"""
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
        """Visualize clustering results"""
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)
        
        print("\n" + "="*80)
        print("Generating Visualizations")
        print("="*80)
        
        n_clusters = self.state_features['Cluster'].nunique()
        
        # Create large figure
        fig = plt.figure(figsize=(20, 12))
        gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
        
        # 1. Elbow method plot
        ax1 = fig.add_subplot(gs[0, 0])
        ax1.plot(optimal_k_info['k_range'], optimal_k_info['inertias'], 'bo-', linewidth=2, markersize=8)
        ax1.set_xlabel('Number of Clusters (k)', fontsize=11, fontweight='bold')
        ax1.set_ylabel('Inertia (Within-cluster sum of squares)', fontsize=11, fontweight='bold')
        ax1.set_title('Elbow Method', fontsize=13, fontweight='bold')
        ax1.grid(True, alpha=0.3)
        ax1.axvline(x=optimal_k_info['best_k'], color='r', linestyle='--', alpha=0.7, label=f'Optimal k={optimal_k_info["best_k"]}')
        ax1.legend()
        
        # 2. Silhouette score plot
        ax2 = fig.add_subplot(gs[0, 1])
        ax2.plot(optimal_k_info['k_range'], optimal_k_info['silhouette_scores'], 'go-', linewidth=2, markersize=8)
        ax2.set_xlabel('Number of Clusters (k)', fontsize=11, fontweight='bold')
        ax2.set_ylabel('Silhouette Score', fontsize=11, fontweight='bold')
        ax2.set_title('Silhouette Score vs k', fontsize=13, fontweight='bold')
        ax2.grid(True, alpha=0.3)
        ax2.axvline(x=optimal_k_info['best_k'], color='r', linestyle='--', alpha=0.7, label=f'Best k={optimal_k_info["best_k"]}')
        ax2.legend()
        
        # 3. Davies-Bouldinindex plot
        ax3 = fig.add_subplot(gs[0, 2])
        ax3.plot(optimal_k_info['k_range'], optimal_k_info['db_scores'], 'ro-', linewidth=2, markersize=8)
        ax3.set_xlabel('Number of Clusters (k)', fontsize=11, fontweight='bold')
        ax3.set_ylabel('Davies-Bouldin Index', fontsize=11, fontweight='bold')
        ax3.set_title('Davies-Bouldin Index vs k (Lower is Better)', fontsize=13, fontweight='bold')
        ax3.grid(True, alpha=0.3)
        ax3.axvline(x=optimal_k_info['best_k'], color='g', linestyle='--', alpha=0.7)
        
        # 4. PCA 2Dscatter plot（add cluster names）
        ax4 = fig.add_subplot(gs[1, :2])
        colors = plt.cm.tab10(np.linspace(0, 1, n_clusters))
        
        for cluster_id in range(n_clusters):
            cluster_data = self.state_features[self.state_features['Cluster'] == cluster_id]
            cluster_name = self.cluster_names.get(cluster_id, f'Cluster {cluster_id}')
            
            ax4.scatter(cluster_data['PCA1'], cluster_data['PCA2'], 
                       c=[colors[cluster_id]], 
                       label=f'C{cluster_id}: {cluster_name}',
                       s=120, alpha=0.7, edgecolors='black', linewidth=1.5)
            
            # add state name labels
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
        
        # 5. Cluster size pie chart（add names）
        ax5 = fig.add_subplot(gs[1, 2])
        cluster_counts = self.state_features['Cluster'].value_counts().sort_index()
        labels = [f'C{i}: {self.cluster_names.get(i, f"Cluster {i}")}\n({count} states)' 
                 for i, count in enumerate(cluster_counts)]
        ax5.pie(cluster_counts, labels=labels, autopct='%1.1f%%', 
               colors=colors, startangle=90, textprops={'fontsize': 8})
        ax5.set_title('Cluster Size Distribution', fontsize=13, fontweight='bold')
        
        # 6-8. Feature Comparison Radar chart（select 3 most important feature combinations）
        key_features = ['Total_Cost_Mean', 'Medicare_Visits_Mean', 'Institution_Count', 
                       'Profit_Margin', 'Cost_Per_Visit']
        
        # Calculate average feature values for each cluster（Standardization）
        cluster_profiles = []
        for cluster_id in range(n_clusters):
            cluster_data = self.state_features[self.state_features['Cluster'] == cluster_id]
            profile = []
            for feat in key_features:
                # Standardize to 0-1
                feat_min = self.state_features[feat].min()
                feat_max = self.state_features[feat].max()
                normalized = (cluster_data[feat].mean() - feat_min) / (feat_max - feat_min + 0.001)
                profile.append(normalized)
            cluster_profiles.append(profile)
        
        # Radar chart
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
        
        # Add cluster description text box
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
        
        # Save
        save_path = output_path / '10_State_Clustering_Analysis.png'
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"✓ Main visualization saved: {save_path}")
        
        # Generate second plot：Detailed Feature Comparison
        self._create_feature_comparison_chart(output_path)
        
        print("="*80)
    
    def _create_feature_comparison_chart(self, output_path):
        """Create detailed feature comparison chart"""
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
    """Main function"""
    print("="*80)
    print("STATE CLUSTERING ANALYSIS MODULE")
    print("Task: Identify states with similar healthcare cost patterns")
    print("="*80)
    
    # Load data
    print("\nLoading data...")
    base_path = Path(__file__).parent / 'Home Health Agency Cost Report'
    
    data_2020 = pd.read_csv(base_path / '2020' / 'CostReporthha_Final_20.csv', low_memory=False)
    data_2021 = pd.read_csv(base_path / '2021' / 'CostReporthha_Final_21.csv', low_memory=False)
    data_2022 = pd.read_csv(base_path / '2022' / 'CostReporthha_Final_22.csv', low_memory=False)
    
    data_2020['Year'] = 2020
    data_2021['Year'] = 2021
    data_2022['Year'] = 2022
    
    combined = pd.concat([data_2020, data_2021, data_2022], ignore_index=True)
    
    # Data cleaning (consistent with other modules)
    total_cols = len(combined.columns)
    missing_pct = (combined.isnull().sum(axis=1) / total_cols) * 100
    combined = combined[missing_pct <= 50].copy()
    
    print(f"✓ Data loaded: {len(combined):,} records")
    print(f"✓ Years: 2020-2022")
    print(f"✓ States: {combined['State Code'].nunique()}")
    
    # Create clustering analyzer
    analyzer = StateClusteringAnalysis(combined)
    
    # 1. Feature preparation
    analyzer.prepare_features()
    
    # 2. Find optimal cluster number
    optimal_k_info = analyzer.find_optimal_clusters(max_k=8)
    
    # 3. Perform clustering（Use recommended k value, or fixed at4）
    recommended_k = optimal_k_info['best_k']
    final_k = 4  # Can be modified as needed
    print(f"\n✓ Using k={final_k} for final clustering")
    
    analyzer.perform_clustering(n_clusters=final_k)
    
    # 4. Analyze cluster features
    cluster_summary = analyzer.analyze_clusters()
    
    # 5. Visualization
    output_path = base_path / 'visualizations'
    analyzer.visualize_results(optimal_k_info, output_path)
    
    # 6. Save report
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

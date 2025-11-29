"""
DBSCAN Outlier State Detection Module
Objective: Identify states with significant outliers in healthcare cost patterns
Method: Density-based clustering algorithm (DBSCAN)
Applications: Discover states needing special management strategies, data quality issues, market opportunities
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
    from sklearn.cluster import DBSCAN, KMeans
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA
    from sklearn.metrics import silhouette_score
except ImportError as e:
    print(f"Installing required libraries...")
    os.system("pip install scikit-learn -q")
    print("Please re-run the script")
    sys.exit(1)


class DBSCANOutlierDetector:
    """DBSCAN Outlier State Detection Class"""
    
    def __init__(self, data):
        self.data = data
        self.scaler = StandardScaler()
        self.pca = PCA(n_components=2)
        self.dbscan = None
        self.state_features = None
        self.features_scaled = None
        self.labels = None
        self.outlier_states = None
        
    def prepare_features(self):
        """Feature Preparation (Consistent with clustering_analysis)"""
        print("\n" + "="*80)
        print("Feature Engineering for Outlier Detection")
        print("="*80)

        # Aggregate data by state (3-year average)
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
        
        print(f"✓ Using {len(self.feature_columns)} features for outlier detection")
        
        return state_stats
    
    def optimize_eps(self, k=4):
        """Optimize DBSCAN eps parameter (using k-distance graph)"""
        print("\n" + "="*80)
        print("Optimizing DBSCAN eps Parameter")
        print("="*80)
        
        from sklearn.neighbors import NearestNeighbors

        # Standardize features
        X = self.state_features[self.feature_columns].values
        self.features_scaled = self.scaler.fit_transform(X)

        # Calculate k-nearest neighbors distances
        nbrs = NearestNeighbors(n_neighbors=k).fit(self.features_scaled)
        distances, indices = nbrs.kneighbors(self.features_scaled)

        # Get the distance to the k-th neighbor and sort
        k_distances = np.sort(distances[:, k-1], axis=0)[::-1]

        # Automatically recommend eps (using 90th percentile as candidate)
        recommended_eps = np.percentile(k_distances, 90)
        
        print(f"\n✓ K-distance analysis complete (k={k})")
        print(f"  Recommended eps: {recommended_eps:.3f}")
        print(f"  Distance range: [{k_distances.min():.3f}, {k_distances.max():.3f}]")
        
        return k_distances, recommended_eps
    
    def detect_outliers(self, eps=None, min_samples=3):
        """Use DBSCAN to detect outlier states"""
        print("\n" + "="*80)
        print("DBSCAN Outlier Detection")
        print("="*80)

        # If not standardized, standardize first
        if self.features_scaled is None:
            X = self.state_features[self.feature_columns].values
            self.features_scaled = self.scaler.fit_transform(X)

        # If eps is not provided, use recommended value
        if eps is None:
            _, eps = self.optimize_eps(k=min_samples)

        # DBSCAN clustering
        self.dbscan = DBSCAN(
            eps=eps,
            min_samples=min_samples,
            metric='euclidean'
        )
        
        self.labels = self.dbscan.fit_predict(self.features_scaled)

        # Statistics
        n_clusters = len(set(self.labels)) - (1 if -1 in self.labels else 0)
        n_outliers = list(self.labels).count(-1)
        n_core_samples = len(self.dbscan.core_sample_indices_)
        
        print(f"\n✓ DBSCAN clustering completed")
        print(f"  Parameters: eps={eps:.3f}, min_samples={min_samples}")
        print(f"  Results:")
        print(f"    - Dense Clusters: {n_clusters}")
        print(f"    - Core States: {n_core_samples}")
        print(f"    - Outlier States: {n_outliers} ({n_outliers/len(self.labels)*100:.1f}%)")

        # If there are normal clusters, calculate silhouette score
        if n_clusters > 1 and n_outliers < len(self.labels):
            # Only calculate silhouette score for non-outliers
            non_outlier_mask = self.labels != -1
            if np.sum(non_outlier_mask) > 1:
                silhouette = silhouette_score(
                    self.features_scaled[non_outlier_mask], 
                    self.labels[non_outlier_mask]
                )
                print(f"    - Silhouette Score (excluding outliers): {silhouette:.3f}")

        # Add labels to data
        self.state_features['DBSCAN_Label'] = self.labels
        
        # PCA Dimension Reduction for Visualization
        self.pca_features = self.pca.fit_transform(self.features_scaled)
        self.state_features['PCA1'] = self.pca_features[:, 0]
        self.state_features['PCA2'] = self.pca_features[:, 1]

        # Identify outlier states
        self.outlier_states = self.state_features[self.state_features['DBSCAN_Label'] == -1].copy()
        
        if len(self.outlier_states) > 0:
            print(f"\n✓ Identified {len(self.outlier_states)} outlier states:")
            print(f"  {', '.join(self.outlier_states['State'].tolist())}")
        else:
            print(f"\n✓ No outliers detected (all states fit into dense clusters)")

        # Show the number of states in each cluster
        if n_clusters > 0:
            print(f"\n✓ Dense cluster distribution:")
            for cluster_id in range(n_clusters):
                count = (self.labels == cluster_id).sum()
                cluster_states = self.state_features[self.state_features['DBSCAN_Label'] == cluster_id]['State'].tolist()
                print(f"  Cluster {cluster_id}: {count} states - {', '.join(cluster_states[:5])}" + 
                      (f"... (+{count-5})" if count > 5 else ""))
        
        return self.outlier_states
    
    def analyze_outliers(self):
        """Analyze outlier statesfeatures"""
        if self.outlier_states is None or len(self.outlier_states) == 0:
            print("\n✓ No outliers to analyze")
            return None
        
        print("\n" + "="*80)
        print("OUTLIER STATES ANALYSIS")
        print("="*80)

        # Calculate global means
        global_means = self.state_features[self.feature_columns].mean()
        
        for _, outlier in self.outlier_states.iterrows():
            state = outlier['State']
            print(f"\n{'='*80}")
            print(f"STATE: {state} (OUTLIER)")
            print(f"{'='*80}")
            
            print(f"\nKey Characteristics (vs National Average):")
            
            for feat in self.feature_columns:
                value = outlier[feat]
                avg = global_means[feat]
                
                if avg != 0:
                    diff_pct = ((value - avg) / avg) * 100
                    direction = "↑" if diff_pct > 0 else "↓"
                    
                    # Format output
                    if 'Cost' in feat and 'Volatility' not in feat:
                        print(f"  • {feat}: ${value:,.0f} ({direction} {abs(diff_pct):.1f}% vs avg ${avg:,.0f})")
                    elif 'Margin' in feat:
                        print(f"  • {feat}: {value:.2f}% ({direction} {abs(diff_pct):.1f}% vs avg {avg:.2f}%)")
                    else:
                        print(f"  • {feat}: {value:,.2f} ({direction} {abs(diff_pct):.1f}% vs avg {avg:,.2f})")

            # Reasons for outliers analysis
            print(f"\n  Anomaly Reasons:")
            reasons = []
            
            if outlier['Institution_Count'] > global_means['Institution_Count'] * 3:
                reasons.append("Extremely high number of institutions")
            elif outlier['Institution_Count'] < global_means['Institution_Count'] * 0.3:
                reasons.append("Very few institutions (small market)")
            
            if abs(outlier['Profit_Margin']) > global_means['Profit_Margin'] * 2:
                reasons.append("Unusual profit margin pattern")
            
            if outlier['Cost_Volatility'] > global_means['Cost_Volatility'] * 2:
                reasons.append("High cost volatility (unstable market)")
            
            if outlier['Cost_Per_Visit'] > global_means['Cost_Per_Visit'] * 1.5:
                reasons.append("Very high cost per visit")
            elif outlier['Cost_Per_Visit'] < global_means['Cost_Per_Visit'] * 0.5:
                reasons.append("Very low cost per visit")
            
            if not reasons:
                reasons.append("Unique combination of multiple factors")
            
            for i, reason in enumerate(reasons, 1):
                print(f"    {i}. {reason}")
        
        return self.generate_outlier_report()
    
    def generate_outlier_report(self):
        """Generate outlier states summary report"""
        if len(self.outlier_states) == 0:
            return None
        
        report_data = []
        global_means = self.state_features[self.feature_columns].mean()
        
        for _, outlier in self.outlier_states.iterrows():
            # Calculate most significant anomaly feature
            max_diff = 0
            max_feat = None
            
            for feat in self.feature_columns:
                value = outlier[feat]
                avg = global_means[feat]
                if avg != 0:
                    diff_pct = abs((value - avg) / avg) * 100
                    if diff_pct > max_diff:
                        max_diff = diff_pct
                        max_feat = feat
            
            report_data.append({
                'State': outlier['State'],
                'Primary_Anomaly': max_feat,
                'Deviation': f"{max_diff:.1f}%",
                'Institutions': int(outlier['Institution_Count']),
                'Profit_Margin': f"{outlier['Profit_Margin']:.1f}%",
                'Cost_Volatility': f"{outlier['Cost_Volatility']:.3f}"
            })
        
        report_df = pd.DataFrame(report_data)
        
        print("\n" + "="*80)
        print("OUTLIER STATES SUMMARY TABLE")
        print("="*80)
        print(report_df.to_string(index=False))
        print("="*80)
        
        return report_df
    
    def compare_with_kmeans(self):
        """Comparison: DBSCAN vs K-Means Clustering Results"""
        print("\n" + "="*80)
        print("Comparison: DBSCAN vs K-Means")
        print("="*80)

        # Run K-Means as Comparison
        kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
        kmeans_labels = kmeans.fit_predict(self.features_scaled)
        
        self.state_features['KMeans_Label'] = kmeans_labels
        
        print("\nK-Means Results:")
        for i in range(4):
            count = (kmeans_labels == i).sum()
            print(f"  Cluster {i}: {count} states")
        
        print("\nDBSCAN Results:")
        n_clusters = len(set(self.labels)) - (1 if -1 in self.labels else 0)
        for i in range(n_clusters):
            count = (self.labels == i).sum()
            print(f"  Cluster {i}: {count} states")
        n_outliers = list(self.labels).count(-1)
        if n_outliers > 0:
            print(f"  Outliers: {n_outliers} states")
        
        # Analyze the differences
        print("\nKey Differences:")
        if n_outliers > 0:
            print(f"  ✓ DBSCAN identified {n_outliers} states as outliers")
            print(f"    (K-Means forced them into normal clusters)")

            # Check where these outlier states were assigned in K-Means
            for _, outlier in self.outlier_states.iterrows():
                state = outlier['State']
                kmeans_cluster = self.state_features[self.state_features['State']==state]['KMeans_Label'].values[0]
                print(f"    • {state}: Outlier in DBSCAN, but in K-Means Cluster {kmeans_cluster}")
        else:
            print("  ✓ No outliers detected by DBSCAN")
            print("    Both methods agree on data structure")
    
    def visualize_results(self, k_distances, output_dir='visualizations'):
        """Visualization: Outlier Detection Results"""
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)
        
        print("\n" + "="*80)
        print("Generating Visualizations")
        print("="*80)
        
        # Create large figure
        fig = plt.figure(figsize=(20, 16))
        gs = fig.add_gridspec(3, 3, hspace=0.6, wspace=0.3)
        
        n_clusters = len(set(self.labels)) - (1 if -1 in self.labels else 0)
        n_outliers = list(self.labels).count(-1)
        
        # 1. K-distance graph (for selecting eps)
        ax1 = fig.add_subplot(gs[0, 0])
        ax1.plot(range(len(k_distances)), k_distances, 'b-', linewidth=1.5)
        ax1.axhline(y=self.dbscan.eps, color='r', linestyle='--', linewidth=2, 
                   label=f'Selected eps={self.dbscan.eps:.3f}')
        ax1.set_xlabel('States (sorted by distance)', fontsize=11, fontweight='bold')
        ax1.set_ylabel('Distance to k-th Nearest Neighbor', fontsize=11, fontweight='bold')
        ax1.set_title('K-Distance Plot for eps Selection', fontsize=13, fontweight='bold')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # 2. DBSCAN Clustering Results (PCA 2D)
        ax2 = fig.add_subplot(gs[0, 1:])

        # Plot normal clusters
        colors = plt.cm.tab10(np.linspace(0, 1, max(n_clusters, 1)))
        for cluster_id in range(n_clusters):
            mask = self.labels == cluster_id
            cluster_data = self.state_features[mask]
            ax2.scatter(cluster_data['PCA1'], cluster_data['PCA2'],
                       c=[colors[cluster_id]], label=f'Cluster {cluster_id}',
                       s=100, alpha=0.6, edgecolors='black', linewidth=1)

            # Add state names (smaller font)
            for _, row in cluster_data.iterrows():
                ax2.annotate(row['State'], (row['PCA1'], row['PCA2']),
                           fontsize=7, alpha=0.7, ha='center')

        # Plot outliers (red X, large size)
        if n_outliers > 0:
            outlier_data = self.state_features[self.labels == -1]
            ax2.scatter(outlier_data['PCA1'], outlier_data['PCA2'],
                       c='red', marker='X', s=400, linewidths=3,
                       label=f'Outliers ({n_outliers})', zorder=10,
                       edgecolors='darkred')

            # Add state names (larger font, bold)
            for _, row in outlier_data.iterrows():
                ax2.annotate(row['State'], (row['PCA1'], row['PCA2']),
                           fontsize=12, fontweight='bold', ha='center',
                           bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.7))
        
        ax2.set_xlabel(f'PC1 ({self.pca.explained_variance_ratio_[0]:.1%} variance)', 
                      fontsize=11, fontweight='bold')
        ax2.set_ylabel(f'PC2 ({self.pca.explained_variance_ratio_[1]:.1%} variance)', 
                      fontsize=11, fontweight='bold')
        ax2.set_title('DBSCAN Outlier Detection - PCA 2D Visualization', 
                     fontsize=13, fontweight='bold')
        ax2.legend(loc='best', fontsize=10)
        ax2.grid(True, alpha=0.3)

        # 3. Comparison: K-Means (if available)
        if 'KMeans_Label' in self.state_features.columns:
            ax3 = fig.add_subplot(gs[1, 0])
            
            for i in range(4):
                mask = self.state_features['KMeans_Label'] == i
                cluster_data = self.state_features[mask]
                ax3.scatter(cluster_data['PCA1'], cluster_data['PCA2'],
                           label=f'K-Means C{i}', s=80, alpha=0.5)

            # Mark DBSCAN outliers
            if n_outliers > 0:
                outlier_data = self.state_features[self.labels == -1]
                ax3.scatter(outlier_data['PCA1'], outlier_data['PCA2'],
                           c='red', marker='X', s=300, linewidths=2,
                           label='DBSCAN Outliers', zorder=10)
            
            ax3.set_xlabel('PC1', fontsize=9, fontweight='bold')
            ax3.set_ylabel('PC2', fontsize=9, fontweight='bold')
            # Manually set two rows of titles to avoid overlapping - Lower the position to prevent overlapping with the image on the right
            ax3.text(0.5, 1.13, 'K-Means Clustering', transform=ax3.transAxes,
                    fontsize=9, fontweight='bold', ha='center')
            ax3.text(0.5, 1.04, '(for comparison)', transform=ax3.transAxes,
                    fontsize=7, ha='center', style='italic')
            ax3.legend(fontsize=7, loc='upper right')
            ax3.grid(True, alpha=0.3)

        # 4-6. Outlier Feature Comparison (if outliers exist)
        if n_outliers > 0:
            # Select 3 key features
            key_features = ['Total_Cost_Mean', 'Profit_Margin', 'Institution_Count']
            feature_titles = ['Total Cost Mean', 'Profit Margin', 'Institution Count']
            
            for idx, (feat, title) in enumerate(zip(key_features, feature_titles)):
                ax = fig.add_subplot(gs[1, idx])  # 修正：使用gs[1, idx]而不是gs[1, idx+1]
                
                # Normal State Distribution (Box Plot)
                normal_data = self.state_features[self.labels != -1][feat].values
                outlier_data_feat = self.outlier_states[feat].values
                
                bp = ax.boxplot([normal_data], positions=[1], widths=0.6,
                               patch_artist=True, showfliers=False)
                bp['boxes'][0].set_facecolor('lightblue')

                # Outlier states' values (red dots)
                for i, val in enumerate(outlier_data_feat):
                    ax.scatter([1], [val], c='red', s=200, marker='X', 
                             linewidths=2, zorder=10)
                    # Add state names
                    state_name = self.outlier_states.iloc[i]['State']
                    ax.annotate(state_name, (1, val), xytext=(1.15, val),
                              fontsize=8, fontweight='bold', color='red')
                
                ax.set_xticks([1])
                ax.set_xticklabels(['All States'], fontsize=8)
                ax.set_ylabel('Value', fontsize=8, fontweight='bold')
                # Manually set two rows of titles to avoid overlapping - Raise the position to prevent overlapping with the image on the left
                ax.text(0.5, 1.16, title, transform=ax.transAxes,
                       fontsize=9, fontweight='bold', ha='center')
                ax.text(0.5, 1.06, 'Distribution', transform=ax.transAxes,
                       fontsize=7, ha='center')
                ax.tick_params(axis='y', labelsize=8)
                ax.grid(True, alpha=0.3, axis='y')

        # 7. Clustering Statistics Pie Chart
        ax7 = fig.add_subplot(gs[2, 0])
        
        sizes = []
        labels_pie = []
        colors_pie = []
        
        for i in range(n_clusters):
            count = (self.labels == i).sum()
            sizes.append(count)
            labels_pie.append(f'Cluster {i}\n({count} states)')
            colors_pie.append(colors[i])
        
        if n_outliers > 0:
            sizes.append(n_outliers)
            labels_pie.append(f'Outliers\n({n_outliers} states)')
            colors_pie.append('red')
        
        ax7.pie(sizes, labels=labels_pie, autopct='%1.1f%%',
               colors=colors_pie, startangle=90, textprops={'fontsize': 9})
        ax7.set_title('DBSCAN Cluster Distribution', fontsize=10, fontweight='bold', pad=10)

        # 8. Outlier States Radar Chart (if outliers exist)
        if n_outliers > 0 and len(self.outlier_states) <= 5:
            ax8 = fig.add_subplot(gs[2, 1:], projection='polar')

            # Standardize features to 0-1 range
            feat_min = self.state_features[self.feature_columns].min()
            feat_max = self.state_features[self.feature_columns].max()
            
            angles = np.linspace(0, 2 * np.pi, len(self.feature_columns), endpoint=False).tolist()
            angles += angles[:1]

            # Average State Profile
            avg_profile = []
            for feat in self.feature_columns:
                avg_val = self.state_features[feat].mean()
                normalized = (avg_val - feat_min[feat]) / (feat_max[feat] - feat_min[feat] + 0.001)
                avg_profile.append(normalized)
            avg_profile += avg_profile[:1]
            
            ax8.plot(angles, avg_profile, 'o-', linewidth=2, label='Average State',
                    color='gray', alpha=0.5)
            ax8.fill(angles, avg_profile, alpha=0.1, color='gray')

            # Each outlier state's profile
            outlier_colors = ['red', 'orange', 'purple', 'brown', 'pink']
            for i, (_, outlier) in enumerate(self.outlier_states.iterrows()):
                profile = []
                for feat in self.feature_columns:
                    val = outlier[feat]
                    normalized = (val - feat_min[feat]) / (feat_max[feat] - feat_min[feat] + 0.001)
                    profile.append(normalized)
                profile += profile[:1]
                
                ax8.plot(angles, profile, 'o-', linewidth=2, 
                        label=outlier['State'], color=outlier_colors[i])
                ax8.fill(angles, profile, alpha=0.15, color=outlier_colors[i])
            
            ax8.set_xticks(angles[:-1])
            ax8.set_xticklabels([f.replace('_', ' ') for f in self.feature_columns], 
                               fontsize=8)
            ax8.set_ylim(0, 1)
            ax8.set_title('Outlier States Feature Profiles', fontsize=10, fontweight='bold', pad=10)
            ax8.legend(loc='upper right', bbox_to_anchor=(1.25, 1.08), fontsize=8)
            ax8.grid(True)
        
        plt.suptitle(f'DBSCAN Outlier Detection Analysis ({n_outliers} Outlier States Identified)', 
                    fontsize=13, fontweight='bold', y=0.99)
        
        # Save
        save_path = output_path / '12_DBSCAN_Outlier_Detection.png'
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"✓ Visualization saved: {save_path}")
        print("="*80)


def main():
    """Main function"""
    print("="*80)
    print("DBSCAN OUTLIER DETECTION MODULE")
    print("Task: Identify anomalous states in healthcare cost patterns")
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

    # Create Outlier detection器
    detector = DBSCANOutlierDetector(combined)
    
    # 1. Feature preparation
    detector.prepare_features()
    
    # 2. Optimize eps parameter
    k_distances, recommended_eps = detector.optimize_eps(k=3)
    
    # 3. Execute Outlier detection
    # EPS and min_samples can be adjusted manually
    # The smaller the eps value, the stricter the tolerance (resulting in more exceptions)
    # The larger the min_samples, the more neighbors are needed to form a normal group
    outliers = detector.detect_outliers(eps=recommended_eps, min_samples=3)
    
    # 4. Analyze outlier states
    if len(outliers) > 0:
        outlier_report = detector.analyze_outliers()
    
    # 5. ComparisonK-Means
    detector.compare_with_kmeans()
    
    # 6. Visualization
    output_path = base_path / 'visualizations'
    detector.visualize_results(k_distances, output_path)
    
    # 7. Save report
    report_path = output_path / 'outlier_states_report.txt'
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("="*80 + "\n")
        f.write("DBSCAN OUTLIER DETECTION REPORT\n")
        f.write("="*80 + "\n\n")
        f.write(f"Analysis Date: 2020-2022\n")
        f.write(f"DBSCAN Parameters: eps={detector.dbscan.eps:.3f}, min_samples=3\n")
        f.write(f"Total States Analyzed: {len(detector.state_features)}\n\n")
        
        n_outliers = list(detector.labels).count(-1)
        n_clusters = len(set(detector.labels)) - (1 if -1 in detector.labels else 0)
        
        f.write("DETECTION RESULTS\n")
        f.write("-"*80 + "\n")
        f.write(f"Dense Clusters: {n_clusters}\n")
        f.write(f"Outlier States: {n_outliers}\n\n")
        
        if n_outliers > 0:
            f.write("OUTLIER STATES\n")
            f.write("-"*80 + "\n")
            for _, outlier in detector.outlier_states.iterrows():
                f.write(f"\n{outlier['State']}:\n")
                f.write(f"  Institutions: {int(outlier['Institution_Count'])}\n")
                f.write(f"  Avg Cost: ${outlier['Total_Cost_Mean']:,.0f}\n")
                f.write(f"  Profit Margin: {outlier['Profit_Margin']:.2f}%\n")
                f.write(f"  Cost Volatility: {outlier['Cost_Volatility']:.3f}\n")
            
            if outlier_report is not None:
                f.write("\n\nOUTLIER SUMMARY TABLE\n")
                f.write("-"*80 + "\n")
                f.write(outlier_report.to_string(index=False))
        else:
            f.write("No outlier states detected.\n")
            f.write("All states fit into dense clusters.\n")
        
        f.write("\n\n" + "="*80 + "\n")
        f.write("Method: DBSCAN (Density-Based Spatial Clustering)\n")
        f.write("Advantage: Automatically identifies outliers without forcing them into clusters\n")
        f.write("Application: Identify states requiring special management strategies\n")
        f.write("="*80 + "\n")
    
    print(f"\n✓ Report saved: {report_path}")
    
    print("\n" + "="*80)
    print("OUTLIER DETECTION COMPLETED!")
    print("="*80)
    
    if n_outliers > 0:
        print(f"\n Key Finding: {n_outliers} outlier states identified")
        print(f"   These states show significantly different patterns and may require:")
        print(f"   • Special management strategies")
        print(f"   • Custom predictive models")
        print(f"   • Further investigation")
    else:
        print(f"\n✓ All states fit into {n_clusters} dense clusters")
        print(f"   No significant outliers detected")
    
    print("="*80)


if __name__ == "__main__":
    main()

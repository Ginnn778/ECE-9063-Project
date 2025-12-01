# Healthcare Cost Analysis and Prediction Using Advanced Machine Learning Techniques

**ECE 9063 - Data Analytics Foundations**  
**Project Date:** 2025/12/01

---

## Contributors
**Institution:** Western University  
**Semester:** Fall 2025

**Group Members:**
- Yining Sui - 251195807
- Linshuo Zhang - 251403113
- Chenghao Li - 251485138
- Mingsen Hu - 251456310
- Jiayang Song - 251474359 

---
## Abstract

This project addresses healthcare cost prediction and anomaly detection in U.S. Home Health Agencies using 2020-2022 Medicare cost report data (30,378 records covering 55 states/territories). We implemented a comprehensive machine learning pipeline including:

- **Data Preprocessing:** 50% missing value threshold cleaning, IQR outlier detection, resulting in 15,644 high-quality records
- **Feature Engineering:** 8 derived metrics capturing costs, revenues, profitability, and operational efficiency
- **Predictive Modeling:** Linear Regression, Random Forest, and Neural Network (MLP) comparison
- **Market Segmentation:** K-Means clustering identifying 4 distinct healthcare market groups
- **Anomaly Detection:** DBSCAN identifying 4 outlier states (GU, NJ, NM, NY)

**Key Results:**
- Linear Regression achieved optimal prediction (Test RMSE: $32.3M, R²: 0.9958)
- Random Forest overfitting reduced from +49% to -59% through regularization
- Neural Network overfitting reduced from +413% to -6% through architecture simplification
- Successfully identified 4 market clusters and 4 anomalous states requiring specialized policy interventions

---

## Quick Start

### Prerequisites

- **Python:** 3.8 or higher
- **Operating System:** Windows, macOS, or Linux
- **RAM:** Minimum 4GB (8GB recommended)
- **Disk Space:** ~500MB for data and dependencies

### Installation

#### Step 1: Clone the Repository

```bash
git clone https://github.com/Ginnn778/ECE-9063-Project.git
cd ECE-9063-Project
```

#### Step 2: Install Dependencies

**Option A: Using pip (Recommended)**

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

**Option B: Using requirements.txt**

```bash
pip install -r requirements.txt
```

**Required Packages:**
- pandas >= 1.5.0
- numpy >= 1.23.0
- matplotlib >= 3.6.0
- seaborn >= 0.12.0
- scikit-learn >= 1.2.0

#### Step 3: Verify Installation

```bash
python -c "import pandas, numpy, matplotlib, seaborn, sklearn; print('All dependencies installed successfully!')"
```

---

## 📂 Project Structure

```
ECE-9063-Project/
│
├── README.md                          # This file
│
├── Home Health Agency Cost Report/    # Data directory
│   ├── 2020/
│   │   └── CostReporthha_Final_20.csv # 2020 cost report data
│   ├── 2021/
│   │   └── CostReporthha_Final_21.csv # 2021 cost report data
│   ├── 2022/
│   │   └── CostReporthha_Final_22.csv # 2022 cost report data
│   └── visualizations/                # Generated output folder
│       ├── *.png                      # 13 visualization charts
│       └── *.txt                      # 4 analysis reports
│
├── healthcare_analysis.py             # Main exploratory data analysis
├── predictive_modeling.py             # Regression models (LR, RF, NN)
├── clustering_analysis.py             # K-Means clustering implementation
├── dbscan_outlier_detection.py        # DBSCAN anomaly detection
│
├── run_all_analysis.py                # Master script (runs all analyses)
└── run_all_analysis.bat               # Windows batch file wrapper
```

---

## How to Run the Code

### Option 1: Run Complete Pipeline (Recommended)

This executes all analyses sequentially and generates all outputs.

**On Windows:**
```bash
python run_all_analysis.py
```

**Or double-click:**
```
run_all_analysis.bat
```

**Expected Runtime:** 2-5 minutes  
**Note:** *Runtime may vary depending on your computer's CPU, RAM, and system load.*  
**Expected Output:** 13 PNG visualizations + 4 TXT reports in `visualizations/` folder

---

### Option 2: Run Individual Analyses

#### A. Exploratory Data Analysis

```bash
python healthcare_analysis.py
```

**Outputs:**
- `1_Annual_Trends_Analysis.png` - Year-over-year cost trends
- `2_Cost_Structure_Analysis.png` - Cost breakdown by category
- `3_Geographic_Distribution_Analysis.png` - State-level cost distribution
- `4_Profitability_Analysis.png` - Revenue vs. cost analysis
- `5_Correlation_Analysis.png` - Feature correlation heatmap
- `6_Visit_Analysis.png` - Service volume patterns
- `7_Episodes_Analysis.png` - Episode type distribution
- `8_Institution_Type_Analysis.png` - Control type comparison
- `analysis_summary.txt` - Statistical summary report

**Runtime:** ~30-60 seconds  
**Note:** *Actual runtime may vary based on system specifications.*

---

#### B. Predictive Modeling

```bash
python predictive_modeling.py
```

**What it does:**
1. Loads and preprocesses 2020-2022 data
2. Engineers 8 features (costs, visits, profitability metrics)
3. Trains 3 models: Linear Regression, Random Forest, Neural Network
4. Evaluates on train/test split (80/20, time-based)
5. Generates comparison visualizations

**Outputs:**
- `9_Predictive_Models_Comparison.png` - 6-panel model comparison
  - Predictions vs. Actual (LR, RF, NN)
  - Residual distributions (LR, RF, NN)
- `model_comparison.txt` - Performance metrics table

**Key Metrics Reported:**
- Train/Test RMSE
- Train/Test MAE
- Train/Test R²
- Overfitting Rate

**Runtime:** ~15-30 seconds  
**Note:** *Runtime may vary depending on CPU performance and available RAM.*

---

#### C. K-Means Clustering

```bash
python clustering_analysis.py
```

**What it does:**
1. Aggregates state-level features (mean over 3 years)
2. Evaluates k=2 to k=8 using three metrics:
   - Elbow Method (WCSS)
   - Silhouette Score
   - Davies-Bouldin Index
3. Trains final model with optimal k=4
4. Assigns states to clusters and interprets characteristics

**Outputs:**
- `10_State_Clustering_Analysis.png` - Multi-panel clustering visualization
  - Elbow Method plot
  - Silhouette Score plot
  - Davies-Bouldin Index plot
  - PCA 2D cluster visualization
  - Cluster size distribution (pie chart)
  - Radar chart (cluster feature profiles)
- `11_Cluster_Feature_Comparison.png` - Feature comparison bar charts
- `clustering_report.txt` - Detailed cluster characteristics

**Identified Clusters:**
- Cluster 0 (5 states): High-Cost High-Efficiency
- Cluster 1 (26 states): Mid-Size Mature Market
- Cluster 2 (4 states): Large Population High-Competition
- Cluster 3 (20 states): Small & Profitable

**Runtime:** ~10-20 seconds  
**Note:** *Execution time varies with system resources and data loading speed.*

---

#### D. DBSCAN Anomaly Detection

```bash
python dbscan_outlier_detection.py
```

**What it does:**
1. Applies DBSCAN with eps=2.615 (optimized via k-distance plot)
2. Identifies outlier states (noise points, label=-1)
3. Compares outliers against K-Means cluster assignments
4. Analyzes root causes of anomalies

**Outputs:**
- `12_DBSCAN_Outlier_Detection.png` - 8-panel anomaly analysis
  - K-Distance plot for eps selection
  - PCA 2D with outliers highlighted (red X)
  - Box plots (Total Cost, Profit Margin, Institution Count)
  - DBSCAN cluster distribution (pie chart)
  - Outlier feature profiles (radar chart)
- `outlier_states_report.txt` - Outlier characteristics summary

**Identified Outliers:**
- GU (Guam): Island geography, extreme small scale
- NJ (New Jersey): Dense urban, high competition
- NM (New Mexico): Rural-urban hybrid, inefficient distribution
- NY (New York): Super-scale urban market

**Runtime:** ~10-20 seconds  
**Note:** *Performance depends on computational resources available.*

---

## Understanding the Outputs

### Visualization Files

All PNG files are saved to: `Home Health Agency Cost Report/visualizations/`

| File | Description |
|------|-------------|
| `1_Annual_Trends_Analysis.png` | Yearly cost trends (2020-2022) |
| `2_Cost_Structure_Analysis.png` | Cost breakdown by service type |
| `3_Geographic_Distribution_Analysis.png` | State-level cost heatmap |
| `4_Profitability_Analysis.png` | Revenue vs. cost scatter plots |
| `5_Correlation_Analysis.png` | Feature correlation matrix |
| `6_Visit_Analysis.png` | Service volume distributions |
| `7_Episodes_Analysis.png` | Episode type analysis |
| `8_Institution_Type_Analysis.png` | Control type comparisons |
| `9_Predictive_Models_Comparison.png` | Model performance comparison |
| `10_State_Clustering_Analysis.png` | K-Means clustering results |
| `11_Cluster_Feature_Comparison.png` | Cluster feature profiles |
| `12_DBSCAN_Outlier_Detection.png` | Anomaly detection results |

### Text Report Files

| File | Content |
|------|---------|
| `analysis_summary.txt` | EDA statistics summary |
| `model_comparison.txt` | Regression model metrics |
| `clustering_report.txt` | Cluster characteristics |
| `outlier_states_report.txt` | Outlier analysis details |

---

## Reproducibility Guide

### Expected Results

Running the complete pipeline should produce:

**1. Data Cleaning:**
- Original records: 30,378
- After cleaning: 15,644 (51.5% retention)
- Missing value threshold: 50%
- Outlier removal: IQR method with multiplier=3.0

**2. Predictive Modeling:**

| Model | Test RMSE | Test R² |
|-------|-----------|---------|
| Linear Regression | $32.32M | 0.9958 |
| Random Forest | $52.85M | 0.9887 |
| Neural Network | $106.52M | 0.9543 |

**3. Clustering:**
- Optimal k: 4 (converged via 3 metrics)
- Silhouette Score: 0.267
- Davies-Bouldin Index: 0.964

**4. Anomaly Detection:**
- Outliers: 4 states (7.3%)
- eps: 2.615
- min_samples: 3

### Verification Steps

1. **Check output folder exists:**
   ```bash
   ls "Home Health Agency Cost Report/visualizations/"
   ```
   Should show 13 PNG files + 4 TXT files

2. **Verify model metrics in console output:**
   Look for lines like:
   ```
   Linear Regression - Test RMSE: $32,318,779
   Linear Regression - Test R²: 0.9958
   ```

3. **Inspect clustering report:**
   ```bash
   cat "Home Health Agency Cost Report/visualizations/clustering_report.txt"
   ```
   Should show 4 clusters with state assignments

4. **Check outlier identification:**
   ```bash
   cat "Home Health Agency Cost Report/visualizations/outlier_states_report.txt"
   ```
   Should list: GU, NJ, NM, NY

---

## Troubleshooting

### Common Issues

**Issue 1: ModuleNotFoundError**

```
ModuleNotFoundError: No module named 'pandas'
```

**Solution:**
```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

---

**Issue 2: File Not Found Error**

```
FileNotFoundError: [Errno 2] No such file or directory: 'Home Health Agency Cost Report/2020/...'
```

**Solution:**
- Ensure you're running scripts from the project root directory
- Verify data files exist in correct folders:
  ```bash
  ls "Home Health Agency Cost Report/2020/"
  ls "Home Health Agency Cost Report/2021/"
  ls "Home Health Agency Cost Report/2022/"
  ```

---

**Issue 3: Memory Error**

```
MemoryError: Unable to allocate array
```

**Solution:**
- Close other applications to free RAM
- Reduce dataset size by modifying cleaning threshold in scripts
- Use a machine with more RAM (8GB+ recommended)

---

**Issue 4: Matplotlib Backend Error**

```
RuntimeError: Invalid DISPLAY variable
```

**Solution:**
Add to top of Python scripts:
```python
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
```

---

**Issue 5: Unicode Errors (Windows)**

```
UnicodeDecodeError: 'charmap' codec can't decode byte
```

**Solution:**
Modify file reading in scripts:
```python
pd.read_csv('file.csv', encoding='utf-8', low_memory=False)
```

---

## Code Structure Details

### Module Breakdown

#### `healthcare_analysis.py`
- **Purpose:** Exploratory Data Analysis (EDA)
- **Architecture:** Object-oriented design using `HealthcareAnalysis` class
- **Key Methods:**
  - `__init__(base_path)`: Initializes analysis with data directory path
  - `load_data()`: Loads 2020-2022 CSV files and combines them with year labels
  - `clean_data()`: 50% missing value threshold + IQR outlier removal (multiplier=3.0)
  - `basic_statistics()`: Generates summary statistics for cleaned data
  - `cost_analysis()`: Analyzes total cost trends across years
  - `visit_analysis()`: Examines Medicare visit patterns and distributions
  - `geographic_analysis()`: State-level cost distribution analysis
  - `profitability_analysis()`: Revenue vs. cost relationship analysis
  - `correlation_analysis()`: Creates feature correlation heatmap
  - `episode_analysis()`: Analyzes episode types and visit patterns
  - `visualize_all(output_dir)`: Generates all 8 EDA visualizations
  - `_plot_yearly_trends()`: Creates annual trend charts (internal method)
  - `_plot_cost_structure()`: Creates cost structure breakdown (internal method)
  - `_plot_geographic_distribution()`: Creates state distribution map (internal method)
  - `_plot_profitability()`: Creates profitability scatter plots (internal method)
  - `_plot_correlation_heatmap()`: Creates correlation matrix (internal method)
  - `_plot_visit_analysis()`: Creates visit pattern charts (internal method)
  - `_plot_episodes_analysis()`: Creates episode analysis charts (internal method)
  - `_plot_control_type_distribution()`: Creates institution type charts (internal method)
  - `generate_summary_report(output_path)`: Writes text summary to file
- **Lines of Code:** ~1,385

#### `predictive_modeling.py`
- **Purpose:** Regression models for healthcare cost prediction
- **Architecture:** `TimeSeriesPredictor` class for model training and evaluation
- **Key Methods:**
  - `__init__(data)`: Initializes predictor with combined 3-year data
  - `prepare_data()`: Aggregates state-yearly data and engineers 8 features
  - `train_models()`: Trains all 3 models (LR, RF, NN) with optimized hyperparameters
  - `compare_models()`: Compares model performance using RMSE, MAE, R², overfitting rate
  - `visualize_results(output_dir)`: Generates 6-panel model comparison visualization
  - `train_models_for_custom_target(df, feature_cols, target_col)`: Standalone utility function
- **Models:**
  - Linear Regression (default scikit-learn parameters)
  - Random Forest (n_estimators=50, max_depth=5, min_samples_split=10)
  - Neural Network (architecture: 8→32→16→1, alpha=0.01, early_stopping=True)
- **Lines of Code:** ~538

#### `clustering_analysis.py`
- **Purpose:** K-Means market segmentation at state level
- **Architecture:** `StateClusteringAnalysis` class for clustering workflow
- **Key Methods:**
  - `__init__(data)`: Initializes clustering analyzer with combined data
  - `prepare_features()`: Aggregates state-level features (3-year average, 8 features)
  - `find_optimal_clusters(max_k=10)`: Evaluates k=2 to k=10 using 3 metrics (Elbow, Silhouette, DB)
  - `perform_clustering(n_clusters=4)`: Trains K-Means model with specified k
  - `analyze_clusters()`: Interprets cluster characteristics and assigns descriptive labels
  - `generate_cluster_summary()`: Creates detailed text summary of each cluster
  - `visualize_results(optimal_k_info, output_dir)`: Generates multi-panel clustering visualizations
  - `_create_feature_comparison_chart(output_path)`: Creates feature comparison bar charts (internal method)
- **Hyperparameters:**
  - n_clusters=4 (optimized via 3-metric convergence)
  - init='k-means++'
  - n_init=10
  - random_state=42
- **Lines of Code:** ~543

#### `dbscan_outlier_detection.py`
- **Purpose:** Density-based anomaly detection for outlier states
- **Architecture:** `DBSCANOutlierDetector` class for outlier identification
- **Key Methods:**
  - `__init__(data)`: Initializes outlier detector with combined data
  - `prepare_features()`: Prepares 8 state-level features (consistent with clustering)
  - `optimize_eps(k=4)`: Calculates k-distance plot to find optimal eps parameter
  - `detect_outliers(eps=None, min_samples=3)`: Applies DBSCAN and identifies noise points (label=-1)
  - `analyze_outliers()`: Performs root cause analysis of identified outlier states
  - `generate_outlier_report()`: Creates detailed text report of outlier characteristics
  - `compare_with_kmeans()`: Compares DBSCAN outliers vs. K-Means cluster assignments
  - `visualize_results(k_distances, output_dir)`: Generates 8-panel outlier detection visualization
- **Hyperparameters:**
  - eps=2.615 (optimized via k-distance plot)
  - `main()`: Execution entry point
- **Hyperparameters:**
  - eps=2.615 (optimized via k-distance plot)
  - min_samples=3
  - metric='euclidean'
- **Lines of Code:** ~700

#### `run_all_analysis.py`
- **Purpose:** Master orchestration script
- **Execution Flow:**
  1. Check dependencies
  2. Run healthcare_analysis.py
  3. Run predictive_modeling.py
  4. Run clustering_analysis.py
  5. Run dbscan_outlier_detection.py
  6. Print completion summary
- **Lines of Code:** ~150

---

## 🎓 Key Technical Details

### Data Preprocessing Pipeline

```
Raw Data (30,378 records)
    ↓
Step 1: Missing Value Filtering (>50% → remove)
    → 17,411 records retained
    ↓
Step 2: Duplicate Removal
    → 17,304 records retained
    ↓
Step 3: IQR Outlier Detection (multiplier=3.0)
    → Applied to: Total Cost, Medicare Visits, Net Revenue, Episodes
    → 15,644 records retained
    ↓
Step 4: Mean Imputation (remaining missing values)
    → 0% missing values achieved
    ↓
Final Dataset: 15,644 records (51.5% retention)
```

### Feature Engineering

8 engineered features per state (aggregated over 3 years):

1. **Total_Cost_Mean** - Average annual total cost
2. **Medicare_Visits_Mean** - Average Medicare visit volume
3. **Institution_Count** - Number of healthcare institutions
4. **Cost_Per_Visit** - Total_Cost / Medicare_Visits
5. **Cost_Per_Institution** - Total_Cost / Institution_Count
6. **Profit_Margin** - (Net_Income / Net_Revenue) × 100
7. **Avg_Episodes_Per_Inst** - Total_Episodes / Institution_Count
8. **Cost_Volatility** - Std(Cost_2020:2022) / Mean(Cost)

### Model Architectures

**Neural Network (MLP) Details:**
```
Input Layer: 8 features
    ↓
Hidden Layer 1: 32 neurons, ReLU activation
    ↓
Hidden Layer 2: 16 neurons, ReLU activation
    ↓
Output Layer: 1 neuron, Linear activation

Regularization:
- L2 penalty: alpha=0.01 (10x stronger than default)
- Early stopping: patience=30
- Adaptive learning rate
- Validation split: 20%
```

**Random Forest Details:**
```
Hyperparameters (optimized to reduce overfitting):
- n_estimators: 50 (reduced from 100)
- max_depth: 5 (reduced from 8)
- min_samples_split: 10 (increased from 5)
- min_samples_leaf: 5 (increased from 2)
- max_features: 'sqrt' (feature randomization)
- bootstrap: True
- oob_score: True (out-of-bag validation)
```

---

## References

### Data Source
Centers for Medicare & Medicaid Services (CMS). (2024). Home Health Agency Cost Report Data (2020-2022). U.S. Department of Health and Human Services. https://catalog.data.gov/dataset/home-health-agency-cost-report-927af

### Related Work (2024-2025)
- Ashfaq, M. T., et al. (2025). Scalable hybrid deep models for individual pharmacy cost prediction. *IEEE Access*, 13, 31912-31935.
- Khan, M. M., & Alkhathami, M. (2024). Anomaly detection in IoT-based healthcare. *Scientific Reports*, 14, 5872.
- Sharma, D., et al. (2024). Advanced clustering and predictive modeling using AI/ML algorithms in smart healthcare. *Proc. I3CEET*, 719-724.

---

## License

This project is for educational purposes as part of ECE 9063 coursework. Data source: CMS public use files.

---

## Contact

For questions or issues, please open a GitHub issue or contact the project maintainer.

---

## Checklist for Reviewers

- [ ] Dependencies installed successfully
- [ ] `run_all_analysis.py` executes without errors
- [ ] 13 PNG visualizations generated in `visualizations/` folder
- [ ] 4 TXT reports generated in `visualizations/` folder
- [ ] Model metrics match expected results (LR: R²=0.9958)
- [ ] Clustering identifies k=4 with 4 distinct clusters
- [ ] DBSCAN identifies 4 outliers: GU, NJ, NM, NY
- [ ] All charts render correctly
- [ ] Execution completes within 5 minutes

**If all boxes checked: Reproducibility Verified!**

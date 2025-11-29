# ECE 9063 Project Report - Table of Contents
# Healthcare Cost Analysis and Prediction Using Advanced Machine Learning Techniques

---

## TABLE OF CONTENTS

### ABSTRACT (~150 words)

### 1. INTRODUCTION (2-3 pages)
- 1.1 Context and Motivation
- 1.2 Problem Definition
- 1.3 Importance and Relevance
- 1.4 Approach Overview
- 1.5 Report Structure

### 2. BACKGROUND AND RELATED WORK (3-4 pages)
- **2.1 Background**
  - 2.1.1 Linear Regression
  - 2.1.2 Random Forest
  - 2.1.3 Neural Networks (MLP) - Advanced Technique
  - 2.1.4 K-Means Clustering
  - 2.1.5 DBSCAN
  - 2.1.6 Evaluation Metrics
- **2.2 Related Work (MANDATORY - 3-5 papers from 2024-2025)**
  - 2.2.1 Paper 1: Healthcare Cost Prediction
  - 2.2.2 Paper 2: Clustering in Healthcare
  - 2.2.3 Paper 3: Anomaly Detection
  - 2.2.4 Paper 4-5: Additional Recent Work

### 3. METHODOLOGY (5-6 pages) - CORE SECTION
- **3.1 Data Description & Preprocessing**
  - 3.1.1 Dataset Overview
  - 3.1.2 Data Cleaning Process
    - Step 1: Missing Value Handling (50% Threshold)
    - Step 2: Duplicate Removal
    - Step 3: Outlier Detection (IQR Method)
    - Step 4: Missing Values Imputation
  - 3.1.3 Data Splitting Strategy
- **3.2 Feature Engineering**
  - 3.2.1 Feature Selection (8 Core Features)
  - 3.2.2 Feature Justification
  - 3.2.3 Feature Scaling
- **3.3 Models & Techniques**
  - 3.3.1 Baseline Model: Linear Regression
  - 3.3.2 Ensemble Model: Random Forest
  - 3.3.3 Advanced Technique: Neural Network (MLP)
  - 3.3.4 K-Means Clustering
  - 3.3.5 DBSCAN Anomaly Detection
- **3.4 Validation & Evaluation**
  - 3.4.1 Validation Strategy
  - 3.4.2 Evaluation Metrics Definition

### 4. RESULTS & ANALYSIS (4-5 pages) - KEY SECTION
- **4.1 Cost Prediction Results**
  - 4.1.1 Model Performance Comparison
  - 4.1.2 In-Depth Analysis
  - 4.1.3 Feature Importance
  - 4.1.4 Overfitting Mitigation Results
- **4.2 Clustering Results**
  - 4.2.1 Optimal Cluster Selection (k=4)
  - 4.2.2 Cluster Characteristics
    - Cluster 0: High-Cost High-Efficiency States (5 states)
    - Cluster 1: Mid-Size Mature Market (26 states)
    - Cluster 2: Large Population High-Competition (4 states)
    - Cluster 3: Small & Profitable (20 states)
  - 4.2.3 Business Insights
- **4.3 Anomaly Detection Results**
  - 4.3.1 Identified Outliers (GU, NJ, NM, NY)
  - 4.3.2 DBSCAN vs K-Means Comparison
  - 4.3.3 Root Cause Analysis
- **4.4 Visualization Summary**

### 5. CONCLUSIONS (1.5-2 pages)
- 5.1 Summary of Approach and Results
- 5.2 Most Significant Findings
- 5.3 Limitations
- 5.4 Future Work

### 6. REFERENCES (1-2 pages)
- 6.1 Academic Papers (2024-2025)
- 6.2 Technical Documentation
- 6.3 Books

### 7. APPENDIX (Optional - not counted in page limit)
- Appendix A: Additional Visualizations
- Appendix B: Code Snippets
- Appendix C: Hyperparameter Tuning Details
- Appendix D: Statistical Tests

---

## GRADING BREAKDOWN (80 points for written report)

- **Abstract + Introduction + Conclusions + References:** 12 points (12%)
- **Background and Related Work:** 12 points (12%)
- **Methodology:** 20 points (20%) [CORE SECTION]
- **Results & Analysis:** 20 points (20%) [KEY SECTION]
- **Code & Reproducibility:** 16 points (16%)

**Total Pages:** 17-23 pages (excluding appendix)

---

## KEY REQUIREMENTS CHECKLIST

- [x] Data Preprocessing (Section 3.1)
- [x] Feature Engineering (Section 3.2)
- [x] Advanced Technique: Neural Networks (Section 3.3.3)
- [x] Model Evaluation (Section 3.4)
- [x] Comparative Analysis (Section 4.1)
- [x] Related Work: 3-5 papers from 2024-2025 (Section 2.2)

---

## PROJECT SUMMARY

**Dataset:** CMS Home Health Agency Cost Reports (2020-2022)
- Original Records: 30,378
- Final Records (after 50% missing threshold): 15,644
- Data Retention Rate: 51.5%
- Features: 8 core engineered features
- States/Territories: 55

**Models Implemented:**
1. Linear Regression (Baseline) - Test RMSE: $32.3M, R²: 0.9958
2. Random Forest (Ensemble) - Test RMSE: $52.9M, R²: 0.9887
3. Neural Network MLP (Advanced) - Test RMSE: $106.5M, R²: 0.9543
4. K-Means Clustering - 4 market groups identified
5. DBSCAN Anomaly Detection - 4 outlier states identified

**Key Findings:**
- Linear Regression outperformed complex models due to linear data patterns and small sample size
- Random Forest overfitting reduced from +49% to -59% through regularization
- Neural Network overfitting reduced from +413% to -6% through architecture simplification
- Identified 4 distinct healthcare market clusters
- Detected 4 anomalous states: GU, NJ, NM, NY

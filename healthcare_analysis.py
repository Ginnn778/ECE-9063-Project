"""
Home Health Agency Cost Report Data Analysis
Complex Data Analysis and Visualization
"""

import sys
import os

# First check and install necessary packages
try:
    import pandas as pd
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')  # Use non-interactive backend
    import matplotlib.pyplot as plt
    import seaborn as sns
    from pathlib import Path
    import warnings
    warnings.filterwarnings('ignore')

    from predictive_modeling import train_models_for_custom_target
    from predictive_modeling import TimeSeriesPredictor
    
    # Set English font
    plt.rcParams['font.family'] = 'Arial'
    plt.rcParams['axes.unicode_minus'] = False
    
    # Set style
    sns.set_style("whitegrid")
    sns.set_palette("husl")
    
except ImportError as e:
    print(f"Missing required library: {e}")
    print("Installing dependencies...")
    os.system("pip install pandas numpy matplotlib seaborn -q")
    print("Please re-run the script")
    sys.exit(1)

class HealthcareAnalysis:
    """Healthcare Data Analysis Class"""
    
    def __init__(self, base_path):
        self.base_path = Path(base_path)
        self.data_2020 = None
        self.data_2021 = None
        self.data_2022 = None
        self.combined_data = None
        
    def load_data(self):
        """Load three years of data"""
        print("Loading data...")
        
        self.data_2020 = pd.read_csv(self.base_path / '2020' / 'CostReporthha_Final_20.csv', low_memory=False)
        self.data_2021 = pd.read_csv(self.base_path / '2021' / 'CostReporthha_Final_21.csv', low_memory=False)
        self.data_2022 = pd.read_csv(self.base_path / '2022' / 'CostReporthha_Final_22.csv', low_memory=False)
        
        # Add year identifier
        self.data_2020['Year'] = 2020
        self.data_2021['Year'] = 2021
        self.data_2022['Year'] = 2022
        
        # Combine data
        self.combined_data = pd.concat([self.data_2020, self.data_2021, self.data_2022], ignore_index=True)
        
        print(f"2020 data: {len(self.data_2020)} records")
        print(f"2021 data: {len(self.data_2021)} records")
        print(f"2022 data: {len(self.data_2022)} records")
        print(f"Total: {len(self.combined_data)} records")
        
        return self.combined_data
    
    def clean_data(self):
        """Clean data by removing rows with too many missing values and imputing remaining gaps"""
        print("\n" + "="*80)
        print("Data Cleaning Process")
        print("="*80)
        
        original_rows = len(self.combined_data)
        print(f"Original records: {original_rows:,}")
        
        # ===== Data Quality Assessment - Before Cleaning =====
        print("\n" + "-"*80)
        print("DATA QUALITY METRICS - BEFORE CLEANING")
        print("-"*80)
        
        # Calculate quality metrics before cleaning
        total_columns = len(self.combined_data.columns)
        total_cells = original_rows * total_columns
        
        # 1. Overall missing rate
        total_missing_before = self.combined_data.isnull().sum().sum()
        missing_rate_before = (total_missing_before / total_cells) * 100
        
        # 2. Data completeness（Non-missing rate）
        completeness_before = 100 - missing_rate_before
        
        # 3. Average missing rate per column
        column_missing_before = self.combined_data.isnull().mean() * 100
        avg_column_missing_before = column_missing_before.mean()
        
        # 4. Number of completely empty rows
        completely_empty_rows_before = (self.combined_data.isnull().sum(axis=1) == total_columns).sum()
        
        # 5. Missing values in key columns
        key_columns = ['Total Cost', 'Total, Medicare Title XVIII Visits', 
                      'Net Income or Loss for the period (line 18 plus line 32)', 'State Code']
        key_columns_available = [col for col in key_columns if col in self.combined_data.columns]
        key_missing_before = self.combined_data[key_columns_available].isnull().sum().sum() if key_columns_available else 0
        key_total_cells = len(self.combined_data) * len(key_columns_available)
        key_missing_rate_before = (key_missing_before / key_total_cells * 100) if key_total_cells > 0 else 0
        
        print(f"Total Records: {original_rows:,}")
        print(f"Total Columns: {total_columns}")
        print(f"Total Cells: {total_cells:,}")
        print(f"\n1. Overall Missing Rate: {missing_rate_before:.2f}%")
        print(f"2. Data Completeness: {completeness_before:.2f}%")
        print(f"3. Average Column Missing Rate: {avg_column_missing_before:.2f}%")
        print(f"4. Completely Empty Rows: {completely_empty_rows_before:,}")
        print(f"5. Key Columns Missing Rate: {key_missing_rate_before:.2f}%")
        
        # 1. Calculate missing value percentage for each row
        missing_per_row = self.combined_data.isnull().sum(axis=1)
        missing_percentage = (missing_per_row / total_columns) * 100
        
        print(f"\nMissing Value Distribution by Row:")
        print(f"  Rows with 0-25% missing: {(missing_percentage <= 25).sum():,}")
        print(f"  Rows with 25-50% missing: {((missing_percentage > 25) & (missing_percentage <= 50)).sum():,}")
        print(f"  Rows with 50-75% missing: {((missing_percentage > 50) & (missing_percentage <= 75)).sum():,}")
        print(f"  Rows with 75-100% missing: {(missing_percentage > 75).sum():,}")
        
        # 2. Remove rows with more than 50% missing values
        threshold = 50  # Remove rows with more than 50% missing values
        rows_to_remove = missing_percentage > threshold
        
        if rows_to_remove.any():
            print(f"\n✓ Removing {rows_to_remove.sum():,} rows with more than {threshold}% missing values")
            self.combined_data = self.combined_data[~rows_to_remove].copy()
        
        # 3. Remove duplicate records based on Provider CCN and Year
        duplicates = self.combined_data.duplicated(subset=['Provider CCN', 'Year'], keep='first')
        if duplicates.any():
            print(f"✓ Removing {duplicates.sum():,} duplicate records")
            self.combined_data = self.combined_data[~duplicates].copy()
        
        # 4. Remove rows where critical columns are missing
        critical_columns = ['Provider CCN', 'State Code']
        available_critical_columns = [col for col in critical_columns if col in self.combined_data.columns]
        
        if available_critical_columns:
            rows_with_missing_critical = self.combined_data[available_critical_columns].isnull().any(axis=1)
            if rows_with_missing_critical.any():
                print(f"✓ Removing {rows_with_missing_critical.sum():,} rows with missing critical information")
                self.combined_data = self.combined_data[~rows_with_missing_critical].copy()
        
        # 5. Clean numeric columns - remove negative values for cost/revenue columns
        numeric_columns_to_check = [
            'Total Cost',
            'Total Charges',
            'Total, Medicare Title XVIII Visits',
            'Total Episodes-Total Visits'
        ]
        
        negative_values_count = 0
        for col in numeric_columns_to_check:
            if col in self.combined_data.columns:
                # Convert to numeric, coercing errors to NaN
                self.combined_data[col] = pd.to_numeric(self.combined_data[col], errors='coerce')
                # Count negative values
                negative_mask = self.combined_data[col] < 0
                if negative_mask.any():
                    negative_values_count += negative_mask.sum()
                    # Set negative values to NaN (or you could remove the entire row)
                    self.combined_data.loc[negative_mask, col] = np.nan
        
        if negative_values_count > 0:
            print(f"✓ Cleaned {negative_values_count:,} negative values in numeric columns")
        
        # 6. Remove rows where all important financial metrics are missing
        important_metrics = [
            'Total Cost',
            'Total Charges',
            'Net Patient Revenues (line 1 minus line 2) Total',
            'Total, Medicare Title XVIII Visits'
        ]
        
        available_metrics = [col for col in important_metrics if col in self.combined_data.columns]
        if available_metrics:
            all_metrics_missing = self.combined_data[available_metrics].isnull().all(axis=1)
            if all_metrics_missing.any():
                print(f"✓ Removing {all_metrics_missing.sum():,} rows with all financial metrics missing")
                self.combined_data = self.combined_data[~all_metrics_missing].copy()
        
        # 7. Clean State Code - ensure it's 2 characters
        if 'State Code' in self.combined_data.columns:
            self.combined_data['State Code'] = self.combined_data['State Code'].astype(str).str.strip()
            invalid_states = ~self.combined_data['State Code'].str.match(r'^[A-Z]{2}$', na=False)
            if invalid_states.any():
                print(f"✓ Removing {invalid_states.sum():,} rows with invalid state codes")
                self.combined_data = self.combined_data[~invalid_states].copy()
        
        # 8. Outlier Detection and Treatment using IQR method (Loose - 3.0 multiplier)
        print(f"\n✓ Detecting and handling outliers using IQR method (multiplier=3.0)...")
        
        # Key columns for outlier detection
        outlier_columns = [
            'Total Cost',
            'Total Charges',
            'Total, Medicare Title XVIII Visits',
            'Net Patient Revenues (line 1 minus line 2) Total',
            'Total Episodes-Total Visits'
        ]
        
        outlier_columns_available = [col for col in outlier_columns if col in self.combined_data.columns]
        total_outliers_removed = 0
        
        outlier_details = []
        
        for col in outlier_columns_available:
            col_data = self.combined_data[col].dropna()
            
            if len(col_data) == 0:
                continue
            
            # Calculate IQR
            Q1 = col_data.quantile(0.25)
            Q3 = col_data.quantile(0.75)
            IQR = Q3 - Q1
            
            # Define bounds with loose multiplier (3.0)
            lower_bound = Q1 - 3.0 * IQR
            upper_bound = Q3 + 3.0 * IQR
            
            # Identify outliers
            outliers_mask = (self.combined_data[col] < lower_bound) | (self.combined_data[col] > upper_bound)
            outlier_count = outliers_mask.sum()
            
            if outlier_count > 0:
                outlier_details.append({
                    'column': col,
                    'count': outlier_count,
                    'percentage': (outlier_count / len(self.combined_data)) * 100,
                    'lower_bound': lower_bound,
                    'upper_bound': upper_bound,
                    'Q1': Q1,
                    'Q3': Q3
                })
                
                # Remove outliers
                self.combined_data = self.combined_data[~outliers_mask].copy()
                total_outliers_removed += outlier_count
        
        if outlier_details:
            print(f"  Outlier detection results:")
            for detail in outlier_details:
                print(f"    • {detail['column']}: {detail['count']:,} outliers removed ({detail['percentage']:.2f}%)")
                print(f"      Range: [{detail['lower_bound']:,.0f}, {detail['upper_bound']:,.0f}]")
            print(f"  Total outlier rows affected: {total_outliers_removed:,}")
        else:
            print(f"  No extreme outliers detected")
        
        # 9. Fill remaining missing values with mean for numeric columns
        print(f"\n✓ Filling remaining missing values with column means...")
        numeric_columns = self.combined_data.select_dtypes(include=[np.number]).columns
        filled_count = 0
        
        for col in numeric_columns:
            missing_count = self.combined_data[col].isnull().sum()
            if missing_count > 0:
                # Fill with mean
                col_mean = self.combined_data[col].mean()
                self.combined_data[col].fillna(col_mean, inplace=True)
                filled_count += missing_count
        
        print(f"  Total values filled: {filled_count:,}")
        
        # 10. Reset index
        self.combined_data.reset_index(drop=True, inplace=True)
        
        # ===== Data Quality Assessment - After Cleaning =====
        print("\n" + "-"*80)
        print("DATA QUALITY METRICS - AFTER CLEANING")
        print("-"*80)
        
        final_rows = len(self.combined_data)
        final_columns = len(self.combined_data.columns)
        final_total_cells = final_rows * final_columns
        
        # 1. Overall missing rate
        total_missing_after = self.combined_data.isnull().sum().sum()
        missing_rate_after = (total_missing_after / final_total_cells) * 100
        
        # 2. Data completeness
        completeness_after = 100 - missing_rate_after
        
        # 3. Average missing rate per column
        column_missing_after = self.combined_data.isnull().mean() * 100
        avg_column_missing_after = column_missing_after.mean()
        
        # 4. Number of completely empty rows
        completely_empty_rows_after = (self.combined_data.isnull().sum(axis=1) == final_columns).sum()
        
        # 5. Missing values in key columns
        key_missing_after = self.combined_data[key_columns_available].isnull().sum().sum() if key_columns_available else 0
        key_total_cells_after = len(self.combined_data) * len(key_columns_available)
        key_missing_rate_after = (key_missing_after / key_total_cells_after * 100) if key_total_cells_after > 0 else 0
        
        print(f"Total Records: {final_rows:,}")
        print(f"Total Columns: {final_columns}")
        print(f"Total Cells: {final_total_cells:,}")
        print(f"\n1. Overall Missing Rate: {missing_rate_after:.2f}%")
        print(f"2. Data Completeness: {completeness_after:.2f}%")
        print(f"3. Average Column Missing Rate: {avg_column_missing_after:.2f}%")
        print(f"4. Completely Empty Rows: {completely_empty_rows_after:,}")
        print(f"5. Key Columns Missing Rate: {key_missing_rate_after:.2f}%")
        
        # ===== Cleaning Effect Comparison =====
        print("\n" + "="*80)
        print("DATA CLEANING IMPROVEMENT SUMMARY")
        print("="*80)
        
        removed_rows = original_rows - final_rows
        removal_percentage = (removed_rows / original_rows) * 100
        
        # Calculate improvement
        missing_rate_improvement = missing_rate_before - missing_rate_after
        completeness_improvement = completeness_after - completeness_before
        key_missing_improvement = key_missing_rate_before - key_missing_rate_after
        
        print(f"\n Record Changes:")
        print(f"  Original: {original_rows:,} records")
        print(f"  Final: {final_rows:,} records")
        print(f"  Removed: {removed_rows:,} records ({removal_percentage:.2f}%)")
        print(f"  Retention Rate: {(final_rows/original_rows)*100:.2f}%")
        
        print(f"\n Quality Improvements:")
        print(f"  Missing Rate: {missing_rate_before:.2f}% → {missing_rate_after:.2f}% (improved {missing_rate_improvement:.2f}%)")
        print(f"  Data Completeness: {completeness_before:.2f}% → {completeness_after:.2f}% (improved {completeness_improvement:.2f}%)")
        print(f"  Avg Column Missing: {avg_column_missing_before:.2f}% → {avg_column_missing_after:.2f}% (improved {avg_column_missing_before - avg_column_missing_after:.2f}%)")
        print(f"  Empty Rows: {completely_empty_rows_before:,} → {completely_empty_rows_after:,}")
        print(f"  Key Columns Missing: {key_missing_rate_before:.2f}% → {key_missing_rate_after:.2f}% (improved {key_missing_improvement:.2f}%)")
        
        # Quality rating
        if completeness_after >= 95:
            quality_grade = "A+ (Excellent)"
        elif completeness_after >= 90:
            quality_grade = "A (Very Good)"
        elif completeness_after >= 85:
            quality_grade = "B+ (Good)"
        elif completeness_after >= 80:
            quality_grade = "B (Acceptable)"
        else:
            quality_grade = "C (Needs Improvement)"
        
        # print(f"\n🏆 Final Data Quality Grade: {quality_grade}")
        print("="*80)
        
        return self.combined_data
    
    def basic_statistics(self):
        """Basic Statistical Analysis"""
        print("\n" + "="*80)
        print("Basic Statistical Analysis")
        print("="*80)
        
        # Statistics by year
        year_stats = self.combined_data.groupby('Year').agg({
            'Provider CCN': 'count',
            'Total Cost': ['sum', 'mean', 'median'],
            'Total, Medicare Title XVIII Visits': ['sum', 'mean'],
            'Net Income or Loss for the period (line 18 plus line 32)': ['sum', 'mean']
        })
        
        print("\nAnnual Overview:")
        print(year_stats)
        
        # Statistics by state
        state_stats = self.combined_data.groupby('State Code')['Provider CCN'].count().sort_values(ascending=False).head(10)
        print("\nTOP10 States by Number of Institutions:")
        print(state_stats)
        
        # Statistics by control type
        control_stats = self.combined_data.groupby('Type of Control')['Provider CCN'].count().sort_values(ascending=False)
        print("\nDistribution by Control Type:")
        print(control_stats)
        
        return year_stats, state_stats, control_stats
    
    def cost_analysis(self):
        """Cost Analysis"""
        print("\n" + "="*80)
        print("Cost Structure Analysis")
        print("="*80)
        
        # Select valid data
        cost_data = self.combined_data[self.combined_data['Total Cost'] > 0].copy()
        
        # Calculate cost components
        cost_components = {
            'Nursing Care (RN)': 'Skilled Nursing Care-RN, Cost',
            'Physical Therapy': 'Physical Therapy, Cost',
            'Occupational Therapy': 'Occupational Therapy, Cost',
            'Speech Therapy': 'Speech-Language-Path, Cost',
            'Medical Social Service': 'Medical Social Service, Cost',
            'Home Health Aide': 'Home Health Aide, Cost'
        }
        
        # Calculate average cost composition
        avg_costs = {}
        for name, col in cost_components.items():
            if col in cost_data.columns:
                avg_costs[name] = cost_data[col].mean()
        
        print("\nAverage Cost by Service Type:")
        for name, value in sorted(avg_costs.items(), key=lambda x: x[1], reverse=True):
            print(f"{name}: ${value:,.2f}")
        
        # Analyze cost trend by year
        yearly_costs = cost_data.groupby('Year')[list(cost_components.values())].mean()
        
        return cost_data, avg_costs, yearly_costs
    
    def visit_analysis(self):
        """Visit Volume Analysis"""
        print("\n" + "="*80)
        print("Visit Volume Analysis")
        print("="*80)
        
        # Medicare visit volume analysis
        visit_data = self.combined_data[self.combined_data['Total, Medicare Title XVIII Visits'] > 0].copy()
        
        # Statistics by year
        yearly_visits = visit_data.groupby('Year').agg({
            'Total, Medicare Title XVIII Visits': ['sum', 'mean', 'median'],
            'Total, Medicaid Title XIX Visits': ['sum', 'mean'],
            'Total, Other Visits': ['sum', 'mean']
        })
        
        print("\nAnnual Visit Volume Statistics:")
        print(yearly_visits)
        
        # Relationship between visits and costs
        visit_data['Cost_Per_Visit'] = visit_data['Total Cost'] / visit_data['Total, Medicare Title XVIII Visits']
        avg_cost_per_visit = visit_data.groupby('Year')['Cost_Per_Visit'].mean()
        
        print("\nAverage Cost Per Visit:")
        print(avg_cost_per_visit)
        
        return visit_data, yearly_visits
    
    def geographic_analysis(self):
        """Geographic Distribution Analysis"""
        print("\n" + "="*80)
        print("Geographic Distribution Analysis")
        print("="*80)
        
        # Statistics by state
        state_analysis = self.combined_data.groupby('State Code').agg({
            'Provider CCN': 'count',
            'Total Cost': 'sum',
            'Total, Medicare Title XVIII Visits': 'sum',
            'Net Income or Loss for the period (line 18 plus line 32)': 'sum'
        }).sort_values('Total Cost', ascending=False).head(15)
        
        state_analysis.columns = ['Institution Count', 'Total Cost', 'Medicare Visits', 'Net Income']
        
        print("\nTOP15 State Statistics:")
        print(state_analysis)
        
        return state_analysis
    
    def profitability_analysis(self):
        """Profitability Analysis"""
        print("\n" + "="*80)
        print("Profitability Analysis")
        print("="*80)
        
        # Filter records with financial data
        financial_data = self.combined_data[
            (self.combined_data['Total Cost'] > 0) & 
            (self.combined_data['Net Patient Revenues (line 1 minus line 2) Total'].notna())
        ].copy()
        
        # Calculate profit margin
        financial_data['Profit_Margin'] = (
            financial_data['Net Income or Loss for the period (line 18 plus line 32)'] / 
            financial_data['Net Patient Revenues (line 1 minus line 2) Total'] * 100
        )
        
        # Statistics by year
        yearly_profit = financial_data.groupby('Year').agg({
            'Net Income or Loss for the period (line 18 plus line 32)': ['mean', 'median'],
            'Profit_Margin': ['mean', 'median'],
            'Net Patient Revenues (line 1 minus line 2) Total': ['sum', 'mean']
        })
        
        print("\nAnnual Profitability:")
        print(yearly_profit)
        
        # Profitable vs Loss-making institutions
        profitable = financial_data[financial_data['Net Income or Loss for the period (line 18 plus line 32)'] > 0]
        unprofitable = financial_data[financial_data['Net Income or Loss for the period (line 18 plus line 32)'] < 0]
        
        print(f"\nProfitable institutions: {len(profitable)} ({len(profitable)/len(financial_data)*100:.1f}%)")
        print(f"Loss-making institutions: {len(unprofitable)} ({len(unprofitable)/len(financial_data)*100:.1f}%)")
        
        return financial_data, yearly_profit
    
    def correlation_analysis(self):
        """Correlation Analysis"""
        print("\n" + "="*80)
        print("Key Metrics Correlation Analysis")
        print("="*80)
        
        # Select key metrics
        key_metrics = [
            'Total Cost',
            'Total, Medicare Title XVIII Visits',
            'Total Episodes-Total Visits',
            'Net Patient Revenues (line 1 minus line 2) Total',
            'Net Income or Loss for the period (line 18 plus line 32)',
            'Cash on Hand and in Banks',
            'Total Assets'
        ]
        
        # Filter valid data
        corr_data = self.combined_data[key_metrics].dropna()
        
        # Calculate correlation coefficient
        correlation_matrix = corr_data.corr()
        
        print("\nCorrelation Coefficient Matrix:")
        print(correlation_matrix)
        
        return correlation_matrix, corr_data
    
    def episode_analysis(self):
        """Healthcare Episodes Analysis"""
        print("\n" + "="*80)
        print("Healthcare Episodes Analysis")
        print("="*80)
        
        # 1. base sample: provider–year records with at least one episode
        episode_data = self.combined_data[self.combined_data['Total Episodes-Total Visits'] > 0].copy()
        
        # 2. episode type columns (visits)
        episode_types = {
            'Full Episodes (No Outliers)': 'Full Episodes without Outliers-Total Visits',
            'Full Episodes (With Outliers)': 'Full Episodes with Outliers-Total Visits',
            'LUPA': 'Lupa Episodes-Total Visits',
            'PEP': 'PEP Episodes-Total Visits'
        }
        
        # ----- original descriptive stats -----
        episode_stats = {}
        for name, col in episode_types.items():
            if col in episode_data.columns:
                episode_stats[name] = episode_data[col].sum()
        
        print("\nTotal Volume by Episode Type:")
        for name, value in episode_stats.items():
            print(f"{name}: {value:,.0f}")
        
        # yearly totals by type
        yearly_episodes = episode_data.groupby('Year')[list(episode_types.values())].sum()
        
        # ------------------------------------------------------------------
        # 3. NEW: train LR / RF / NN and build episode_prediction_table
        # ------------------------------------------------------------------
        print("\n" + "-"*80)
        print("Episode-level predictive modeling using LR / RF / NN")
        print("-"*80)
        
        charge_types = {
            'Full Episodes (No Outliers)': 'Full Episodes without Outliers-Total Charges',
            'Full Episodes (With Outliers)': 'Full Episodes with Outliers-Total Charges',
            'LUPA': 'Lupa Episodes-Total Charges',
            'PEP': 'PEP Episodes-Total Charges'
        }
        
        prediction_rows = []  # will become episode_prediction_table
        
        for ep_name, visit_col in episode_types.items():
            # make sure visit and charge columns exist
            if visit_col not in episode_data.columns or ep_name not in charge_types:
                print(f"Skipping {ep_name}: missing visit or charge column")
                continue
            
            charge_col = charge_types[ep_name]
            if charge_col not in episode_data.columns:
                print(f"Skipping {ep_name}: missing charge column {charge_col}")
                continue
            
            # keep only rows with positive visits & charges
            df_ep = episode_data[(episode_data[visit_col] > 0) & (episode_data[charge_col] > 0)].copy()
            if df_ep.empty:
                print(f"Skipping {ep_name}: no valid rows for modeling")
                continue
            
            # feature engineering: Year_Norm + episode visits
            df_ep['Year_Norm'] = (df_ep['Year'] - 2020) / 2.0
            df_ep['Episode_Visits'] = df_ep[visit_col]
            df_ep['Total_Charge'] = df_ep[charge_col]
            
            feature_cols = ['Year_Norm', 'Episode_Visits']
            target_col = 'Total_Charge'
            
            print(f"\n>>> Training models for episode type: {ep_name}")
            print(f"    Samples: {len(df_ep)} | Features: {feature_cols} | Target: {target_col}")
            
            # reuse models from predictive_modeling.py
            predictor = train_models_for_custom_target(df_ep, feature_cols, target_col)
            results = predictor.results   # {'lr': {...}, 'rf': {...}, 'nn': {...}}
            
            # same 80/20 split as in train_models
            split_idx = int(len(df_ep) * 0.8)
            visits_test = df_ep['Episode_Visits'].values[split_idx:]
            total_visits_test = visits_test.sum()
            
            for model_key, model_name in [
                ('lr', 'Linear Regression'),
                ('rf', 'Random Forest'),
                ('nn', 'Neural Network')
            ]:
                if model_key not in results:
                    continue
                
                res = results[model_key]
                preds_test = res['predictions_test']   # predicted Total_Charge on test
                pred_total_charge = preds_test.sum()
                pred_avg_charge = pred_total_charge / total_visits_test if total_visits_test > 0 else np.nan
                
                prediction_rows.append({
                    'Episode Type': ep_name,
                    'Model': model_name,
                    'Test RMSE': res['test_rmse'],
                    'Test MAE': res['test_mae'],
                    'Test R²': res['test_r2'],
                    'Predicted Total Charge (Test)': pred_total_charge,
                    'Predicted Avg Charge per Episode (Test)': pred_avg_charge
                })
                
                print(
                    f"  - {model_name}: "
                    f"Test RMSE=${res['test_rmse']:,.0f}, "
                    f"R²={res['test_r2']:.4f}, "
                    f"Pred total charge={pred_total_charge:,.0f}, "
                    f"Pred avg charge/episode=${pred_avg_charge:,.0f}"
                )
        
        # build and store prediction table (this is what _plot_episodes_analysis uses)
        if prediction_rows:
            prediction_df = pd.DataFrame(prediction_rows)
            self.episode_prediction_table = prediction_df
            print("\nPredicted Episode Charge Summary Table:")
            print(prediction_df.to_string(index=False))
        else:
            # still set the attribute, but as None
            self.episode_prediction_table = None
            print("\nNo valid episode modeling results were generated.")
        
        # keep the original return values (other parts of the code rely on them)
        return episode_data, episode_stats, yearly_episodes

    def visualize_all(self, output_dir='visualizations'):
        """Generate all visualization charts"""
        output_path = self.base_path / output_dir
        output_path.mkdir(exist_ok=True)
        
        print("\n" + "="*80)
        print("Generating visualization charts...")
        print("="*80)
        
        # 1. Annual Trends Chart
        self._plot_yearly_trends(output_path)
        
        # 2. Cost Structure Analysis Chart
        self._plot_cost_structure(output_path)
        
        # 3. Geographic Distribution Chart
        self._plot_geographic_distribution(output_path)
        
        # 4. Profitability Analysis Chart
        self._plot_profitability(output_path)
        
        # 5. Correlation Heatmap
        self._plot_correlation_heatmap(output_path)
        
        # 6. Visit Analysis Chart
        self._plot_visit_analysis(output_path)
        
        # 7. Episodes Analysis Chart
        self._plot_episodes_analysis(output_path)
        
        # 8. Institution Type Distribution Chart
        self._plot_control_type_distribution(output_path)
        
        print(f"\nAll charts saved to: {output_path}")
    
    def _plot_yearly_trends(self, output_path):
        """Annual Trends Chart"""
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('Home Health Agency Annual Trends Analysis (2020-2022)', fontsize=16, fontweight='bold')
        
        # 1. Number of Institutions Trend
        yearly_count = self.combined_data.groupby('Year')['Provider CCN'].count()
        axes[0, 0].plot(yearly_count.index, yearly_count.values, marker='o', linewidth=2, markersize=8)
        axes[0, 0].set_title('Number of Institutions Trend', fontsize=12, fontweight='bold')
        axes[0, 0].set_xlabel('Year')
        axes[0, 0].set_ylabel('Number of Institutions')
        axes[0, 0].grid(True, alpha=0.3)
        for i, v in enumerate(yearly_count.values):
            axes[0, 0].text(yearly_count.index[i], v, f'{v:,}', ha='center', va='bottom')
        
        # 2. Total Cost Trend
        cost_data = self.combined_data[self.combined_data['Total Cost'] > 0]
        yearly_cost = cost_data.groupby('Year')['Total Cost'].sum() / 1e9
        axes[0, 1].bar(yearly_cost.index, yearly_cost.values, color=['#FF6B6B', '#4ECDC4', '#45B7D1'])
        axes[0, 1].set_title('Annual Total Cost Trend', fontsize=12, fontweight='bold')
        axes[0, 1].set_xlabel('Year')
        axes[0, 1].set_ylabel('Total Cost (Billion USD)')
        for i, v in enumerate(yearly_cost.values):
            axes[0, 1].text(yearly_cost.index[i], v, f'${v:.2f}B', ha='center', va='bottom')
        
        # 3. Medicare Visits Trend
        visit_data = self.combined_data[self.combined_data['Total, Medicare Title XVIII Visits'] > 0]
        yearly_visits = visit_data.groupby('Year')['Total, Medicare Title XVIII Visits'].sum() / 1e6
        axes[1, 0].plot(yearly_visits.index, yearly_visits.values, marker='s', linewidth=2, 
                       markersize=8, color='#F38181')
        axes[1, 0].set_title('Medicare Visits Trend', fontsize=12, fontweight='bold')
        axes[1, 0].set_xlabel('Year')
        axes[1, 0].set_ylabel('Visits (Millions)')
        axes[1, 0].grid(True, alpha=0.3)
        for i, v in enumerate(yearly_visits.values):
            axes[1, 0].text(yearly_visits.index[i], v, f'{v:.2f}M', ha='center', va='bottom')
        
        # 4. Average Cost Per Visit Trend
        visit_data['Cost_Per_Visit'] = visit_data['Total Cost'] / visit_data['Total, Medicare Title XVIII Visits']
        avg_cost_per_visit = visit_data.groupby('Year')['Cost_Per_Visit'].mean()
        axes[1, 1].bar(avg_cost_per_visit.index, avg_cost_per_visit.values, 
                      color=['#95E1D3', '#F38181', '#EAFFD0'])
        axes[1, 1].set_title('Average Cost Per Visit Trend', fontsize=12, fontweight='bold')
        axes[1, 1].set_xlabel('Year')
        axes[1, 1].set_ylabel('Average Cost (USD)')
        for i, v in enumerate(avg_cost_per_visit.values):
            axes[1, 1].text(avg_cost_per_visit.index[i], v, f'${v:.2f}', ha='center', va='bottom')
        
        plt.tight_layout()
        plt.savefig(output_path / '1_Annual_Trends_Analysis.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("✓ Annual Trends Analysis chart generated")
    
    def _plot_cost_structure(self, output_path):
        """Cost Structure Chart"""
        cost_data = self.combined_data[self.combined_data['Total Cost'] > 0].copy()
        
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        fig.suptitle('Cost Structure Analysis', fontsize=16, fontweight='bold')
        
        # Cost Components
        cost_components = {
            'Nursing Care (RN)': 'Skilled Nursing Care-RN, Cost',
            'Physical Therapy': 'Physical Therapy, Cost',
            'Occupational Therapy': 'Occupational Therapy, Cost',
            'Speech Therapy': 'Speech-Language-Path, Cost',
            'Medical Social Service': 'Medical Social Service, Cost',
            'Home Health Aide': 'Home Health Aide, Cost'
        }
        
        # 1. Pie Chart - Average Cost Composition
        avg_costs = []
        labels = []
        for name, col in cost_components.items():
            if col in cost_data.columns:
                avg_cost = cost_data[col].mean()
                if avg_cost > 0:
                    avg_costs.append(avg_cost)
                    labels.append(name)
        
        colors = plt.cm.Set3(range(len(avg_costs)))
        axes[0].pie(avg_costs, labels=labels, autopct='%1.1f%%', startangle=90, colors=colors)
        axes[0].set_title('Average Cost Distribution by Service Type', fontsize=12, fontweight='bold')
        
        # 2. Annual Cost Composition Comparison
        yearly_costs = cost_data.groupby('Year')[list(cost_components.values())].mean()
        yearly_costs.columns = list(cost_components.keys())
        yearly_costs.plot(kind='bar', ax=axes[1], width=0.8)
        axes[1].set_title('Annual Average Cost Comparison by Service', fontsize=12, fontweight='bold')
        axes[1].set_xlabel('Year')
        axes[1].set_ylabel('Average Cost (USD)')
        axes[1].legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        axes[1].tick_params(axis='x', rotation=0)
        
        plt.tight_layout()
        plt.savefig(output_path / '2_Cost_Structure_Analysis.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("✓ Cost Structure Analysis chart generated")
    
    def _plot_geographic_distribution(self, output_path):
        """Geographic Distribution Chart"""
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('Geographic Distribution Analysis', fontsize=16, fontweight='bold')
        
        # 1. TOP15 States - Number of Institutions
        state_count = self.combined_data.groupby('State Code')['Provider CCN'].count().sort_values(ascending=False).head(15)
        axes[0, 0].barh(range(len(state_count)), state_count.values, color='skyblue')
        axes[0, 0].set_yticks(range(len(state_count)))
        axes[0, 0].set_yticklabels(state_count.index)
        axes[0, 0].set_xlabel('Number of Institutions')
        axes[0, 0].set_title('TOP15 States by Number of Institutions', fontsize=12, fontweight='bold')
        axes[0, 0].invert_yaxis()
        
        # 2. TOP15 States - Total Cost
        cost_data = self.combined_data[self.combined_data['Total Cost'] > 0]
        state_cost = cost_data.groupby('State Code')['Total Cost'].sum().sort_values(ascending=False).head(15) / 1e9
        axes[0, 1].barh(range(len(state_cost)), state_cost.values, color='coral')
        axes[0, 1].set_yticks(range(len(state_cost)))
        axes[0, 1].set_yticklabels(state_cost.index)
        axes[0, 1].set_xlabel('Total Cost (Billion USD)')
        axes[0, 1].set_title('TOP15 States by Total Cost', fontsize=12, fontweight='bold')
        axes[0, 1].invert_yaxis()
        
        # 3. TOP15 States - Medicare Visits
        visit_data = self.combined_data[self.combined_data['Total, Medicare Title XVIII Visits'] > 0]
        state_visits = visit_data.groupby('State Code')['Total, Medicare Title XVIII Visits'].sum().sort_values(ascending=False).head(15) / 1e6
        axes[1, 0].barh(range(len(state_visits)), state_visits.values, color='lightgreen')
        axes[1, 0].set_yticks(range(len(state_visits)))
        axes[1, 0].set_yticklabels(state_visits.index)
        axes[1, 0].set_xlabel('Visits (Millions)')
        axes[1, 0].set_title('TOP15 States by Medicare Visits', fontsize=12, fontweight='bold')
        axes[1, 0].invert_yaxis()
        
        # 4. Annual Change in Number of Institutions (TOP10 States)
        top_states = state_count.head(10).index
        yearly_state = self.combined_data[self.combined_data['State Code'].isin(top_states)].groupby(['Year', 'State Code'])['Provider CCN'].count().unstack()
        yearly_state.plot(kind='line', ax=axes[1, 1], marker='o')
        axes[1, 1].set_title('Annual Change in Institutions (TOP10 States)', fontsize=12, fontweight='bold')
        axes[1, 1].set_xlabel('Year')
        axes[1, 1].set_ylabel('Number of Institutions')
        axes[1, 1].legend(bbox_to_anchor=(1.05, 1), loc='upper left', ncol=2)
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(output_path / '3_Geographic_Distribution_Analysis.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("✓ Geographic Distribution Analysis chart generated")
    
    def _plot_profitability(self, output_path):
        """Profitability Chart"""
        financial_data = self.combined_data[
            (self.combined_data['Total Cost'] > 0) & 
            (self.combined_data['Net Patient Revenues (line 1 minus line 2) Total'].notna()) &
            (self.combined_data['Net Income or Loss for the period (line 18 plus line 32)'].notna())
        ].copy()
        
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('Profitability Analysis', fontsize=16, fontweight='bold')
        
        # 1. Annual Net Income Trend
        yearly_income = financial_data.groupby('Year')['Net Income or Loss for the period (line 18 plus line 32)'].sum() / 1e9
        axes[0, 0].bar(yearly_income.index, yearly_income.values, 
                      color=['red' if x < 0 else 'green' for x in yearly_income.values])
        axes[0, 0].axhline(y=0, color='black', linestyle='-', linewidth=0.5)
        axes[0, 0].set_title('Annual Total Net Income', fontsize=12, fontweight='bold')
        axes[0, 0].set_xlabel('Year')
        axes[0, 0].set_ylabel('Net Income (Billion USD)')
        for i, v in enumerate(yearly_income.values):
            axes[0, 0].text(yearly_income.index[i], v, f'${v:.2f}B', ha='center', 
                          va='bottom' if v > 0 else 'top')
        
        # 2. Profitable vs Loss-Making Institutions Ratio
        profit_status = financial_data.copy()
        profit_status['Status'] = profit_status['Net Income or Loss for the period (line 18 plus line 32)'].apply(
            lambda x: 'Profitable' if x > 0 else 'Loss'
        )
        status_counts = profit_status.groupby(['Year', 'Status'])['Provider CCN'].count().unstack(fill_value=0)
        status_pct = status_counts.div(status_counts.sum(axis=1), axis=0) * 100
        status_pct.plot(kind='bar', stacked=True, ax=axes[0, 1], color=['#FF6B6B', '#4ECDC4'])
        axes[0, 1].set_title('Annual Profitable/Loss Institutions Ratio', fontsize=12, fontweight='bold')
        axes[0, 1].set_xlabel('Year')
        axes[0, 1].set_ylabel('Percentage (%)')
        axes[0, 1].legend(title='Status')
        axes[0, 1].tick_params(axis='x', rotation=0)
        
        # 3. Profit Distribution Box Plot
        profit_by_year = [financial_data[financial_data['Year'] == year]['Net Income or Loss for the period (line 18 plus line 32)'].dropna() / 1e6 
                         for year in [2020, 2021, 2022]]
        bp = axes[1, 0].boxplot(profit_by_year, labels=['2020', '2021', '2022'], patch_artist=True)
        for patch, color in zip(bp['boxes'], ['#FFB6C1', '#87CEEB', '#98FB98']):
            patch.set_facecolor(color)
        axes[1, 0].axhline(y=0, color='red', linestyle='--', linewidth=1, alpha=0.7)
        axes[1, 0].set_title('Annual Profit Distribution (Box Plot)', fontsize=12, fontweight='bold')
        axes[1, 0].set_xlabel('Year')
        axes[1, 0].set_ylabel('Net Income (Million USD)')
        axes[1, 0].grid(True, alpha=0.3)
        
        # 4. Revenue vs Cost Scatter Plot (Sampled)
        sample_data = financial_data.sample(min(1000, len(financial_data)))
        scatter = axes[1, 1].scatter(
            sample_data['Net Patient Revenues (line 1 minus line 2) Total'] / 1e6,
            sample_data['Total Cost'] / 1e6,
            c=sample_data['Year'],
            cmap='viridis',
            alpha=0.6,
            s=50
        )
        axes[1, 1].plot([0, sample_data['Net Patient Revenues (line 1 minus line 2) Total'].max() / 1e6],
                       [0, sample_data['Net Patient Revenues (line 1 minus line 2) Total'].max() / 1e6],
                       'r--', alpha=0.5, label='Break-even Line')
        axes[1, 1].set_title('Net Patient Revenue vs Total Cost', fontsize=12, fontweight='bold')
        axes[1, 1].set_xlabel('Net Patient Revenue (Million USD)')
        axes[1, 1].set_ylabel('Total Cost (Million USD)')
        axes[1, 1].legend()
        plt.colorbar(scatter, ax=axes[1, 1], label='Year')
        
        plt.tight_layout()
        plt.savefig(output_path / '4_Profitability_Analysis.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("✓ Profitability Analysis chart generated")
    
    def _plot_correlation_heatmap(self, output_path):
        """Correlation Heatmap"""
        key_metrics = [
            'Total Cost',
            'Total, Medicare Title XVIII Visits',
            'Total Episodes-Total Visits',
            'Net Patient Revenues (line 1 minus line 2) Total',
            'Net Income or Loss for the period (line 18 plus line 32)',
            'Cash on Hand and in Banks',
            'Total Assets'
        ]
        
        corr_data = self.combined_data[key_metrics].dropna()
        correlation_matrix = corr_data.corr()
        
        # English labels
        labels = ['Total Cost', 'Medicare Visits', 'Total Episodes', 
                 'Net Patient Revenue', 'Net Income', 'Cash Balance', 'Total Assets']
        
        fig, ax = plt.subplots(figsize=(12, 10))
        sns.heatmap(correlation_matrix, annot=True, fmt='.3f', cmap='coolwarm', 
                   center=0, square=True, linewidths=1, cbar_kws={"shrink": 0.8},
                   xticklabels=labels, yticklabels=labels, ax=ax)
        ax.set_title('Key Financial Metrics Correlation Heatmap', fontsize=14, fontweight='bold', pad=20)
        
        plt.tight_layout()
        plt.savefig(output_path / '5_Correlation_Analysis.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("✓ Correlation Heatmap generated")
    
    def _plot_visit_analysis(self, output_path):
        """Visit Analysis Chart"""
        visit_data = self.combined_data[self.combined_data['Total, Medicare Title XVIII Visits'] > 0].copy()
        
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('Visit Volume In-Depth Analysis', fontsize=16, fontweight='bold')
        
        # 1. Comparison of Different Visit Types
        visit_types = {
            'Medicare': 'Total, Medicare Title XVIII Visits',
            'Medicaid': 'Total, Medicaid Title XIX Visits',
            'Other': 'Total, Other Visits'
        }
        
        yearly_visits_by_type = visit_data.groupby('Year')[[v for v in visit_types.values()]].sum() / 1e6
        yearly_visits_by_type.columns = list(visit_types.keys())
        yearly_visits_by_type.plot(kind='bar', ax=axes[0, 0], width=0.8)
        axes[0, 0].set_title('Annual Visit Volume Comparison by Type', fontsize=12, fontweight='bold')
        axes[0, 0].set_xlabel('Year')
        axes[0, 0].set_ylabel('Visits (Millions)')
        axes[0, 0].legend(title='Type')
        axes[0, 0].tick_params(axis='x', rotation=0)
        
        # 2. Visit Volume by Service Type
        service_types = {
            'Nursing (RN)': 'Skilled Nursing Care-RN, Medicare Title XVIII Visits',
            'Physical Therapy': 'Physical Therapy, Medicare Title XVIII Visits',
            'Occupational Therapy': 'Occupational Therapy, Medicare Title XVIII Visits',
            'Speech Therapy': 'Speech-Language-Path, Medicare Title XVIII Visits',
            'Home Health Aide': 'Home Health Aide, Medicare Title XVIII Visits'
        }
        
        service_visits = []
        service_labels = []
        for name, col in service_types.items():
            if col in visit_data.columns:
                total = visit_data[col].sum()
                if total > 0:
                    service_visits.append(total / 1e6)
                    service_labels.append(name)
        
        axes[0, 1].bar(range(len(service_visits)), service_visits, color=plt.cm.Pastel1(range(len(service_visits))))
        axes[0, 1].set_xticks(range(len(service_visits)))
        axes[0, 1].set_xticklabels(service_labels, rotation=45, ha='right')
        axes[0, 1].set_title('Medicare Visits by Service Type', fontsize=12, fontweight='bold')
        axes[0, 1].set_ylabel('Visits (Millions)')
        for i, v in enumerate(service_visits):
            axes[0, 1].text(i, v, f'{v:.2f}M', ha='center', va='bottom')
        
        # 3. Visit Volume Distribution Histogram
        visit_dist = visit_data['Total, Medicare Title XVIII Visits']
        axes[1, 0].hist(visit_dist[visit_dist < visit_dist.quantile(0.95)], bins=50, 
                       color='steelblue', edgecolor='black', alpha=0.7)
        axes[1, 0].set_title('Medicare Visit Volume Distribution (95th Percentile)', fontsize=12, fontweight='bold')
        axes[1, 0].set_xlabel('Visit Volume')
        axes[1, 0].set_ylabel('Number of Institutions')
        axes[1, 0].grid(True, alpha=0.3)
        
        # 4. Patient Count vs Visit Volume
        patient_data = visit_data[visit_data['Skilled Nursing Care-RN, Medicare Title XVIII Patient Census'] > 0].copy()
        sample = patient_data.sample(min(500, len(patient_data)))
        axes[1, 1].scatter(
            sample['Skilled Nursing Care-RN, Medicare Title XVIII Patient Census'],
            sample['Skilled Nursing Care-RN, Medicare Title XVIII Visits'],
            alpha=0.5, s=30, c=sample['Year'], cmap='viridis'
        )
        axes[1, 1].set_title('Patient Count vs Nursing Visits', fontsize=12, fontweight='bold')
        axes[1, 1].set_xlabel('Number of Patients')
        axes[1, 1].set_ylabel('Number of Visits')
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(output_path / '6_Visit_Analysis.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("✓ Visit Analysis chart generated")
    
    def _plot_episodes_analysis(self, output_path):
        """Episodes Analysis Chart (with model prediction overlay)"""
        episode_data = self.combined_data[self.combined_data['Total Episodes-Total Visits'] > 0].copy()
        
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('Healthcare Episodes Analysis', fontsize=16, fontweight='bold')
        
        episode_types = {
            'Full Episodes (No Outliers)': 'Full Episodes without Outliers-Total Visits',
            'Full Episodes (With Outliers)': 'Full Episodes with Outliers-Total Visits',
            'LUPA': 'Lupa Episodes-Total Visits',
            'PEP': 'PEP Episodes-Total Visits'
        }
        
        # 0. If there is episode_prediction_table，prepare prediction results in advance，needed for following subplots
        pred_df = getattr(self, 'episode_prediction_table', None)
        has_pred = isinstance(pred_df, pd.DataFrame) and (len(pred_df) > 0)
        pred_total_map = {}
        pred_avg_map = {}
        if has_pred:
            # By Episode Type Select Test RMSE the row with minimum，considered as the type“best model prediction”
            best = (pred_df
                    .sort_values(['Episode Type', 'Test RMSE'])
                    .groupby('Episode Type', as_index=False)
                    .first())
            pred_total_map = dict(zip(best['Episode Type'],
                                      best['Predicted Total Charge (Test)']))
            pred_avg_map = dict(zip(best['Episode Type'],
                                    best['Predicted Avg Charge per Episode (Test)']))
        
        # 1. Episode Type Distribution（Keep original pie chart）
        episode_totals = []
        episode_labels = []
        for name, col in episode_types.items():
            if col in episode_data.columns:
                total = episode_data[col].sum()
                episode_totals.append(total)
                episode_labels.append(name)
        
        colors = ['#FF9999', '#66B2FF', '#99FF99', '#FFD700']
        axes[0, 0].pie(episode_totals, labels=episode_labels, autopct='%1.1f%%', 
                       startangle=90, colors=colors)
        axes[0, 0].set_title('Episode Type Distribution', fontsize=12, fontweight='bold')
        
        # 2. Annual Episodes Trend（Keep original line chart）
        yearly_episodes = episode_data.groupby('Year')[list(episode_types.values())].sum()
        yearly_episodes.columns = list(episode_types.keys())
        yearly_episodes.plot(kind='line', ax=axes[0, 1], marker='o', linewidth=2)
        axes[0, 1].set_title('Annual Episodes Trend by Type', fontsize=12, fontweight='bold')
        axes[0, 1].set_xlabel('Year')
        axes[0, 1].set_ylabel('Number of Episodes')
        axes[0, 1].legend(title='Type')
        
        # 3. Total Charges by Episode Type（bottom left：Actual + Prediction）
        charge_types = {
            'Full Episodes (No Outliers)': 'Full Episodes without Outliers-Total Charges',
            'Full Episodes (With Outliers)': 'Full Episodes with Outliers-Total Charges',
            'LUPA': 'Lupa Episodes-Total Charges',
            'PEP': 'PEP Episodes-Total Charges'
        }
        
        actual_totals = []
        charge_labels = []
        for name, col in charge_types.items():
            if col in episode_data.columns:
                total = episode_data[col].sum() / 1e9  # Convert to Billion USD
                if total > 0:
                    actual_totals.append(total)
                    charge_labels.append(name)
        
        x = np.arange(len(actual_totals))
        width = 0.35
        
        # Actual total charge
        axes[1, 0].bar(x - (width/2 if has_pred else 0), actual_totals,
                       width if has_pred else 0.6,
                       color=colors[:len(actual_totals)],
                       label='Actual Total Charge')
        
        # If there isprediction results，draw another set of Predicted Total Charge
        if has_pred:
            pred_totals = []
            for lbl in charge_labels:
                val = pred_total_map.get(lbl, np.nan)
                pred_totals.append(val / 1e9 if pd.notnull(val) else np.nan)
            axes[1, 0].bar(x + width/2, pred_totals, width,
                           alpha=0.7, edgecolor='black',
                           label='Predicted Total Charge (Best Model)')
        
        axes[1, 0].set_xticks(x)
        axes[1, 0].set_xticklabels(charge_labels, rotation=45, ha='right')
        axes[1, 0].set_title('Total Charges by Episode Type', fontsize=12, fontweight='bold')
        axes[1, 0].set_ylabel('Total Charges (Billion USD)')
        
        for i, v in enumerate(actual_totals):
            axes[1, 0].text(x[i] - (width/2 if has_pred else 0), v, f'${v:.2f}B',
                            ha='center', va='bottom')
        
        if has_pred:
            for i, v in enumerate(pred_totals):
                if pd.notnull(v):
                    axes[1, 0].text(x[i] + width/2, v, f'${v:.2f}B',
                                    ha='center', va='bottom', fontsize=8)
            axes[1, 0].legend()
        
        # 4. Average Charge per Episode（bottom right：Actual + Prediction）
        avg_charges = []
        avg_labels = []
        for (e_name, e_col), (c_name, c_col) in zip(episode_types.items(), charge_types.items()):
            if e_col in episode_data.columns and c_col in episode_data.columns:
                valid_data = episode_data[(episode_data[e_col] > 0) & (episode_data[c_col] > 0)]
                if len(valid_data) > 0:
                    avg_charge = (valid_data[c_col].sum() / valid_data[e_col].sum())
                    avg_charges.append(avg_charge)
                    avg_labels.append(e_name)
        
        y_pos = np.arange(len(avg_charges))
        
        if has_pred:
            # Average charge of prediction，Order aligned with avg_labels aligned
            pred_avgs = []
            for lbl in avg_labels:
                val = pred_avg_map.get(lbl, np.nan)
                pred_avgs.append(val if pd.notnull(val) else np.nan)
            
            # Actual value & Prediction values side-by-side horizontal bar chart
            axes[1, 1].barh(y_pos - 0.2, avg_charges, height=0.4,
                            color=colors[:len(avg_charges)],
                            label='Actual Avg Charge')
            axes[1, 1].barh(y_pos + 0.2, pred_avgs, height=0.4,
                            alpha=0.7, edgecolor='black',
                            label='Predicted Avg Charge (Best Model)')
        else:
            axes[1, 1].barh(y_pos, avg_charges,
                            color=colors[:len(avg_charges)])
        
        axes[1, 1].set_yticks(y_pos)
        axes[1, 1].set_yticklabels(avg_labels)
        axes[1, 1].set_title('Average Charge per Episode', fontsize=12, fontweight='bold')
        axes[1, 1].set_xlabel('Average Charge (USD)')
        axes[1, 1].invert_yaxis()
        
        # Annotate values at bar ends
        for i, v in enumerate(avg_charges):
            axes[1, 1].text(v, y_pos[i] - (0.2 if has_pred else 0),
                            f'${v:,.0f}', va='center')
        
        if has_pred:
            for i, v in enumerate(pred_avgs):
                if pd.notnull(v):
                    axes[1, 1].text(v, y_pos[i] + 0.2,
                                    f'${v:,.0f}', va='center', fontsize=8)
            axes[1, 1].legend()
        
        plt.tight_layout()
        plt.savefig(output_path / '7_Episodes_Analysis.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("✓ Episodes Analysis chart generated")

    
    def _plot_control_type_distribution(self, output_path):
        """Control Type Distribution Chart"""
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('Institution Control Type Analysis', fontsize=16, fontweight='bold')
        
        # Control type mapping - Fix: use float as key
        control_type_map = {
            1.0: 'Voluntary Nonprofit - Church',
            2.0: 'Voluntary Nonprofit - Private',
            3.0: 'Voluntary Nonprofit - Other',
            4.0: 'Proprietary - Individual',
            5.0: 'Proprietary - Corporation',
            6.0: 'Proprietary - Partnership',
            7.0: 'Proprietary - Other',
            9.0: 'Government - Federal',
            10.0: 'Government - City-County',
            11.0: 'Government - County',
            12.0: 'Government - State',
            13.0: 'Government - Hospital District'
        }
        
        control_data = self.combined_data.copy()
        # Fix: use float mapping directly, do not convert to string
        control_data['Control_Type_Name'] = control_data['Type of Control'].map(control_type_map).fillna('Unknown')
        
        # 1. Institution Type Distribution Pie Chart
        type_counts = control_data['Control_Type_Name'].value_counts()
        total_count = type_counts.sum()
        
        # Create pie chart without percentage text（percentages in legend）
        wedges, texts = axes[0, 0].pie(
            type_counts.values, 
            startangle=90
        )
        
        # Add legend below showing type names, counts and percentages
        legend_labels = [
            f'{name}: {count:,} ({count/total_count*100:.1f}%)' 
            for name, count in zip(type_counts.index, type_counts.values)
        ]
        axes[0, 0].legend(
            wedges, 
            legend_labels,
            title="Institution Type",
            loc="upper center",
            bbox_to_anchor=(0.5, -0.05),
            fontsize=8,
            frameon=True,
            fancybox=True,
            shadow=True,
            ncol=2  # Two columns display, save space
        )
        
        axes[0, 0].set_title('Institution Control Type Distribution', fontsize=12, fontweight='bold', pad=20)
        
        # 2. Annual Count by Type
        yearly_type = control_data.groupby(['Year', 'Control_Type_Name'])['Provider CCN'].count().unstack(fill_value=0)
        yearly_type.plot(kind='bar', ax=axes[0, 1], width=0.8)
        axes[0, 1].set_title('Annual Institution Count by Type', fontsize=12, fontweight='bold')
        axes[0, 1].set_xlabel('Year')
        axes[0, 1].set_ylabel('Number of Institutions')
        axes[0, 1].legend(title='Type', bbox_to_anchor=(1.05, 1), loc='upper left')
        axes[0, 1].tick_params(axis='x', rotation=0)
        
        # 3. Average Total Cost by Type
        cost_by_type = control_data[control_data['Total Cost'] > 0].groupby('Control_Type_Name')['Total Cost'].mean() / 1e6
        cost_by_type = cost_by_type.sort_values(ascending=False)
        predictor = getattr(self, "cost_predictor", None)

        if predictor is not None and getattr(predictor, "best_model", None) is not None:
            has_pred_cost = True

            # aggregate features per control type (one row per type)
            grouped = control_data.groupby('Control_Type_Name').agg({
                'Total Cost': 'sum',
                'Total, Medicare Title XVIII Visits': 'sum',
                'Total Episodes-Total Visits': 'sum',
                'Provider CCN': 'nunique',
                'Net Income or Loss for the period (line 18 plus line 32)': 'sum',
                'Year': 'mean'
            }).reset_index()

            grouped = grouped.rename(columns={
                'Total Cost': 'Total_Cost',
                'Total, Medicare Title XVIII Visits': 'Medicare_Visits',
                'Total Episodes-Total Visits': 'Total_Episodes',
                'Provider CCN': 'Institution_Count',
                'Net Income or Loss for the period (line 18 plus line 32)': 'Net_Income',
                'Control_Type_Name': 'Control_Type_Name'
            })

            # use helper in predictive_modeling.py
            pred_table = predictor.predict_for_institution_types(grouped)
            # keep a copy if needed later
            self.institution_prediction_table = pred_table

            # align with cost_by_type order
            pred_cost = pred_table.set_index('Control_Type_Name')['Pred_Avg_Total_Cost_M'] \
                                .reindex(cost_by_type.index)
        else:
            has_pred_cost = False
            pred_cost = None

        # bar plot – actual average total cost
        axes[1, 0].barh(range(len(cost_by_type)), cost_by_type.values, color='lightcoral')
        axes[1, 0].set_yticks(range(len(cost_by_type)))
        axes[1, 0].set_yticklabels(cost_by_type.index)
        axes[1, 0].set_title('Average Total Cost by Institution Type', fontsize=12, fontweight='bold')
        axes[1, 0].set_xlabel('Average Total Cost (Million USD)')
        axes[1, 0].invert_yaxis()

        # labels: show actual + predicted if available
        for i, v in enumerate(cost_by_type.values):
            if has_pred_cost and pred_cost is not None and not pd.isna(pred_cost.iloc[i]):
                label = f'${v:.2f}M\n(Pred: ${pred_cost.iloc[i]:.2f}M)'
            else:
                label = f'${v:.2f}M'
            axes[1, 0].text(
                v,
                i,
                label,
                va='center',
                ha='left',
                fontsize=8
            )
        
        # 4. Average Net Income by Type
        income_by_type = control_data[
            control_data['Net Income or Loss for the period (line 18 plus line 32)'].notna()
        ].groupby('Control_Type_Name')['Net Income or Loss for the period (line 18 plus line 32)'].mean() / 1e6
        income_by_type = income_by_type.sort_values(ascending=False)
        pred_df = getattr(self, 'institution_prediction_table', None)

        if isinstance(pred_df, pd.DataFrame):
            has_pred_income = True
            pred_income = pred_df.set_index('Control_Type_Name')['Pred_Avg_Net_Income_M'] \
                                .reindex(income_by_type.index)
        else:
            has_pred_income = False
            pred_income = None
        colors_income = ['green' if x > 0 else 'red' for x in income_by_type.values]
        axes[1, 1].barh(range(len(income_by_type)), income_by_type.values, color=colors_income)
        axes[1, 1].set_yticks(range(len(income_by_type)))
        axes[1, 1].set_yticklabels(income_by_type.index)
        axes[1, 1].axvline(x=0, color='black', linestyle='-', linewidth=0.5)
        axes[1, 1].set_title('Average Net Income by Institution Type', fontsize=12, fontweight='bold')
        axes[1, 1].set_xlabel('Average Net Income (Million USD)')
        axes[1, 1].invert_yaxis()
        for i, v in enumerate(income_by_type.values):
            if has_pred_income and pred_income is not None and not pd.isna(pred_income.iloc[i]):
                # show actual + predicted in one label
                label = f'${v:.2f}M\n(Pred: ${pred_income.iloc[i]:.2f}M)'
            else:
                label = f'${v:.2f}M'

            axes[1, 1].text(
                v,
                i,
                label,
                va='center',
                ha='left' if v > 0 else 'right',
                fontsize=8
            )
        
        plt.tight_layout()
        plt.savefig(output_path / '8_Institution_Type_Analysis.png', dpi=300, bbox_inches='tight')
        plt.close()
        print("✓ Institution Type Analysis chart generated")
    
    def generate_summary_report(self, output_path='visualizations'):
        """Generate summary report"""
        report_path = self.base_path / output_path / 'analysis_summary.txt'
        
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write("="*80 + "\n")
            f.write("Home Health Agency Cost Report Data AnalysisSummary\n")
            f.write("Analysis Period: 2020-2022\n")
            f.write("="*80 + "\n\n")
            
            # Data Overview
            f.write("1. Data Overview\n")
            f.write("-"*80 + "\n")
            f.write(f"Total records: {len(self.combined_data):,}\n")
            f.write(f"2020: {len(self.data_2020):,} records\n")
            f.write(f"2021: {len(self.data_2021):,} records\n")
            f.write(f"2022: {len(self.data_2022):,} records\n")
            f.write(f"Number of States: {self.combined_data['State Code'].nunique()}\n")
            f.write(f"Total Institutions: {self.combined_data['Provider CCN'].nunique():,}\n\n")
            
            # Cost Analysis
            cost_data = self.combined_data[self.combined_data['Total Cost'] > 0]
            f.write("2. Cost Analysis\n")
            f.write("-"*80 + "\n")
            f.write(f"Three-year Total Cost: ${cost_data['Total Cost'].sum()/1e9:.2f} Billion USD\n")
            f.write(f"Average Cost: ${cost_data['Total Cost'].mean():,.2f}\n")
            f.write(f"Median Cost: ${cost_data['Total Cost'].median():,.2f}\n\n")
            
            # Visitor traffic analysis
            visit_data = self.combined_data[self.combined_data['Total, Medicare Title XVIII Visits'] > 0]
            f.write("3. Visitor Traffic Analysis\n")
            f.write("-"*80 + "\n")
            f.write(f"Total Medicare Visits: {visit_data['Total, Medicare Title XVIII Visits'].sum()/1e6:.2f} Million\n")
            f.write(f"Average Visits per Institution: {visit_data['Total, Medicare Title XVIII Visits'].mean():,.0f} Visits\n")
            f.write(f"Average Cost per Visit: ${(cost_data['Total Cost'].sum() / visit_data['Total, Medicare Title XVIII Visits'].sum()):.2f}\n\n")
            
            # Profit Analysis
            financial_data = self.combined_data[
                self.combined_data['Net Income or Loss for the period (line 18 plus line 32)'].notna()
            ]
            profitable = financial_data[financial_data['Net Income or Loss for the period (line 18 plus line 32)'] > 0]
            f.write("4. Profit Analysis\n")
            f.write("-"*80 + "\n")
            f.write(f"Profitable Institutions: {len(profitable):,} ({len(profitable)/len(financial_data)*100:.1f}%)\n")
            f.write(f"Unprofitable Institutions: {len(financial_data) - len(profitable):,} ({(len(financial_data) - len(profitable))/len(financial_data)*100:.1f}%)\n")
            f.write(f"Average Net Income: ${financial_data['Net Income or Loss for the period (line 18 plus line 32)'].mean():,.2f}\n\n")

            # TOP States
            f.write("5. TOP10 States (By Institution Count)\n")
            f.write("-"*80 + "\n")
            top_states = self.combined_data.groupby('State Code')['Provider CCN'].count().sort_values(ascending=False).head(10)
            for i, (state, count) in enumerate(top_states.items(), 1):
                f.write(f"{i:2d}. {state}: {count:,} Institutions\n")

            f.write("\n" + "="*80 + "\n")
            f.write("Analysis Completed! Please refer to the Visualization file for detailed charts.\n")
            f.write("="*80 + "\n")
        
        print(f"\n✓ Summary report saved to: {report_path}")


def main():
    """Main Function"""
    print("="*80)
    print("Home Health Agency Cost Report - Advanced Data Analysis System")
    print("="*80)
    
    # Initialize analyzer - use script's directory
    script_dir = Path(__file__).parent
    base_path = script_dir / 'Home Health Agency Cost Report'
    analyzer = HealthcareAnalysis(base_path)
    
    # Load data
    analyzer.load_data()
    
    # Clean data - remove rows with excessive missing values
    analyzer.clean_data()
    
    # ------------------------------------------------------------
    # Train cost prediction models once and attach to analyzer
    # ------------------------------------------------------------
    predictor = TimeSeriesPredictor(analyzer.combined_data.copy())
    predictor.prepare_data()
    predictor.train_models()
    predictor.compare_models()   # optional: print comparison table to console

    # Expose the trained predictor to HealthcareAnalysis
    analyzer.cost_predictor = predictor

    # Perform analysis
    print("\nStarting data analysis...")
    analyzer.basic_statistics()
    analyzer.cost_analysis()
    analyzer.visit_analysis()
    analyzer.geographic_analysis()
    analyzer.profitability_analysis()
    analyzer.correlation_analysis()
    analyzer.episode_analysis()
    
    # Generate visualizations
    print("\nGenerating visualization charts...")
    analyzer.visualize_all()
    
    # Generate summary report
    analyzer.generate_summary_report()
    
    print("\n" + "="*80)
    print("All analysis completed!")
    print("="*80)


if __name__ == "__main__":
    main()

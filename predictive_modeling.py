"""
Predictive Modeling Module - Simplified Version
Time Series Prediction: State-level Total Cost Trend Prediction
Model Comparison: Neural Network (MLP) vs Linear Regression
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
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LinearRegression
    from sklearn.neural_network import MLPRegressor
    from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
    from sklearn.ensemble import RandomForestRegressor
except ImportError as e:
    print(f"Installing required libraries...")
    os.system("pip install scikit-learn -q")
    print("Please re-run the script")
    sys.exit(1)


class TimeSeriesPredictor:
    """Time series prediction class"""
    
    def __init__(self, data):
        self.data = data
        self.scaler_X = StandardScaler()
        self.scaler_y = StandardScaler()
        self.nn_model = None
        self.lr_model = None
        self.rf_model = None
        self.feature_cols = []
        self.target_col = 'Total_Cost'  # Note: Column name after aggregation
        
        self.best_model_name = None
        self.best_model = None

    def prepare_data(self):
        """Data preparation and feature engineering"""
        print("\n" + "="*80)
        print("Feature Engineering for Time Series Prediction")
        print("="*80)
        
        # Aggregate data by state and year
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
        
        # Feature engineering
        print("\n✓ Creating features...")
        
        # Year feature
        state_yearly['Year_Norm'] = (state_yearly['Year'] - 2020) / 2
        
        # Calculate ratio features
        state_yearly['Cost_Per_Visit'] = state_yearly['Total_Cost'] / (state_yearly['Medicare_Visits'] + 1)
        state_yearly['Cost_Per_Institution'] = state_yearly['Total_Cost'] / (state_yearly['Institution_Count'] + 1)
        state_yearly['Profit_Margin'] = state_yearly['Net_Income'] / (state_yearly['Total_Cost'] + 1)
        
        # State encoding
        state_cost_avg = state_yearly.groupby('State')['Total_Cost'].mean()
        state_yearly['State_Cost_Level'] = state_yearly['State'].map(state_cost_avg)
        
        # Fill missing values
        state_yearly = state_yearly.fillna(0)
        
        self.prepared_data = state_yearly
        
        # Feature columns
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
        """Train models"""
        print("\n" + "="*80)
        print("Training Models")
        print("="*80)
        
        # Prepare data
        data = self.prepared_data.copy()
        X_raw = data[self.feature_cols].values
        y_raw= data[self.target_col].values
        
        # Standardize features and target variable
        X_scaled = self.scaler_X.fit_transform(X_raw)
        y_scaled = self.scaler_y.fit_transform(y_raw.reshape(-1, 1)).ravel()
        
        # Split dataset
        split_idx = int(len(X_raw) * 0.8)
        X_train, X_test = X_scaled[:split_idx], X_scaled[split_idx:]
        y_train, y_test = y_scaled[:split_idx], y_scaled[split_idx:]
        X_train_rf, X_test_rf=X_raw[:split_idx],X_raw[split_idx:]
        y_train_orig, y_test_orig = y_raw[:split_idx], y_raw[split_idx:]
        
        print(f"\n✓ Data split: Train={len(X_train)}, Test={len(X_test)}")
        
        # Train linear regression
        print("\n" + "-"*80)
        print("Training Linear Regression...")
        self.lr_model = LinearRegression()
        self.lr_model.fit(X_train, y_train)
        
        lr_pred_train_scaled = self.lr_model.predict(X_train)
        lr_pred_test_scaled = self.lr_model.predict(X_test)
        
        # Inverse transform predictions
        lr_pred_train_orig = self.scaler_y.inverse_transform(lr_pred_train_scaled.reshape(-1, 1)).ravel()
        lr_pred_test_orig = self.scaler_y.inverse_transform(lr_pred_test_scaled.reshape(-1, 1)).ravel()
        
        lr_results = {
            'train_rmse': np.sqrt(mean_squared_error(y_train_orig, lr_pred_train_orig)),
            'test_rmse': np.sqrt(mean_squared_error(y_test_orig, lr_pred_test_orig)),
            'train_mae': mean_absolute_error(y_train_orig, lr_pred_train_orig),
            'test_mae': mean_absolute_error(y_test_orig, lr_pred_test_orig),
            'train_r2': r2_score(y_train, lr_pred_train_scaled),
            'test_r2': r2_score(y_test, lr_pred_test_scaled),
            'predictions_train': lr_pred_train_orig,
            'predictions_test': lr_pred_test_orig,
            'y_train': y_train_orig,
            'y_test': y_test_orig,
            'model': self.lr_model
        }
        
        print(f"✓ Linear Regression - Test RMSE: ${lr_results['test_rmse']:,.2f}, R²: {lr_results['test_r2']:.4f}")

        # Random Forest - Optimized parameters to reduce overfitting
        print("\n" + "-"*80)
        print("Training Random Forest Regressor...")

        self.rf_model = RandomForestRegressor(
            n_estimators=50,            # Reduce number of trees：100→50（Reduce model complexity）
            max_depth=5,                # Reduce max depth：8→5（Stronger regularization）
            min_samples_split=10,       # Increase samples required for split：5→10（Prevent overfitting）
            min_samples_leaf=5,         # Increase minimum samples per leaf：2→5（More conservative）
            max_features='sqrt',        # Limit feature selection（Increase randomness, reduce overfitting）
            bootstrap=True,             # Use bootstrap sampling
            oob_score=True,             # Use out-of-bag error assessment（Additional validation）
            random_state=42,
            n_jobs=-1
        )
        self.rf_model.fit(X_train_rf,y_train_orig)
        
        # Output out-of-bag score（Out-of-Bag Score）for overfitting detection
        if hasattr(self.rf_model, 'oob_score_'):
            print(f"  OOB Score (R²): {self.rf_model.oob_score_:.4f}")

        rf_pred_train=self.rf_model.predict(X_train_rf)
        rf_pred_test=self.rf_model.predict(X_test_rf)

        rf_results={
            'train_rmse':np.sqrt(mean_squared_error(y_train_orig,rf_pred_train)),
            'test_rmse':np.sqrt(mean_squared_error(y_test_orig,rf_pred_test)),
            'train_mae':mean_absolute_error(y_train_orig,rf_pred_train),
            'test_mae':mean_absolute_error(y_test_orig,rf_pred_test),
            'train_r2':r2_score(y_train_orig,rf_pred_train),
            'test_r2':r2_score(y_test_orig,rf_pred_test),
            'predictions_train':rf_pred_train,
            'predictions_test':rf_pred_test,
            'y_train':y_train_orig,
            'y_test':y_test_orig,
            'model': self.rf_model
        }

        print(f"Random Forest - Test RMSE: ${lr_results['test_rmse']:,.2f}, R²: {lr_results['test_r2']:,.4f}")


        # Train neural network - Optimized parameters to reduce overfitting
        print("\n" + "-"*80)
        print("Training Neural Network (MLP)...")
        self.nn_model = MLPRegressor(
            hidden_layer_sizes=(32, 16),    # Reduce network size：(128,64,32)→(32,16)（Reduce complexity）
            activation='relu',
            solver='adam',
            alpha=0.01,                     # Strengthen L2 regularization：0.001→0.01（10times penalty）
            learning_rate='adaptive',       # Adaptive learning rate（More stable training）
            learning_rate_init=0.001,
            max_iter=500,                   # Reduce iterations：1000→500（Prevent overfitting）
            early_stopping=True,            # Keep early stopping
            validation_fraction=0.2,
            n_iter_no_change=30,            # More aggressive early stopping：50→30
            tol=1e-4,                       # Increase tolerance（Stop earlier）
            random_state=42,
            verbose=False
        )
        
        self.nn_model.fit(X_train, y_train)
        
        # Output training information
        if hasattr(self.nn_model, 'n_iter_'):
            print(f"  Converged after {self.nn_model.n_iter_} iterations")
        if hasattr(self.nn_model, 'best_loss_') and self.nn_model.best_loss_ is not None:
            print(f"  Best validation loss: {self.nn_model.best_loss_:.6f}")
        
        nn_pred_train = self.nn_model.predict(X_train)
        nn_pred_test = self.nn_model.predict(X_test)
        
        # Inverse transform predictions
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
            'y_test': y_test_orig,
            'model': self.nn_model
        }
        
        print(f"✓ Neural Network - Test RMSE: ${nn_results['test_rmse']:,.2f}, R²: {nn_results['test_r2']:.4f}")
        
        self.results = {'lr': lr_results, 'nn': nn_results, 'rf': rf_results}
        self.best_model_name = min(self.results.keys(), key=lambda k: self.results[k]['test_rmse'])
        self.best_model = self.results[self.best_model_name]['model']
        return self.results
    
    def predict_for_institution_types(self, grouped_df: pd.DataFrame) -> pd.DataFrame:
        """
        Use the already–trained best model to predict average total cost and
        average net income for each institution control type.

        Parameters
        ----------
        grouped_df : DataFrame
            One row per control type. It must contain at least:
            - 'Control_Type_Name'
            - 'Total_Cost'        : summed total cost over the period
            - 'Medicare_Visits'   : summed Medicare visits
            - 'Total_Episodes'    : summed episodes/visits
            - 'Institution_Count' : number of institutions in this type
            - 'Net_Income'        : summed net income over the period
            - 'Year'              : mean or representative year (e.g., 2021)

        Returns
        -------
        DataFrame with:
            Control_Type_Name
            Avg_Total_Cost_M         : actual average total cost (Million USD)
            Pred_Avg_Total_Cost_M    : predicted average total cost (Million USD)
            Avg_Net_Income_M         : actual average net income (Million USD)
            Pred_Avg_Net_Income_M    : predicted average net income (Million USD)
        """
        if self.best_model is None:
            raise RuntimeError("Models are not trained. Call train_models() first.")

        df = grouped_df.copy()

        # Feature engineering must be consistent with prepare_data()
        df['Year_Norm'] = (df['Year'] - 2020) / 2
        df['Cost_Per_Visit'] = df['Total_Cost'] / (df['Medicare_Visits'] + 1)
        df['Cost_Per_Institution'] = df['Total_Cost'] / (df['Institution_Count'] + 1)
        df['Profit_Margin'] = df['Net_Income'] / (df['Total_Cost'] + 1)

        # Approximate a "state-level cost" feature using average cost per institution
        df['State_Cost_Level'] = df['Total_Cost'] / (df['Institution_Count'] + 1)

        # Use the same feature order and scaler as during training
        X_new = df[self.feature_cols].values
        X_new_scaled = self.scaler_X.transform(X_new)

        # Predict and inverse-transform the target
        y_pred_scaled = self.best_model.predict(X_new_scaled)
        y_pred = self.scaler_y.inverse_transform(y_pred_scaled.reshape(-1, 1)).ravel()
        df['Pred_Total_Cost'] = y_pred

        # Convert to average per institution (Million USD)
        eps = 1e-9
        df['Avg_Total_Cost_M'] = df['Total_Cost'] / (df['Institution_Count'] + eps) / 1e6
        df['Pred_Avg_Total_Cost_M'] = df['Pred_Total_Cost'] / (df['Institution_Count'] + eps) / 1e6

        df['Avg_Net_Income_M'] = df['Net_Income'] / (df['Institution_Count'] + eps) / 1e6
        df['Pred_Total_Income'] = df['Pred_Total_Cost'] * df['Profit_Margin']
        df['Pred_Avg_Net_Income_M'] = df['Pred_Total_Income'] / (df['Institution_Count'] + eps) / 1e6

        return df[['Control_Type_Name',
                   'Avg_Total_Cost_M', 'Pred_Avg_Total_Cost_M',
                   'Avg_Net_Income_M', 'Pred_Avg_Net_Income_M']]

    def compare_models(self):
        """Compare models"""
        print("\n" + "="*80)
        print("MODEL COMPARISON")
        print("="*80)
        
        lr = self.results['lr']
        rf = self.results['rf']
        nn = self.results['nn']
        
        comparison = pd.DataFrame({
            'Metric': ['Train RMSE', 'Test RMSE', 'Train MAE', 'Test MAE', 'Train R²', 'Test R²'],
            'Linear Regression': [
                f"${lr['train_rmse']:,.2f}", f"${lr['test_rmse']:,.2f}",
                f"${lr['train_mae']:,.2f}", f"${lr['test_mae']:,.2f}",
                f"{lr['train_r2']:.4f}", f"{lr['test_r2']:.4f}"
            ],
            'Random Forest':[
                f"${rf['train_rmse']:,.2f}", f"${rf['test_rmse']:,.2f}",
                f"${rf['train_mae']:,.2f}", f"${rf['test_mae']:,.2f}",
                f"{rf['train_r2']:.4f}", f"{rf['test_r2']:.4f}"
            ],
            'Neural Network': [
                f"${nn['train_rmse']:,.2f}", f"${nn['test_rmse']:,.2f}",
                f"${nn['train_mae']:,.2f}", f"${nn['test_mae']:,.2f}",
                f"{nn['train_r2']:.4f}", f"{nn['test_r2']:.4f}"
            ],
            'Improvement(RF vs LR)': [
                '-', f"{((lr['test_rmse']-rf['test_rmse'])/lr['test_rmse']*100):+.2f}%",
                '-', f"{((lr['test_mae']-rf['test_mae'])/lr['test_mae']*100):+.2f}%",
                '-', f"{((rf['test_r2']-lr['test_r2'])/abs(lr['test_r2'])*100):+.2f}%"
            ],
            'Improvement(NN vs LR)': [
                '-', f"{((lr['test_rmse']-nn['test_rmse'])/lr['test_rmse']*100):+.2f}%",
                '-', f"{((lr['test_mae']-nn['test_mae'])/lr['test_mae']*100):+.2f}%",
                '-', f"{((nn['test_r2']-lr['test_r2'])/abs(lr['test_r2'])*100):+.2f}%"
            ]
        })
        
        print("\n" + comparison.to_string(index=False))
        
        print("\n" + "-"*80)
        #if nn['test_rmse'] < lr['test_rmse']:
        #    print(f"✓ Neural Network outperforms Linear Regression")
        #    print(f"  Better captures non-linear patterns")
        #else:
        #    print(f"✓ Linear Regression performs well")
        #    print(f"  Indicates linear relationships in data")

        test_rmse_list=[
            ('Linear Regression', lr['test_rmse']),
            ('Random Forest', rf['test_rmse']),
            ('Neural Network', nn['test_rmse'])
        ]

        best_name, best_rmse=min(test_rmse_list,key=lambda x: x[1])
        print(f"Best model by Test RMSE:{best_name}")
        print("(Lower RMSE indicates better predictive accuracy)")
        print("="*80)
        
        return comparison
    
    def visualize_results(self, output_dir='visualizations'):
        """Visualize results"""
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)
        
        print("\n" + "="*80)
        print("Generating Visualizations")
        print("="*80)
        
        lr = self.results['lr']
        rf = self.results['rf']
        nn = self.results['nn']
        
        fig, axes = plt.subplots(3, 3, figsize=(18, 16))
        fig.suptitle('Predictive Model Comparison: LR vs Random Forest vs Neural Network', 
                    fontsize=16, fontweight='bold')
        
        # ---------- 1. Linear Regression - Train ----------
        ax = axes[0, 0]
        ax.scatter(lr['y_train'], lr['predictions_train'], alpha=0.5, s=15)
        min_val = min(lr['y_train'].min(), lr['predictions_train'].min())
        max_val = max(lr['y_train'].max(), lr['predictions_train'].max())
        ax.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2)
        ax.set_title(f'Linear Regression - Train\nR² = {lr["train_r2"]:.4f}', fontweight='bold')
        ax.set_xlabel('Actual ($)')
        ax.set_ylabel('Predicted ($)')
        ax.grid(True, alpha=0.3)

        # ---------- 2. Linear Regression - Test ----------
        ax = axes[0, 1]
        ax.scatter(lr['y_test'], lr['predictions_test'], alpha=0.5, s=15, color='green')
        min_val = min(lr['y_test'].min(), lr['predictions_test'].min())
        max_val = max(lr['y_test'].max(), lr['predictions_test'].max())
        ax.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2)
        ax.set_title(f'Linear Regression - Test\nR² = {lr["test_r2"]:.4f}', fontweight='bold')
        ax.set_xlabel('Actual ($)')
        ax.set_ylabel('Predicted ($)')
        ax.grid(True, alpha=0.3)

        # ---------- 3. Random Forest - Train ----------
        ax = axes[0, 2]
        ax.scatter(rf['y_train'], rf['predictions_train'], alpha=0.5, s=15, color='tab:orange')
        min_val = min(rf['y_train'].min(), rf['predictions_train'].min())
        max_val = max(rf['y_train'].max(), rf['predictions_train'].max())
        ax.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2)
        ax.set_title(f'Random Forest - Train\nR² = {rf["train_r2"]:.4f}', fontweight='bold')
        ax.set_xlabel('Actual ($)')
        ax.set_ylabel('Predicted ($)')
        ax.grid(True, alpha=0.3)

        # ---------- 4. Random Forest - Test ----------
        ax = axes[1, 0]
        ax.scatter(rf['y_test'], rf['predictions_test'], alpha=0.5, s=15, color='tab:brown')
        min_val = min(rf['y_test'].min(), rf['predictions_test'].min())
        max_val = max(rf['y_test'].max(), rf['predictions_test'].max())
        ax.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2)
        ax.set_title(f'Random Forest - Test\nR² = {rf["test_r2"]:.4f}', fontweight='bold')
        ax.set_xlabel('Actual ($)')
        ax.set_ylabel('Predicted ($)')
        ax.grid(True, alpha=0.3)

        # ---------- 5. Neural Network - Train ----------
        ax = axes[1, 1]
        ax.scatter(nn['y_train'], nn['predictions_train'], alpha=0.5, s=15, color='purple')
        min_val = min(nn['y_train'].min(), nn['predictions_train'].min())
        max_val = max(nn['y_train'].max(), nn['predictions_train'].max())
        ax.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2)
        ax.set_title(f'Neural Network - Train\nR² = {nn["train_r2"]:.4f}', fontweight='bold')
        ax.set_xlabel('Actual ($)')
        ax.set_ylabel('Predicted ($)')
        ax.grid(True, alpha=0.3)

        # ---------- 6. Neural Network - Test ----------
        ax = axes[1, 2]
        ax.scatter(nn['y_test'], nn['predictions_test'], alpha=0.5, s=15, color='orange')
        min_val = min(nn['y_test'].min(), nn['predictions_test'].min())
        max_val = max(nn['y_test'].max(), nn['predictions_test'].max())
        ax.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2)
        ax.set_title(f'Neural Network - Test\nR² = {nn["test_r2"]:.4f}', fontweight='bold')
        ax.set_xlabel('Actual ($)')
        ax.set_ylabel('Predicted ($)')
        ax.grid(True, alpha=0.3)
        
        # 5. Performance comparison
        metrics = ['RMSE', 'MAE']
        lr_vals = [lr['test_rmse'], lr['test_mae']]
        rf_vals = [rf['test_rmse'], rf['test_mae']]
        nn_vals = [nn['test_rmse'], nn['test_mae']]
        
        x = np.arange(len(metrics))
        width=0.25
        axes[2,0].bar(x - width, lr_vals, width, label='Linear Regression', color='skyblue')
        axes[2,0].bar(x, rf_vals, width, label='Random Forest', color='Green')
        axes[2,0].bar(x + width, nn_vals, width, label='Neural Network', color='lightcoral')
        axes[2,0].set_xlabel('Metrics'); 
        axes[2,0].set_ylabel('Error ($)')
        axes[2,0].set_title('Performance Comparison', fontweight='bold')
        axes[2,0].set_xticks(x); 
        axes[2,0].set_xticklabels(metrics)
        axes[2,0].legend(); 
        axes[2,0].grid(True, alpha=0.3, axis='y')
        
        # 6. R² Comparison
        r2_labels = ['LR Train', 'LR Test',
             'RF Train', 'RF Test',
             'NN Train', 'NN Test']

        r2_vals = [
            lr['train_r2'], lr['test_r2'],
            rf['train_r2'], rf['test_r2'],
            nn['train_r2'], nn['test_r2']
        ]

        x = np.arange(len(r2_labels))

        ax = axes[2, 1]

        ax.bar(x, r2_vals)
        ax.set_title('R² Comparison (Train vs Test)', fontweight='bold')
        ax.set_ylabel('R² Score')

        ax.set_xticks(x)
        ax.set_xticklabels(r2_labels, rotation=45)

        ax.grid(True, alpha=0.3, axis='y')
        #models = ['LR Train', 'LR Test','RF Train','RF Test' 'NN Train', 'NN Test']
        #r2_vals = [lr['train_r2'], lr['test_r2'], rf['train_r2'], rf['test_r2'], nn['train_r2'], nn['test_r2']]
        #colors = ['lightblue', 'blue', 'lightcoral', 'red']
        #x=np.arange(len(models))
        #axes[1, 2].bar(x, r2_vals)
        #axes[1, 2].set_title('R² Score Comparison', fontweight='bold')
        #axes[1, 2].set_ylabel('R² Score')
        #axes[1, 2].set_xticks(x)
        #axes[1, 2].set_xticklabels(models, rotation=45)
        #axes[1, 2].grid(True, alpha=0.3, axis='y')
        

        axes[2, 2].axis('off')
        plt.tight_layout()
        
        save_path = output_path / '9_Predictive_Models_Comparison.png'
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"✓ Visualization saved: {save_path}")
        print("="*80)

def train_models_for_custom_target(df,feature_cols,target_col):
        predictor=TimeSeriesPredictor(df)

        predictor.prepared_data=df.copy()
        predictor.feature_cols=feature_cols
        predictor.target_col=target_col

        predictor.train_models()

        return predictor

def main():
    """Main function"""
    print("="*80)
    print("PREDICTIVE MODELING MODULE")
    print("Task: State Healthcare Cost Prediction")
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
    
    # Simple cleaning
    total_cols = len(combined.columns)
    missing_pct = (combined.isnull().sum(axis=1) / total_cols) * 100
    combined = combined[missing_pct <= 50].copy()  # Modified to 50% threshold, consistent with healthcare_analysis.py
    
    print(f"✓ Data loaded: {len(combined):,} records")
    
    # Create predictor
    predictor = TimeSeriesPredictor(combined)
    
    # Data preparation
    predictor.prepare_data()
    
    # Train models
    predictor.train_models()
    
    # Comparative analysis
    comparison_df = predictor.compare_models()
    
    # Visualization
    output_path = base_path / 'visualizations'
    predictor.visualize_results(output_path)
    
    # Save report
    report_path = output_path / 'model_comparison.txt'
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("="*80 + "\n")
        f.write("PREDICTIVE MODEL COMPARISON REPORT\n")
        f.write("="*80 + "\n\n")
        f.write(comparison_df.to_string(index=False))
        f.write("\n\n" + "="*80 + "\n")
        f.write("Models: Neural Network (MLP) vs Random Forest vs Linear Regression\n")
        f.write("Task: State-level Healthcare Cost Prediction\n")
        f.write("="*80 + "\n")
    
    print(f"\n✓ Report saved: {report_path}")
    
    print("\n" + "="*80)
    print("PREDICTIVE MODELING COMPLETED!")
    print("="*80)


if __name__ == "__main__":
    main()

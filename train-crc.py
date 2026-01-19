import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import GroupKFold, cross_validate, RandomizedSearchCV, train_test_split
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, ExtraTreesRegressor
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import lightgbm as lgb
import xgboost as xgb
from sklearn.neural_network import MLPRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.svm import SVR
from sklearn.neighbors import KNeighborsRegressor
from sklearn.base import BaseEstimator, RegressorMixin
import os
import joblib
import warnings
warnings.filterwarnings('ignore')

# 创建结果保存目录
result_dir = " "
external_validation_dir = os.path.join(result_dir, "external_validation")
os.makedirs(result_dir, exist_ok=True)
os.makedirs(external_validation_dir, exist_ok=True)

class ElsevierStyle:
    """Elsevier style plotting settings"""
    
    @staticmethod
    def set_style():
        """Set Elsevier style"""
        plt.rcParams.update({
            'font.family': 'Times New Roman',
            'font.size': 11,
            'axes.labelsize': 11,
            'axes.titlesize': 12,
            'axes.linewidth': 0.8,
            'axes.edgecolor': 'black',
            'axes.spines.top': True,
            'axes.spines.right': True,
            'axes.spines.bottom': True,
            'axes.spines.left': True,
            'grid.linewidth': 0.2,
            'grid.alpha': 0.7,
            'xtick.direction': 'in',
            'ytick.direction': 'in',
            'xtick.labelsize': 10,
            'ytick.labelsize': 10,
            'legend.fontsize': 9,
            'legend.frameon': True,
            'legend.framealpha': 0.8,
            'figure.dpi': 300,
            'savefig.dpi': 300,
            'savefig.bbox': 'tight',
            'savefig.pad_inches': 0.1,
            'savefig.format': 'svg'  # 只保存为SVG格式
        })
    
    @staticmethod
    def get_colors():
        """Elsevier professional color scheme"""
        return [
            '#1F77B4', '#FF7F0E', '#2CA02C', '#D62728', '#9467BD',
            '#8C564B', '#E377C2', '#7F7F7F', '#BCBD22', '#17BECF',
            '#FFD700', '#32CD32', '#8A2BE2', '#FF4500', '#00CED1',
            '#FF69B4', '#20B2AA', '#800080', '#B22222', '#228B22'
        ]
    
    @staticmethod
    def create_figure(figsize=(6, 5)):
        """Create Elsevier style figure"""
        ElsevierStyle.set_style()
        fig, ax = plt.subplots(figsize=figsize)
        return fig, ax

class InhibitionRatePredictor:
    """Inhibition Rate Prediction Model Class"""
    
    def __init__(self, result_dir):
        self.result_dir = result_dir
        self.external_validation_dir = os.path.join(result_dir, "external_validation")
        os.makedirs(self.external_validation_dir, exist_ok=True)
        self.models = {}
        self.colors = ElsevierStyle.get_colors()
        self.has_test_set = False
        
    def load_and_split_data(self, file_path, test_size=0.2, random_state=42):
        """Load data and split into train/test sets by mixture_id
        
        Parameters:
        -----------
        file_path : str
            Path to the CSV file
        test_size : float, default=0.2
            Proportion of mixtures to include in test set
        random_state : int, default=42
            Random seed for reproducibility
            
        Note:
        -----
        Assumes CSV format:
        - First column: mixture_id (groups)
        - Last column: inhibition_rate (target variable)
        - Middle columns: features
        """
        print("Loading data...")
        self.data = pd.read_csv(file_path)
        print(f"Data shape: {self.data.shape}")
        print(f"Columns: {list(self.data.columns)}")
        
        # Identify columns based on position
        group_column = self.data.columns[0]  # First column is mixture_id
        target_column = self.data.columns[-1]  # Last column is inhibition_rate
        feature_columns = list(self.data.columns[1:-1])  # All columns between first and last
        
        print(f"\nColumn identification:")
        print(f"Group column: {group_column}")
        print(f"Target column: {target_column}")
        print(f"Number of features: {len(feature_columns)}")
        print(f"Feature columns: {feature_columns}")
        
        # Process features and target variable
        X = self.data[feature_columns]
        y = self.data[target_column]
        groups = self.data[group_column]
        
        # Get unique mixture IDs for splitting
        unique_mixtures = self.data[group_column].unique()
        print(f"Total unique mixtures: {len(unique_mixtures)}")
        
        # Split mixtures into train and test
        train_mixtures, test_mixtures = train_test_split(
            unique_mixtures, 
            test_size=test_size, 
            random_state=random_state
        )
        
        # Create train/test masks based on mixture IDs
        train_mask = self.data[group_column].isin(train_mixtures)
        test_mask = self.data[group_column].isin(test_mixtures)
        
        # Split the data
        self.X_train = X[train_mask]
        self.X_test = X[test_mask]
        self.y_train = y[train_mask]
        self.y_test = y[test_mask]
        self.groups_train = groups[train_mask]
        self.groups_test = groups[test_mask]
        
        # Store column information for reference
        self.group_column = group_column
        self.target_column = target_column
        self.feature_columns = feature_columns
        
        # Store full dataset for reference
        self.X = X
        self.y = y
        self.groups = groups
        
        print(f"\nData split summary:")
        print(f"Training set: {len(self.X_train)} samples, {len(train_mixtures)} mixtures")
        print(f"Test set: {len(self.X_test)} samples, {len(test_mixtures)} mixtures")
        print(f"Train/Test ratio: {len(self.X_train)/len(X):.2f}/{len(self.X_test)/len(X):.2f}")
        
        self.has_test_set = True
        return self.X_train, self.X_test, self.y_train, self.y_test, self.groups_train, self.groups_test
    
    def create_models(self):
        """Create machine learning models with Pipeline to prevent data leakage"""
        self.models = {
            'Random Forest': Pipeline([
                ('scaler', StandardScaler()),
                ('model', RandomForestRegressor(
                    n_estimators=50,
                    max_depth=5,
                    min_samples_split=10,
                    min_samples_leaf=5,
                    max_features=0.5,
                    bootstrap=True,
                    random_state=42,
                    n_jobs=-1
                ))
            ]),
            'Gradient Boosting': Pipeline([
                ('scaler', StandardScaler()),
                ('model', GradientBoostingRegressor(
                    n_estimators=80,
                    max_depth=4,
                    learning_rate=0.03,
                    subsample=0.6,
                    min_samples_split=10,
                    min_samples_leaf=5,
                    random_state=42
                ))
            ]),
            'LightGBM': Pipeline([
                ('scaler', StandardScaler()),
                ('model', lgb.LGBMRegressor(
                    n_estimators=80,
                    max_depth=5,
                    learning_rate=0.03,
                    subsample=0.6,
                    colsample_bytree=0.6,
                    reg_alpha=0.2,
                    reg_lambda=0.2,
                    random_state=42,
                    n_jobs=-1
                ))
            ]),
            'Extra Trees': Pipeline([
                ('scaler', StandardScaler()),
                ('model', ExtraTreesRegressor(
                    n_estimators=80,
                    max_depth=8,
                    min_samples_split=10,
                    min_samples_leaf=5,
                    max_features=0.6,
                    bootstrap=True,
                    random_state=42,
                    n_jobs=-1
                ))
            ]),
            'XGBoost': Pipeline([
                ('scaler', StandardScaler()),
                ('model', xgb.XGBRegressor(
                    n_estimators=80,
                    max_depth=5,
                    learning_rate=0.03,
                    subsample=0.6,
                    colsample_bytree=0.6,
                    reg_alpha=0.2,
                    reg_lambda=0.2,
                    random_state=42,
                    n_jobs=-1
                ))
            ]),
            'BRNN (MLP)': Pipeline([
                ('scaler', StandardScaler()),
                ('model', MLPRegressor(
                    hidden_layer_sizes=(100, 50),
                    activation='relu',
                    solver='adam',
                    alpha=0.001,
                    batch_size=32,
                    learning_rate='adaptive',
                    max_iter=500,
                    random_state=42,
                    early_stopping=True,
                    validation_fraction=0.1
                ))
            ]),
            'HistGBM': Pipeline([
                ('scaler', StandardScaler()),
                ('model', HistGradientBoostingRegressor(
                    max_iter=100,
                    max_depth=5,
                    learning_rate=0.03,
                    min_samples_leaf=5,
                    l2_regularization=0.2,
                    random_state=42
                ))
            ]),
            # 新增模型
            'LASSO': Pipeline([
                ('scaler', StandardScaler()),
                ('model', Lasso(
                    alpha=0.01,
                    random_state=42,
                    max_iter=10000
                ))
            ]),
            'Elastic Net': Pipeline([
                ('scaler', StandardScaler()),
                ('model', ElasticNet(
                    alpha=0.01,
                    l1_ratio=0.5,
                    random_state=42,
                    max_iter=10000
                ))
            ]),
            'SVR': Pipeline([
                ('scaler', StandardScaler()),
                ('model', SVR(
                    kernel='rbf',
                    C=1.0,
                    epsilon=0.1
                ))
            ]),
            'Extremely Randomized Trees': Pipeline([
                ('scaler', StandardScaler()),
                ('model', ExtraTreesRegressor(
                    n_estimators=100,
                    max_depth=None,
                    min_samples_split=2,
                    min_samples_leaf=1,
                    max_features=1.0,
                    bootstrap=False,
                    random_state=42,
                    n_jobs=-1
                ))
            ]),
            'Linear Regression': Pipeline([
                ('scaler', StandardScaler()),
                ('model', LinearRegression(
                    n_jobs=-1
                ))
            ]),
            'KNN': Pipeline([
                ('scaler', StandardScaler()),
                ('model', KNeighborsRegressor(
                    n_neighbors=5,
                    weights='uniform',
                    algorithm='auto',
                    leaf_size=30,
                    p=2,
                    metric='minkowski'
                ))
            ])
        }
        return self.models
    
    def hyperparameter_tuning(self, model_name, pipeline, param_distributions, n_iter=15):
        """Hyperparameter tuning using only training data"""
        print(f"Performing hyperparameter tuning for {model_name}...")
        
        if not self.has_test_set:
            raise ValueError("Please split data first using load_and_split_data()")
        
        # Use grouped cross-validation for random search
        group_kfold = GroupKFold(n_splits=3)
        
        # Add 'model__' prefix to parameter names for pipeline
        param_distributions_prefixed = {}
        for param, values in param_distributions.items():
            param_distributions_prefixed[f'model__{param}'] = values
        
        random_search = RandomizedSearchCV(
            pipeline, 
            param_distributions_prefixed,
            n_iter=n_iter,
            cv=group_kfold,
            scoring='r2',
            n_jobs=-1,
            random_state=42
        )
        
        # Perform random search on training data only
        random_search.fit(self.X_train, self.y_train, groups=self.groups_train)
        
        print(f"{model_name} best parameters: {random_search.best_params_}")
        print(f"{model_name} best R²: {random_search.best_score_:.4f}")
        
        return random_search.best_estimator_
    
    def optimize_all_models(self):
        """Perform hyperparameter optimization for all models using training data"""
        print("\nStarting hyperparameter optimization...")
        
        if not self.has_test_set:
            raise ValueError("Please split data first using load_and_split_data()")
        
        # Define hyperparameter search spaces for each model (with pipeline prefix)
        param_spaces = {
            'Random Forest': {
                'n_estimators': [40, 60, 80],
                'max_depth': [6, 8, 10],
                'min_samples_split': [8, 10, 12],
                'min_samples_leaf': [4, 5, 6],
                'max_features': [0.5, 0.6, 0.7]
            },
            'Gradient Boosting': {
                'n_estimators': [60, 80, 100],
                'max_depth': [3, 4, 5],
                'learning_rate': [0.02, 0.03, 0.05],
                'subsample': [0.5, 0.6, 0.7],
                'min_samples_split': [8, 10, 12],
                'min_samples_leaf': [4, 5, 6]
            },
            'LightGBM': {
                'n_estimators': [60, 80, 100],
                'max_depth': [4, 5, 6],
                'learning_rate': [0.02, 0.03, 0.05],
                'subsample': [0.5, 0.6, 0.7],
                'colsample_bytree': [0.5, 0.6, 0.7],
                'reg_alpha': [0.1, 0.2, 0.3],
                'reg_lambda': [0.1, 0.2, 0.3]
            },
            'Extra Trees': {
                'n_estimators': [60, 80, 100],
                'max_depth': [6, 8, 10],
                'min_samples_split': [8, 10, 12],
                'min_samples_leaf': [4, 5, 6],
                'max_features': [0.5, 0.6, 0.7]
            },
            'XGBoost': {
                'n_estimators': [60, 80, 100],
                'max_depth': [4, 5, 6],
                'learning_rate': [0.02, 0.03, 0.05],
                'subsample': [0.5, 0.6, 0.7],
                'colsample_bytree': [0.5, 0.6, 0.7],
                'reg_alpha': [0.1, 0.2, 0.3],
                'reg_lambda': [0.1, 0.2, 0.3],
                'gamma': [0, 0.1, 0.2]
            },
            'BRNN (MLP)': {
                'hidden_layer_sizes': [(50,), (100,), (50, 25), (100, 50)],
                'alpha': [0.0001, 0.001, 0.01],
                'batch_size': [16, 32, 64],
                'learning_rate_init': [0.001, 0.01, 0.1]
            },
            'HistGBM': {
                'max_iter': [80, 100, 120],
                'max_depth': [3, 4, 5],
                'learning_rate': [0.02, 0.03, 0.05],
                'min_samples_leaf': [4, 5, 6],
                'l2_regularization': [0.1, 0.2, 0.3]
            },
            # 新增模型的参数空间
            'LASSO': {
                'alpha': [0.001, 0.01, 0.1, 1.0, 10.0],
                'max_iter': [5000, 10000, 15000],
                'selection': ['cyclic', 'random']
            },
            'Elastic Net': {
                'alpha': [0.001, 0.01, 0.1, 1.0, 10.0],
                'l1_ratio': [0.1, 0.3, 0.5, 0.7, 0.9],
                'max_iter': [5000, 10000, 15000],
                'selection': ['cyclic', 'random']
            },
            'SVR': {
                'C': [0.1, 1.0, 10.0, 100.0],
                'epsilon': [0.01, 0.1, 0.5, 1.0],
                'kernel': ['rbf', 'linear', 'poly'],
                'gamma': ['scale', 'auto', 0.01, 0.1, 1.0]
            },
            'Extremely Randomized Trees': {
                'n_estimators': [50, 100, 150, 200],
                'max_depth': [None, 10, 20, 30],
                'min_samples_split': [2, 5, 10],
                'min_samples_leaf': [1, 2, 4],
                'max_features': [0.5, 0.7, 1.0],
                'bootstrap': [False, True]
            },
            'KNN': {
                'n_neighbors': [3, 5, 7, 9, 11],
                'weights': ['uniform', 'distance'],
                'algorithm': ['auto', 'ball_tree', 'kd_tree', 'brute'],
                'leaf_size': [20, 30, 40, 50],
                'p': [1, 2]
            }
        }
        
        optimized_models = {}
        
        for model_name, pipeline in self.models.items():
            if model_name in param_spaces:
                optimized_model = self.hyperparameter_tuning(
                    model_name, pipeline, param_spaces[model_name], n_iter=12
                )
                optimized_models[model_name] = optimized_model
            else:
                optimized_models[model_name] = pipeline
        
        self.models = optimized_models
        return optimized_models
    
    def train_and_evaluate(self):
        """Train models on training data and evaluate on test data"""
        print("\nStarting model training and evaluation...")
        
        if not self.has_test_set:
            raise ValueError("Please split data first using load_and_split_data()")
        
        # Use GroupKFold for cross-validation on training data
        group_kfold = GroupKFold(n_splits=5)
        results = {}
        
        for model_name, pipeline in self.models.items():
            print(f"\nTraining {model_name}...")
            
            # Cross-validation on training data
            cv_results = cross_validate(
                pipeline, self.X_train, self.y_train, 
                groups=self.groups_train,
                cv=group_kfold,
                scoring=['r2', 'neg_mean_squared_error', 'neg_mean_absolute_error'],
                return_train_score=True,
                return_estimator=True,
                n_jobs=-1
            )
            
            # Calculate cross-validation metrics
            cv_metrics = {
                'cv_r2_mean': cv_results['test_r2'].mean(),
                'cv_r2_std': cv_results['test_r2'].std(),
                'cv_rmse_mean': np.sqrt(-cv_results['test_neg_mean_squared_error']).mean(),
                'cv_rmse_std': np.sqrt(-cv_results['test_neg_mean_squared_error']).std(),
                'cv_mae_mean': (-cv_results['test_neg_mean_absolute_error']).mean(),
                'cv_mae_std': (-cv_results['test_neg_mean_absolute_error']).std(),
                'train_r2_mean': cv_results['train_r2'].mean(),
                'train_rmse_mean': np.sqrt(-cv_results['train_neg_mean_squared_error']).mean(),
                'overfitting_gap': cv_results['train_r2'].mean() - cv_results['test_r2'].mean()
            }
            
            # Train final model on full training data
            final_model = pipeline.fit(self.X_train, self.y_train)
            
            # Evaluate on training data (full training set)
            y_train_pred = final_model.predict(self.X_train)
            train_r2 = r2_score(self.y_train, y_train_pred)
            train_rmse = np.sqrt(mean_squared_error(self.y_train, y_train_pred))
            train_mae = mean_absolute_error(self.y_train, y_train_pred)
            train_mse = mean_squared_error(self.y_train, y_train_pred)
            
            # Evaluate on test data
            y_test_pred = final_model.predict(self.X_test)
            test_r2 = r2_score(self.y_test, y_test_pred)
            test_rmse = np.sqrt(mean_squared_error(self.y_test, y_test_pred))
            test_mae = mean_absolute_error(self.y_test, y_test_pred)
            test_mse = mean_squared_error(self.y_test, y_test_pred)
            
            results[model_name] = {
                'model': final_model,
                'cv_metrics': cv_metrics,
                'train_metrics': {
                    'train_r2': train_r2,
                    'train_rmse': train_rmse,
                    'train_mae': train_mae,
                    'train_mse': train_mse
                },
                'test_metrics': {
                    'test_r2': test_r2,
                    'test_rmse': test_rmse,
                    'test_mae': test_mae,
                    'test_mse': test_mse
                },
                'cv_estimators': cv_results['estimator'],
                'y_train_pred': y_train_pred,
                'y_test_pred': y_test_pred
            }
            
            print(f"{model_name} CV R²: {cv_metrics['cv_r2_mean']:.4f} ± {cv_metrics['cv_r2_std']:.4f}")
            print(f"{model_name} Train R²: {train_r2:.4f}")
            print(f"{model_name} Test R²: {test_r2:.4f}")
            print(f"{model_name} Overfitting gap: {cv_metrics['overfitting_gap']:.4f}")
        
        self.results = results
        return results
    
    def save_plot(self, filename):
        """Save plot in SVG format only"""
        plt.savefig(f'{self.result_dir}/{filename}.svg', 
                   dpi=300, bbox_inches='tight', format='svg')
    
    def plot_model_comparison(self):
        """Plot model comparison including test set performance"""
        ElsevierStyle.set_style()
        
        # Prepare data
        model_names = list(self.results.keys())
        cv_r2_scores = [self.results[name]['cv_metrics']['cv_r2_mean'] for name in model_names]
        test_r2_scores = [self.results[name]['test_metrics']['test_r2'] for name in model_names]
        cv_rmse_scores = [self.results[name]['cv_metrics']['cv_rmse_mean'] for name in model_names]
        test_rmse_scores = [self.results[name]['test_metrics']['test_rmse'] for name in model_names]
        
        # Create comparison plot with 2 rows and 2 columns for better organization
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(18, 12))
        
        # R² comparison
        x = np.arange(len(model_names))
        width = 0.35
        
        bars1 = ax1.bar(x - width/2, cv_r2_scores, width, label='CV R²', 
                       color=self.colors[0], alpha=0.8)
        bars2 = ax1.bar(x + width/2, test_r2_scores, width, label='Test R²', 
                       color=self.colors[1], alpha=0.8)
        
        ax1.set_ylabel('R² Score', fontsize=12)
        ax1.set_xticks(x)
        ax1.set_xticklabels(model_names, rotation=45, ha='right', fontsize=10)
        ax1.legend(fontsize=11)
        ax1.set_ylim(0, 1.0)
        ax1.grid(True, alpha=0.3)
        ax1.set_title('Model Comparison: R² Scores', fontsize=14, fontweight='bold')
        
        # Add values on bars
        for bars in [bars1, bars2]:
            for bar in bars:
                height = bar.get_height()
                ax1.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                        f'{height:.3f}', ha='center', va='bottom', fontsize=9)
        
        # RMSE comparison
        bars3 = ax2.bar(x - width/2, cv_rmse_scores, width, label='CV RMSE', 
                       color=self.colors[2], alpha=0.8)
        bars4 = ax2.bar(x + width/2, test_rmse_scores, width, label='Test RMSE', 
                       color=self.colors[3], alpha=0.8)
        
        ax2.set_ylabel('RMSE', fontsize=12)
        ax2.set_xticks(x)
        ax2.set_xticklabels(model_names, rotation=45, ha='right', fontsize=10)
        ax2.legend(fontsize=11)
        ax2.grid(True, alpha=0.3)
        ax2.set_title('Model Comparison: RMSE Scores', fontsize=14, fontweight='bold')
        
        # Add values on bars
        for bars in [bars3, bars4]:
            for bar in bars:
                height = bar.get_height()
                ax2.text(bar.get_x() + bar.get_width()/2., height + 0.005,
                        f'{height:.3f}', ha='center', va='bottom', fontsize=9)
        
        # MAE comparison
        cv_mae_scores = [self.results[name]['cv_metrics']['cv_mae_mean'] for name in model_names]
        test_mae_scores = [self.results[name]['test_metrics']['test_mae'] for name in model_names]
        
        bars5 = ax3.bar(x - width/2, cv_mae_scores, width, label='CV MAE', 
                       color=self.colors[4], alpha=0.8)
        bars6 = ax3.bar(x + width/2, test_mae_scores, width, label='Test MAE', 
                       color=self.colors[5], alpha=0.8)
        
        ax3.set_ylabel('MAE', fontsize=12)
        ax3.set_xticks(x)
        ax3.set_xticklabels(model_names, rotation=45, ha='right', fontsize=10)
        ax3.legend(fontsize=11)
        ax3.grid(True, alpha=0.3)
        ax3.set_title('Model Comparison: MAE Scores', fontsize=14, fontweight='bold')
        
        # Add values on bars
        for bars in [bars5, bars6]:
            for bar in bars:
                height = bar.get_height()
                ax3.text(bar.get_x() + bar.get_width()/2., height + 0.005,
                        f'{height:.3f}', ha='center', va='bottom', fontsize=9)
        
        # Overfitting gap comparison
        overfitting_gaps = [self.results[name]['cv_metrics']['overfitting_gap'] for name in model_names]
        
        bars7 = ax4.bar(x, overfitting_gaps, width, color=self.colors[6], alpha=0.8)
        
        ax4.set_ylabel('Overfitting Gap (Train R² - CV R²)', fontsize=12)
        ax4.set_xticks(x)
        ax4.set_xticklabels(model_names, rotation=45, ha='right', fontsize=10)
        ax4.grid(True, alpha=0.3)
        ax4.set_title('Model Comparison: Overfitting Gap', fontsize=14, fontweight='bold')
        ax4.axhline(y=0, color='black', linestyle='-', linewidth=1)
        
        # Add values on bars
        for bar in bars7:
            height = bar.get_height()
            ax4.text(bar.get_x() + bar.get_width()/2., height + 0.001 if height >= 0 else height - 0.01,
                    f'{height:.3f}', ha='center', va='bottom' if height >= 0 else 'top', fontsize=9)
        
        plt.tight_layout()
        self.save_plot('model_comparison_with_test')
        plt.show()
    
    def plot_model_performance_heatmap(self):
        """Create a heatmap visualization of model performance metrics"""
        ElsevierStyle.set_style()
        
        # Prepare data
        model_names = list(self.results.keys())
        
        # Create performance matrix
        performance_data = []
        for model_name in model_names:
            result = self.results[model_name]
            performance_data.append([
                result['test_metrics']['test_r2'],
                result['test_metrics']['test_rmse'],
                result['test_metrics']['test_mae'],
                result['cv_metrics']['cv_r2_mean'],
                result['cv_metrics']['overfitting_gap']
            ])
        
        performance_matrix = np.array(performance_data)
        
        # Create heatmap
        fig, ax = ElsevierStyle.create_figure((14, 8))
        
        # Define metric names
        metric_names = ['Test R²', 'Test RMSE', 'Test MAE', 'CV R²', 'Overfitting Gap']
        
        # Create heatmap
        im = ax.imshow(performance_matrix, cmap='RdYlGn', aspect='auto')
        
        # Set ticks and labels
        ax.set_xticks(np.arange(len(metric_names)))
        ax.set_yticks(np.arange(len(model_names)))
        ax.set_xticklabels(metric_names, fontsize=11)
        ax.set_yticklabels(model_names, fontsize=11)
        
        # Rotate the tick labels for better display
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
        
        # Add text annotations
        for i in range(len(model_names)):
            for j in range(len(metric_names)):
                text = ax.text(j, i, f'{performance_matrix[i, j]:.3f}',
                             ha="center", va="center", color="black", fontsize=10)
        
        ax.set_title("Model Performance Heatmap", fontsize=14, fontweight='bold', pad=20)
        fig.colorbar(im, ax=ax)
        plt.tight_layout()
        self.save_plot('model_performance_heatmap')
        plt.show()
    
    def plot_prediction_vs_actual(self, model_name, dataset='test'):
        """Plot predicted vs actual values for training or test set"""
        model = self.results[model_name]['model']
        
        if dataset == 'train':
            X_plot = self.X_train
            y_plot = self.y_train
            # Check if concentration column exists in the data
            if 'concentration' in self.data.columns:
                concentrations = self.data.loc[self.X_train.index, 'concentration']
            else:
                # Use the first feature if concentration column doesn't exist
                concentrations = self.data.loc[self.X_train.index, self.feature_columns[0]]
        else:
            X_plot = self.X_test
            y_plot = self.y_test
            if 'concentration' in self.data.columns:
                concentrations = self.data.loc[self.X_test.index, 'concentration']
            else:
                concentrations = self.data.loc[self.X_test.index, self.feature_columns[0]]
        
        y_pred = model.predict(X_plot)
        
        fig, ax = ElsevierStyle.create_figure((7, 6))
        
        # Create scatter plot colored by concentration
        scatter = ax.scatter(y_plot, y_pred, c=concentrations, alpha=0.7, 
                           s=30, cmap='viridis')
        
        # Add colorbar
        cbar = plt.colorbar(scatter, ax=ax)
        cbar.set_label('Concentration' if 'concentration' in self.data.columns else self.feature_columns[0], 
                      rotation=270, labelpad=15)
        
        # Add perfect prediction line
        max_val = max(y_plot.max(), y_pred.max())
        min_val = min(y_plot.min(), y_pred.min())
        ax.plot([min_val, max_val], [min_val, max_val], 'r--', alpha=0.8, 
                linewidth=2, label='Perfect Prediction')
        
        # Calculate metrics
        r2 = r2_score(y_plot, y_pred)
        rmse = np.sqrt(mean_squared_error(y_plot, y_pred))
        mae = mean_absolute_error(y_plot, y_pred)
        mse = mean_squared_error(y_plot, y_pred)
        
        # Add metrics text
        textstr = f'R² = {r2:.4f}\nRMSE = {rmse:.4f}\nMAE = {mae:.4f}\nMSE = {mse:.4f}'
        props = dict(boxstyle='round', facecolor='wheat', alpha=0.8)
        ax.text(0.05, 0.95, textstr, transform=ax.transAxes, fontsize=11,
                verticalalignment='top', bbox=props)
        
        ax.set_xlabel('Actual Inhibition Rate', fontweight='bold')
        ax.set_ylabel('Predicted Inhibition Rate', fontweight='bold')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        self.save_plot(f'{model_name}_prediction_vs_actual_{dataset}')
        plt.show()
        
        return r2, rmse, mae, mse
    
    def plot_feature_importance(self, model_name):
        """Plot feature importance for models that support it"""
        model = self.results[model_name]['model']
        actual_model = model.named_steps['model']
        
        # 尝试不同的特征重要性属性名称
        feature_importance = None
        
        # 尝试常见的特征重要性属性
        for attr_name in ['feature_importances_', 'feature_importance_', 'coef_']:
            if hasattr(actual_model, attr_name):
                try:
                    if attr_name == 'coef_':
                        # 对于系数，使用绝对值
                        coef = getattr(actual_model, attr_name)
                        if coef.ndim == 1:
                            feature_importance = np.abs(coef)
                        else:
                            feature_importance = np.mean(np.abs(coef), axis=0)
                    else:
                        feature_importance = getattr(actual_model, attr_name)
                    print(f"Found feature importance using attribute: {attr_name}")
                    break
                except Exception as e:
                    print(f"Error accessing {attr_name}: {e}")
                    continue
        
        if feature_importance is not None and len(feature_importance) > 0:
            if len(feature_importance) != len(self.feature_columns):
                print(f"Warning: Feature importance length ({len(feature_importance)}) doesn't match number of features ({len(self.feature_columns)})")
                if len(feature_importance) > len(self.feature_columns):
                    feature_importance = feature_importance[:len(self.feature_columns)]
                else:
                    feature_importance = np.pad(feature_importance, (0, len(self.feature_columns) - len(feature_importance)))
            
            # 创建特征重要性DataFrame
            importance_df = pd.DataFrame({
                'feature': self.feature_columns,
                'importance': feature_importance
            }).sort_values('importance', ascending=True)
            
            # 绘制图形
            fig, ax = ElsevierStyle.create_figure((9, 6))
            bars = ax.barh(importance_df['feature'], importance_df['importance'], 
                          color=self.colors[0], alpha=0.8, height=0.7)
            
            ax.set_xlabel('Feature Importance', fontweight='bold')
            ax.set_title(f'Feature Importance - {model_name}', fontweight='bold')
            ax.grid(True, alpha=0.3, axis='x')
            
            # 在条形图上添加数值
            for bar in bars:
                width = bar.get_width()
                ax.text(width + 0.001, bar.get_y() + bar.get_height()/2, 
                       f'{width:.4f}', ha='left', va='center', fontsize=10)
            
            plt.tight_layout()
            self.save_plot(f'{model_name}_feature_importance')
            plt.show()
        else:
            print(f"Feature importance not available for {model_name}")
            # 为不支持特征重要性的模型创建占位图
            fig, ax = ElsevierStyle.create_figure((9, 6))
            ax.text(0.5, 0.5, f'Feature Importance\nNot Available for {model_name}', 
                   ha='center', va='center', fontsize=12)
            ax.set_xlabel('')
            ax.set_ylabel('')
            ax.set_xticks([])
            ax.set_yticks([])
            plt.tight_layout()
            self.save_plot(f'{model_name}_feature_importance_not_available')
            plt.show()
    
    def plot_residuals(self, model_name, dataset='test'):
        """Plot residual analysis for training or test set"""
        model = self.results[model_name]['model']
        
        if dataset == 'train':
            X_plot = self.X_train
            y_plot = self.y_train
            # Check if concentration column exists
            if 'concentration' in self.data.columns:
                concentrations = self.data.loc[self.X_train.index, 'concentration']
            else:
                concentrations = self.data.loc[self.X_train.index, self.feature_columns[0]]
        else:
            X_plot = self.X_test
            y_plot = self.y_test
            if 'concentration' in self.data.columns:
                concentrations = self.data.loc[self.X_test.index, 'concentration']
            else:
                concentrations = self.data.loc[self.X_test.index, self.feature_columns[0]]
        
        y_pred = model.predict(X_plot)
        residuals = y_plot - y_pred
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
        ElsevierStyle.set_style()
        
        # Residuals vs predicted values
        scatter = ax1.scatter(y_pred, residuals, c=concentrations, 
                            alpha=0.6, s=20, cmap='coolwarm')
        ax1.axhline(y=0, color='red', linestyle='--', alpha=0.8, linewidth=2)
        ax1.set_xlabel('Predicted Values', fontweight='bold')
        ax1.set_ylabel('Residuals', fontweight='bold')
        ax1.grid(True, alpha=0.3)
        
        # Add colorbar
        cbar = plt.colorbar(scatter, ax=ax1)
        cbar.set_label('Concentration' if 'concentration' in self.data.columns else self.feature_columns[0], 
                      rotation=270, labelpad=15)
        
        # Residual distribution
        n, bins, patches = ax2.hist(residuals, bins=30, alpha=0.7, 
                                  color=self.colors[1], edgecolor='black')
        ax2.set_xlabel('Residuals', fontweight='bold')
        ax2.set_ylabel('Frequency', fontweight='bold')
        ax2.grid(True, alpha=0.3)
        
        # Add normal distribution curve
        from scipy.stats import norm
        mu, std = norm.fit(residuals)
        x = np.linspace(residuals.min(), residuals.max(), 100)
        p = norm.pdf(x, mu, std)
        ax2.plot(x, p * len(residuals) * (bins[1] - bins[0]), 'r-', linewidth=2, 
                label=f'Normal Distribution\nμ={mu:.3f}\nσ={std:.3f}')
        ax2.legend()
        
        plt.tight_layout()
        self.save_plot(f'{model_name}_residuals_{dataset}')
        plt.show()

    def plot_time_concentration_analysis(self):
        """Plot analysis of time and concentration effects on inhibition rate"""
        ElsevierStyle.set_style()
        
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(14, 10))
        
        # Check if 'time' column exists
        if 'time' in self.data.columns:
            # 1. Inhibition rate distribution by time points
            time_data = [self.data[self.data['time'] == t][self.target_column] 
                        for t in sorted(self.data['time'].unique())]
            box1 = ax1.boxplot(time_data, labels=sorted(self.data['time'].unique()))
            ax1.set_xlabel('Time (hours)', fontweight='bold')
            ax1.set_ylabel(self.target_column, fontweight='bold')
            ax1.grid(True, alpha=0.3)
        else:
            ax1.text(0.5, 0.5, "No 'time' column found", 
                    ha='center', va='center', transform=ax1.transAxes)
            ax1.set_title('Time Analysis Not Available')
        
        # Check if 'concentration' column exists
        if 'concentration' in self.data.columns:
            # 2. Concentration vs inhibition rate relationship
            if 'time' in self.data.columns:
                color_data = self.data['time']
                color_label = 'Time'
            else:
                color_data = range(len(self.data))
                color_label = 'Index'
                
            scatter = ax2.scatter(self.data['concentration'], self.data[self.target_column], 
                                c=color_data, alpha=0.6, s=20, cmap='viridis')
            ax2.set_xlabel('Concentration', fontweight='bold')
            ax2.set_ylabel(self.target_column, fontweight='bold')
            ax2.grid(True, alpha=0.3)
            cbar2 = plt.colorbar(scatter, ax=ax2)
            cbar2.set_label(color_label, rotation=270, labelpad=15)
        else:
            ax2.text(0.5, 0.5, "No 'concentration' column found", 
                    ha='center', va='center', transform=ax2.transAxes)
            ax2.set_title('Concentration Analysis Not Available')
        
        # 3. Inhibition rate statistics by mixture
        mixture_stats = self.data.groupby(self.group_column)[self.target_column].agg(['mean', 'std']).head(20)
        ax3.bar(range(len(mixture_stats)), mixture_stats['mean'], 
               yerr=mixture_stats['std'], capsize=3, alpha=0.7, color=self.colors[2])
        ax3.set_xlabel('Mixture ID', fontweight='bold')
        ax3.set_ylabel(f'Mean {self.target_column}', fontweight='bold')
        ax3.grid(True, alpha=0.3)
        
        # 4. Feature correlation with inhibition rate
        corr_matrix = self.X.corrwith(self.y).sort_values(ascending=False)
        bars = ax4.barh(range(len(corr_matrix)), corr_matrix.values, color=self.colors[3])
        ax4.set_yticks(range(len(corr_matrix)))
        ax4.set_yticklabels(corr_matrix.index)
        ax4.set_xlabel('Correlation with Inhibition Rate', fontweight='bold')
        ax4.grid(True, alpha=0.3)
        
        # Add values on bars
        for i, bar in enumerate(bars):
            width = bar.get_width()
            ax4.text(width + 0.01 if width > 0 else width - 0.05, 
                    bar.get_y() + bar.get_height()/2, 
                    f'{width:.3f}', ha='left' if width > 0 else 'right', 
                    va='center', fontsize=9)
        
        plt.tight_layout()
        self.save_plot('time_concentration_analysis')
        plt.show()

    def save_best_model_for_external_validation(self):
        """Save the best model and related files for external validation"""
        print("\nSaving best model for external validation...")
        
        # Find best model based on test R²
        best_model_name = max(self.results.items(), 
                            key=lambda x: x[1]['test_metrics']['test_r2'])[0]
        best_result = self.results[best_model_name]
        best_model = best_result['model']
        
        # Extract scaler and model from pipeline
        scaler = best_model.named_steps['scaler']
        model = best_model.named_steps['model']
        
        # Save model and scaler
        joblib.dump(model, os.path.join(self.external_validation_dir, "best_model.pkl"))
        joblib.dump(scaler, os.path.join(self.external_validation_dir, "scaler.pkl"))
        
        # Save feature names
        with open(os.path.join(self.external_validation_dir, "feature_names.txt"), 'w') as f:
            for feature in self.feature_columns:
                f.write(f"{feature}\n")
        
        # Save column mapping information
        column_info = {
            'group_column': self.group_column,
            'target_column': self.target_column,
            'feature_columns': self.feature_columns
        }
        joblib.dump(column_info, os.path.join(self.external_validation_dir, "column_info.pkl"))
        
        print(f"Best model saved: {best_model_name}")
        print(f"Model files saved to: {self.external_validation_dir}")
        
        return best_model_name, best_result

    def generate_report(self):
        """Generate detailed model evaluation report with test set performance"""
        report_path = f'{self.result_dir}/model_evaluation_report_with_test.txt'
        
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write("Inhibition Rate Prediction Model Evaluation Report\n")
            f.write("=" * 80 + "\n\n")
            
            f.write("Dataset Information:\n")
            f.write(f"- Total samples: {len(self.data)}\n")
            f.write(f"- Training samples: {len(self.X_train)}\n")
            f.write(f"- Test samples: {len(self.X_test)}\n")
            f.write(f"- Number of mixtures: {self.data[self.group_column].nunique()}\n")
            f.write(f"- Training mixtures: {self.groups_train.nunique()}\n")
            f.write(f"- Test mixtures: {self.groups_test.nunique()}\n")
            f.write(f"- Number of features: {len(self.feature_columns)}\n")
            f.write(f"- Group column: {self.group_column}\n")
            f.write(f"- Target column: {self.target_column}\n")
            f.write(f"- Feature columns: {', '.join(self.feature_columns)}\n\n")
            
            f.write("Model Performance Comparison:\n")
            f.write("-" * 150 + "\n")
            f.write(f"{'Model':<25} {'CV R²':<12} {'Train R²':<12} {'Test R²':<12} {'Train RMSE':<12} {'Test RMSE':<12} {'Train MAE':<12} {'Test MAE':<12} {'Overfitting':<15}\n")
            f.write("-" * 150 + "\n")
            
            for model_name, result in self.results.items():
                cv_metrics = result['cv_metrics']
                train_metrics = result['train_metrics']
                test_metrics = result['test_metrics']
                f.write(f"{model_name:<25} {cv_metrics['cv_r2_mean']:.4f}±{cv_metrics['cv_r2_std']:.4f}  "
                       f"{train_metrics['train_r2']:.4f}  "
                       f"{test_metrics['test_r2']:.4f}  "
                       f"{train_metrics['train_rmse']:.4f}  "
                       f"{test_metrics['test_rmse']:.4f}  "
                       f"{train_metrics['train_mae']:.4f}  "
                       f"{test_metrics['test_mae']:.4f}  "
                       f"{cv_metrics['overfitting_gap']:.4f}\n")
            
            # Find and report best model
            best_model_name = max(self.results.items(), 
                                key=lambda x: x[1]['test_metrics']['test_r2'])[0]
            best_model = self.results[best_model_name]
            
            f.write("\n" + "=" * 60 + "\n")
            f.write("BEST MODEL IDENTIFICATION\n")
            f.write("=" * 60 + "\n")
            f.write(f"Selected Model: {best_model_name}\n\n")
            
            f.write("Performance Summary:\n")
            f.write("-" * 40 + "\n")
            f.write(f"Training R²: {best_model['train_metrics']['train_r2']:.4f}\n")
            f.write(f"Training RMSE: {best_model['train_metrics']['train_rmse']:.4f}\n")
            f.write(f"Training MAE: {best_model['train_metrics']['train_mae']:.4f}\n")
            f.write(f"Test R²: {best_model['test_metrics']['test_r2']:.4f}\n")
            f.write(f"Test RMSE: {best_model['test_metrics']['test_rmse']:.4f}\n")
            f.write(f"Test MAE: {best_model['test_metrics']['test_mae']:.4f}\n")
            f.write(f"Cross-validation R²: {best_model['cv_metrics']['cv_r2_mean']:.4f} ± {best_model['cv_metrics']['cv_r2_std']:.4f}\n")
            f.write(f"Overfitting gap: {best_model['cv_metrics']['overfitting_gap']:.4f}\n\n")
            
            f.write("Model Generalization Assessment:\n")
            test_r2 = best_model['test_metrics']['test_r2']
            if test_r2 > 0.8:
                assessment = "EXCELLENT"
            elif test_r2 > 0.7:
                assessment = "GOOD"
            elif test_r2 > 0.6:
                assessment = "ACCEPTABLE"
            elif test_r2 > 0.5:
                assessment = "MODERATE"
            else:
                assessment = "POOR"
            
            f.write(f"Overall Assessment: {assessment}\n")
            f.write(f"Explanation: The model shows {assessment.lower()} generalization ability on unseen data.\n\n")
            
            # Top 5 models ranking
            f.write("Top 5 Models Ranking (by Test R²):\n")
            f.write("-" * 60 + "\n")
            ranked_models = sorted(self.results.items(), 
                                 key=lambda x: x[1]['test_metrics']['test_r2'], 
                                 reverse=True)[:5]
            for i, (model_name, result) in enumerate(ranked_models, 1):
                f.write(f"{i}. {model_name:<25} Test R²: {result['test_metrics']['test_r2']:.4f}  "
                       f"Test RMSE: {result['test_metrics']['test_rmse']:.4f}\n")
            f.write("\n")
            
            f.write("External Validation Ready:\n")
            f.write(f"- Best model saved to: {self.external_validation_dir}\n")
            f.write("- Files available for external validation:\n")
            f.write("  * best_model.pkl (trained model)\n")
            f.write("  * scaler.pkl (fitted scaler)\n")
            f.write("  * feature_names.txt (feature names)\n")
            f.write("  * column_info.pkl (column mapping information)\n\n")
            
            f.write("Data Split and Validation Strategy:\n")
            f.write("- Data split by mixture_id to prevent data leakage\n")
            f.write(f"- {int((1-0.2)*100)}% of mixtures for training, {int(0.2*100)}% for testing\n")
            f.write("- GroupKFold cross-validation on training set only\n")
            f.write("- Final evaluation on completely unseen test mixtures\n")
            f.write("- All preprocessing performed within cross-validation folds\n")
        
        print(f"Detailed report saved to: {report_path}")
        
        return best_model_name, best_model

    def export_all_data_to_csv(self):
        """Export all training and test data with predictions to CSV files"""
        print("\nExporting all data to CSV files...")
        
        # Export model performance metrics
        metrics_data = []
        for model_name, result in self.results.items():
            metrics_data.append({
                'Model': model_name,
                'CV_R2_Mean': result['cv_metrics']['cv_r2_mean'],
                'CV_R2_Std': result['cv_metrics']['cv_r2_std'],
                'CV_RMSE_Mean': result['cv_metrics']['cv_rmse_mean'],
                'CV_RMSE_Std': result['cv_metrics']['cv_rmse_std'],
                'CV_MAE_Mean': result['cv_metrics']['cv_mae_mean'],
                'CV_MAE_Std': result['cv_metrics']['cv_mae_std'],
                'Train_R2': result['train_metrics']['train_r2'],
                'Train_RMSE': result['train_metrics']['train_rmse'],
                'Train_MAE': result['train_metrics']['train_mae'],
                'Test_R2': result['test_metrics']['test_r2'],
                'Test_RMSE': result['test_metrics']['test_rmse'],
                'Test_MAE': result['test_metrics']['test_mae'],
                'Overfitting_Gap': result['cv_metrics']['overfitting_gap']
            })
        
        metrics_df = pd.DataFrame(metrics_data)
        metrics_df.to_csv(f'{self.result_dir}/model_performance_metrics.csv', index=False)
        print(f"Model performance metrics saved to: {self.result_dir}/model_performance_metrics.csv")
        
        # Export predictions for each model
        for model_name, result in self.results.items():
            # Training set predictions
            train_predictions = pd.DataFrame({
                self.group_column: self.groups_train.values,
                'actual_' + self.target_column: self.y_train.values,
                'predicted_' + self.target_column: result['y_train_pred'],
                'residual': self.y_train.values - result['y_train_pred'],
                'dataset': 'train'
            })
            
            # Test set predictions
            test_predictions = pd.DataFrame({
                self.group_column: self.groups_test.values,
                'actual_' + self.target_column: self.y_test.values,
                'predicted_' + self.target_column: result['y_test_pred'],
                'residual': self.y_test.values - result['y_test_pred'],
                'dataset': 'test'
            })
            
            # Combine and save
            all_predictions = pd.concat([train_predictions, test_predictions], ignore_index=True)
            
            # Add original features
            feature_data = pd.concat([self.X_train, self.X_test])
            all_predictions = pd.concat([all_predictions, feature_data.reset_index(drop=True)], axis=1)
            
            # Save model-specific predictions
            all_predictions.to_csv(f'{self.result_dir}/{model_name}_predictions.csv', index=False)
            print(f"{model_name} predictions saved to: {self.result_dir}/{model_name}_predictions.csv")
        
        # Export combined predictions for best model
        best_model_name = max(self.results.items(), 
                            key=lambda x: x[1]['test_metrics']['test_r2'])[0]
        best_result = self.results[best_model_name]
        
        best_train_predictions = pd.DataFrame({
            self.group_column: self.groups_train.values,
            'actual_' + self.target_column: self.y_train.values,
            'predicted_' + self.target_column: best_result['y_train_pred'],
            'residual': self.y_train.values - best_result['y_train_pred'],
            'dataset': 'train',
            'model': best_model_name
        })
        
        best_test_predictions = pd.DataFrame({
            self.group_column: self.groups_test.values,
            'actual_' + self.target_column: self.y_test.values,
            'predicted_' + self.target_column: best_result['y_test_pred'],
            'residual': self.y_test.values - best_result['y_test_pred'],
            'dataset': 'test',
            'model': best_model_name
        })
        
        best_all_predictions = pd.concat([best_train_predictions, best_test_predictions], ignore_index=True)
        feature_data = pd.concat([self.X_train, self.X_test])
        best_all_predictions = pd.concat([best_all_predictions, feature_data.reset_index(drop=True)], axis=1)
        
        best_all_predictions.to_csv(f'{self.result_dir}/best_model_predictions.csv', index=False)
        print(f"Best model ({best_model_name}) predictions saved to: {self.result_dir}/best_model_predictions.csv")
        
        # Export feature importance for tree-based models
        importance_data = []
        for model_name, result in self.results.items():
            model = result['model']
            actual_model = model.named_steps['model']
            
            feature_importance = None
            for attr_name in ['feature_importances_', 'feature_importance_', 'coef_']:
                if hasattr(actual_model, attr_name):
                    try:
                        if attr_name == 'coef_':
                            coef = getattr(actual_model, attr_name)
                            if coef.ndim == 1:
                                feature_importance = np.abs(coef)
                            else:
                                feature_importance = np.mean(np.abs(coef), axis=0)
                        else:
                            feature_importance = getattr(actual_model, attr_name)
                        break
                    except:
                        continue
            
            if feature_importance is not None:
                for feature, importance in zip(self.feature_columns, feature_importance):
                    importance_data.append({
                        'Model': model_name,
                        'Feature': feature,
                        'Importance': importance
                    })
        
        if importance_data:
            importance_df = pd.DataFrame(importance_data)
            importance_df.to_csv(f'{self.result_dir}/feature_importance.csv', index=False)
            print(f"Feature importance saved to: {self.result_dir}/feature_importance.csv")
        
        # Export model ranking
        ranking_data = []
        for i, (model_name, result) in enumerate(sorted(self.results.items(), 
                                                      key=lambda x: x[1]['test_metrics']['test_r2'], 
                                                      reverse=True), 1):
            ranking_data.append({
                'Rank': i,
                'Model': model_name,
                'Test_R2': result['test_metrics']['test_r2'],
                'Test_RMSE': result['test_metrics']['test_rmse'],
                'Test_MAE': result['test_metrics']['test_mae'],
                'CV_R2_Mean': result['cv_metrics']['cv_r2_mean'],
                'Overfitting_Gap': result['cv_metrics']['overfitting_gap']
            })
        
        ranking_df = pd.DataFrame(ranking_data)
        ranking_df.to_csv(f'{self.result_dir}/model_ranking.csv', index=False)
        print(f"Model ranking saved to: {self.result_dir}/model_ranking.csv")
        
        print("All data export completed!")

def main():
    """Main function"""
    # Initialize predictor
    predictor = InhibitionRatePredictor(result_dir)
    
    # Load and split data
    file_path = "  "
    try:
        X_train, X_test, y_train, y_test, groups_train, groups_test = predictor.load_and_split_data(file_path)
    except FileNotFoundError:
        print(f"Error: File not found at {file_path}")
        print("Please make sure the data file exists at the specified path.")
        return
    except Exception as e:
        print(f"Error loading data: {e}")
        return
    
    # Create models with pipelines (including new models)
    predictor.create_models()
    
    # Hyperparameter optimization (on training data only)
    print("\nPerforming hyperparameter optimization...")
    predictor.optimize_all_models()
    
    # Train and evaluate models (train on training data, test on test data)
    results = predictor.train_and_evaluate()
    
    # Plot data exploration
    print("\nGenerating data exploration plots...")
    predictor.plot_time_concentration_analysis()
    
    # Plot model comparison including test set performance
    print("\nGenerating model comparison plots...")
    predictor.plot_model_comparison()
    
    # Generate model performance heatmap
    print("\nGenerating model performance heatmap...")
    predictor.plot_model_performance_heatmap()
    
    # Generate detailed plots for each model (both training and test sets)
    for model_name in predictor.models.keys():
        print(f"\nGenerating plots for {model_name}...")
        
        # Training set plots
        print("  Training set evaluation...")
        r2_train, rmse_train, mae_train, mse_train = predictor.plot_prediction_vs_actual(model_name, 'train')
        predictor.plot_residuals(model_name, 'train')
        
        # Test set plots
        print("  Test set evaluation...")
        r2_test, rmse_test, mae_test, mse_test = predictor.plot_prediction_vs_actual(model_name, 'test')
        predictor.plot_residuals(model_name, 'test')
        
        # Feature importance (based on training)
        predictor.plot_feature_importance(model_name)
    
    # Save best model for external validation
    best_model_name, best_result = predictor.save_best_model_for_external_validation()
    
    # Generate detailed report
    predictor.generate_report()
    
    # Export all data to CSV
    predictor.export_all_data_to_csv()
    
    # Print final summary
    print(f"\n{'='*80}")
    print("MODEL TRAINING AND EVALUATION COMPLETED SUCCESSFULLY")
    print(f"{'='*80}")
    print(f"Results saved to: {result_dir}")
    print(f"External validation files saved to: {external_validation_dir}")
    print(f"Number of models trained: {len(predictor.models)}")
    
    print(f"\n{'='*40}")
    print("TOP 5 MODELS (BY TEST R²)")
    print(f"{'='*40}")
    
    # Sort models by test R²
    sorted_models = sorted(predictor.results.items(), 
                          key=lambda x: x[1]['test_metrics']['test_r2'], 
                          reverse=True)[:5]
    
    for i, (model_name, result) in enumerate(sorted_models, 1):
        print(f"{i}. {model_name:<25} Test R²: {result['test_metrics']['test_r2']:.4f}  "
              f"Test RMSE: {result['test_metrics']['test_rmse']:.4f}  "
              f"Overfitting gap: {result['cv_metrics']['overfitting_gap']:.4f}")
    
    print(f"\n{'='*40}")
    print("BEST MODEL SUMMARY")
    print(f"{'='*40}")
    print(f"Model: {best_model_name}")
    print(f"Training R²: {best_result['train_metrics']['train_r2']:.4f}")
    print(f"Training RMSE: {best_result['train_metrics']['train_rmse']:.4f}")
    print(f"Training MAE: {best_result['train_metrics']['train_mae']:.4f}")
    print(f"Test R²: {best_result['test_metrics']['test_r2']:.4f}")
    print(f"Test RMSE: {best_result['test_metrics']['test_rmse']:.4f}")
    print(f"Test MAE: {best_result['test_metrics']['test_mae']:.4f}")
    print(f"CV R²: {best_result['cv_metrics']['cv_r2_mean']:.4f} ± {best_result['cv_metrics']['cv_r2_std']:.4f}")
    print(f"Overfitting gap: {best_result['cv_metrics']['overfitting_gap']:.4f}")
    
    print(f"\nExternal Validation Files:")
    print(f"- best_model.pkl: Trained model for prediction")
    print(f"- scaler.pkl: Fitted scaler for feature standardization")
    print(f"- feature_names.txt: List of feature names")
    print(f"- column_info.pkl: Column mapping information")
    
    print(f"\nAll plots saved in SVG format")
    print(f"The model is ready for external validation using test.py")

if __name__ == "__main__":
    main()
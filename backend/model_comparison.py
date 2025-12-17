import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    mean_squared_error, mean_absolute_error, r2_score
)
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
import warnings
import os
warnings.filterwarnings('ignore')

# Try to import XGBoost
try:
    from xgboost import XGBClassifier
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False

def run():
    """Generate comprehensive model comparison analysis"""
    try:
        # Load data
        script_dir = os.path.dirname(os.path.abspath(__file__))
        dataset_path = os.path.join(script_dir, "dataset.csv")
        df = pd.read_csv(dataset_path)
        print(f"📊 Loaded dataset with shape: {df.shape}")
        
        # Prepare features - use comprehensive feature set
        feature_columns = []
        
        # Basic OHLCV features
        basic_features = ['Open', 'High', 'Low', 'Close', 'Volume']
        feature_columns.extend([f for f in basic_features if f in df.columns])
        
        # Technical indicators
        technical_features = ['MA_5', 'MA_10', 'MA_20', 'MA_50', 'EMA_12', 'EMA_26', 
                            'MACD', 'RSI', 'BB_Width', 'ATR', 'Volatility']
        feature_columns.extend([f for f in technical_features if f in df.columns])
        
        # Price change features
        price_features = ['Price_Change', 'Price_Change_Pct', 'Momentum_5', 'Rate_of_Change']
        feature_columns.extend([f for f in price_features if f in df.columns])
        
        # Volume features
        volume_features = ['Volume_Ratio', 'Volume_Price_Trend']
        feature_columns.extend([f for f in volume_features if f in df.columns])
        
        print(f"🔧 Using {len(feature_columns)} features for comparison")
        
        # Prepare data
        X = df[feature_columns].fillna(df[feature_columns].mean())
        
        # Create target variable
        if 'Target_Direction' in df.columns:
            y = df['Target_Direction']
        elif 'Target' in df.columns:
            y = df['Target']
        else:
            y = (df['Close'].shift(-1) > df['Close']).astype(int)
        
        y = y.fillna(0)
        
        # Remove rows where target is NaN
        valid_indices = ~(y.isna() | X.isna().any(axis=1))
        X = X[valid_indices]
        y = y[valid_indices]
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.3, random_state=42, stratify=y
        )
        
        # Scale features for models that need it
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # Define models to compare
        models = {
            'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
            'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
            'Decision Tree': DecisionTreeClassifier(random_state=42, max_depth=10),
            'K-Nearest Neighbors': KNeighborsClassifier(n_neighbors=5),
            'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, random_state=42),
            'Support Vector Machine': SVC(random_state=42, probability=True)
        }
        
        if HAS_XGBOOST:
            models['XGBoost'] = XGBClassifier(n_estimators=100, random_state=42, eval_metric='logloss')
        
        # Train models and collect metrics
        results = {}
        
        for name, model in models.items():
            try:
                print(f"🔄 Training {name}...")
                
                # Use scaled data for models that benefit from it
                if name in ['Logistic Regression', 'Support Vector Machine', 'K-Nearest Neighbors']:
                    model.fit(X_train_scaled, y_train)
                    y_pred = model.predict(X_test_scaled)
                    y_pred_proba = model.predict_proba(X_test_scaled)[:, 1] if hasattr(model, 'predict_proba') else None
                    cv_data = X_train_scaled
                else:
                    model.fit(X_train, y_train)
                    y_pred = model.predict(X_test)
                    y_pred_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else None
                    cv_data = X_train
                
                # Calculate comprehensive metrics
                accuracy = accuracy_score(y_test, y_pred)
                precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
                recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
                f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
                
                # ROC AUC for binary classification
                roc_auc = None
                if len(np.unique(y)) == 2 and y_pred_proba is not None:
                    try:
                        roc_auc = roc_auc_score(y_test, y_pred_proba)
                    except:
                        pass
                
                # Cross-validation scores
                cv_scores = cross_val_score(model, cv_data, y_train, cv=5, scoring='accuracy')
                
                # Training accuracy
                train_pred = model.predict(X_train_scaled if name in ['Logistic Regression', 'Support Vector Machine', 'K-Nearest Neighbors'] else X_train)
                train_accuracy = accuracy_score(y_train, train_pred)
                
                results[name] = {
                    'test_accuracy': accuracy,
                    'train_accuracy': train_accuracy,
                    'precision': precision,
                    'recall': recall,
                    'f1_score': f1,
                    'roc_auc': roc_auc,
                    'cv_mean': cv_scores.mean(),
                    'cv_std': cv_scores.std(),
                    'overfitting': train_accuracy - accuracy  # Measure of overfitting
                }
                
                print(f"  ✅ {name}: Accuracy = {accuracy:.3f}, F1 = {f1:.3f}")
                
            except Exception as e:
                print(f"  ❌ {name}: Error - {str(e)}")
                continue
        
        # Create comprehensive visualization
        fig, axes = plt.subplots(3, 3, figsize=(20, 16))
        fig.suptitle('Comprehensive Model Performance Comparison', fontsize=16, fontweight='bold')
        
        model_names = list(results.keys())
        
        # 1. Accuracy Comparison
        test_accuracies = [results[name]['test_accuracy'] for name in model_names]
        train_accuracies = [results[name]['train_accuracy'] for name in model_names]
        
        x = np.arange(len(model_names))
        width = 0.35
        
        axes[0, 0].bar(x - width/2, train_accuracies, width, label='Training Accuracy', alpha=0.8)
        axes[0, 0].bar(x + width/2, test_accuracies, width, label='Test Accuracy', alpha=0.8)
        axes[0, 0].set_xlabel('Models')
        axes[0, 0].set_ylabel('Accuracy')
        axes[0, 0].set_title('Training vs Test Accuracy')
        axes[0, 0].set_xticks(x)
        axes[0, 0].set_xticklabels([name.replace(' ', '\\n') for name in model_names], fontsize=9)
        axes[0, 0].legend()
        axes[0, 0].set_ylim(0, 1)
        
        # 2. Multiple Metrics Comparison
        metrics = ['test_accuracy', 'precision', 'recall', 'f1_score']
        metric_labels = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
        
        x = np.arange(len(model_names))
        width = 0.2
        
        for i, (metric, label) in enumerate(zip(metrics, metric_labels)):
            values = [results[name][metric] for name in model_names]
            axes[0, 1].bar(x + i*width, values, width, label=label)
        
        axes[0, 1].set_xlabel('Models')
        axes[0, 1].set_ylabel('Score')
        axes[0, 1].set_title('Comprehensive Metrics Comparison')
        axes[0, 1].set_xticks(x + width*1.5)
        axes[0, 1].set_xticklabels([name.replace(' ', '\\n') for name in model_names], fontsize=9)
        axes[0, 1].legend()
        axes[0, 1].set_ylim(0, 1)
        
        # 3. Cross-Validation Analysis
        cv_means = [results[name]['cv_mean'] for name in model_names]
        cv_stds = [results[name]['cv_std'] for name in model_names]
        
        axes[0, 2].bar(range(len(model_names)), cv_means, yerr=cv_stds, 
                      capsize=5, alpha=0.7, color='green')
        axes[0, 2].set_xlabel('Models')
        axes[0, 2].set_ylabel('CV Accuracy')
        axes[0, 2].set_title('Cross-Validation Results')
        axes[0, 2].set_xticks(range(len(model_names)))
        axes[0, 2].set_xticklabels([name.replace(' ', '\\n') for name in model_names], fontsize=9)
        axes[0, 2].set_ylim(0, 1)
        
        # 4. ROC AUC Comparison (if available)
        roc_scores = [results[name]['roc_auc'] for name in model_names if results[name]['roc_auc'] is not None]
        roc_models = [name for name in model_names if results[name]['roc_auc'] is not None]
        
        if roc_scores:
            axes[1, 0].bar(range(len(roc_models)), roc_scores, color='orange', alpha=0.7)
            axes[1, 0].set_xlabel('Models')
            axes[1, 0].set_ylabel('ROC AUC Score')
            axes[1, 0].set_title('ROC AUC Comparison')
            axes[1, 0].set_xticks(range(len(roc_models)))
            axes[1, 0].set_xticklabels([name.replace(' ', '\\n') for name in roc_models], fontsize=9)
            axes[1, 0].set_ylim(0, 1)
        else:
            axes[1, 0].text(0.5, 0.5, 'ROC AUC\\nNot Available', ha='center', va='center', 
                           transform=axes[1, 0].transAxes, fontsize=12)
            axes[1, 0].set_title('ROC AUC - Not Available')
        
        # 5. Overfitting Analysis
        overfitting_scores = [results[name]['overfitting'] for name in model_names]
        colors = ['red' if x > 0.1 else 'orange' if x > 0.05 else 'green' for x in overfitting_scores]
        
        axes[1, 1].bar(range(len(model_names)), overfitting_scores, color=colors, alpha=0.7)
        axes[1, 1].set_xlabel('Models')
        axes[1, 1].set_ylabel('Overfitting (Train - Test Accuracy)')
        axes[1, 1].set_title('Overfitting Analysis')
        axes[1, 1].set_xticks(range(len(model_names)))
        axes[1, 1].set_xticklabels([name.replace(' ', '\\n') for name in model_names], fontsize=9)
        axes[1, 1].axhline(y=0.1, color='red', linestyle='--', alpha=0.5, label='High Overfitting')
        axes[1, 1].axhline(y=0.05, color='orange', linestyle='--', alpha=0.5, label='Moderate Overfitting')
        axes[1, 1].legend()
        
        # 6. Model Ranking Heatmap
        ranking_metrics = ['test_accuracy', 'precision', 'recall', 'f1_score', 'cv_mean']
        ranking_data = []
        
        for metric in ranking_metrics:
            metric_values = [results[name][metric] for name in model_names]
            # Rank models (1 = best, higher numbers = worse)
            ranks = len(metric_values) + 1 - np.array(metric_values).argsort().argsort() - 1
            ranking_data.append(ranks)
        
        ranking_matrix = np.array(ranking_data).T
        
        im = axes[1, 2].imshow(ranking_matrix, cmap='RdYlGn_r', aspect='auto')
        axes[1, 2].set_xticks(range(len(ranking_metrics)))
        axes[1, 2].set_xticklabels([m.replace('_', '\\n').title() for m in ranking_metrics], fontsize=9)
        axes[1, 2].set_yticks(range(len(model_names)))
        axes[1, 2].set_yticklabels(model_names, fontsize=9)
        axes[1, 2].set_title('Model Ranking Heatmap\\n(Lower=Better)')
        
        # Add text annotations
        for i in range(len(model_names)):
            for j in range(len(ranking_metrics)):
                text = axes[1, 2].text(j, i, int(ranking_matrix[i, j]),
                                     ha="center", va="center", color="black", fontweight='bold')
        
        # 7. Performance vs Complexity
        complexity_mapping = {
            'Logistic Regression': 1,
            'K-Nearest Neighbors': 2,
            'Decision Tree': 3,
            'Random Forest': 4,
            'Support Vector Machine': 4,
            'Gradient Boosting': 5,
            'XGBoost': 5
        }
        
        complexities = [complexity_mapping.get(name, 3) for name in model_names]
        
        axes[2, 0].scatter(complexities, test_accuracies, s=100, alpha=0.7, c='purple')
        for i, name in enumerate(model_names):
            axes[2, 0].annotate(name.replace(' ', '\\n'), (complexities[i], test_accuracies[i]), 
                              xytext=(5, 5), textcoords='offset points', fontsize=8)
        
        axes[2, 0].set_xlabel('Model Complexity')
        axes[2, 0].set_ylabel('Test Accuracy')
        axes[2, 0].set_title('Performance vs Complexity')
        axes[2, 0].grid(True, alpha=0.3)
        
        # 8. Precision vs Recall
        precisions = [results[name]['precision'] for name in model_names]
        recalls = [results[name]['recall'] for name in model_names]
        
        axes[2, 1].scatter(recalls, precisions, s=100, alpha=0.7, c='red')
        for i, name in enumerate(model_names):
            axes[2, 1].annotate(name.replace(' ', '\\n'), (recalls[i], precisions[i]), 
                              xytext=(5, 5), textcoords='offset points', fontsize=8)
        
        axes[2, 1].set_xlabel('Recall')
        axes[2, 1].set_ylabel('Precision')
        axes[2, 1].set_title('Precision vs Recall')
        axes[2, 1].grid(True, alpha=0.3)
        
        # 9. Summary Statistics
        axes[2, 2].axis('off')
        
        # Find best models
        best_accuracy = max(model_names, key=lambda x: results[x]['test_accuracy'])
        best_f1 = max(model_names, key=lambda x: results[x]['f1_score'])
        best_cv = max(model_names, key=lambda x: results[x]['cv_mean'])
        least_overfit = min(model_names, key=lambda x: results[x]['overfitting'])
        
        summary_text = f"""Model Comparison Summary
        
Dataset: {X.shape[0]} samples, {X.shape[1]} features
Models Tested: {len(results)}

🏆 BEST PERFORMERS:
• Highest Accuracy: {best_accuracy}
  ({results[best_accuracy]['test_accuracy']:.3f})
• Best F1-Score: {best_f1}
  ({results[best_f1]['f1_score']:.3f})
• Best CV Score: {best_cv}
  ({results[best_cv]['cv_mean']:.3f})
• Least Overfitting: {least_overfit}
  ({results[least_overfit]['overfitting']:.3f})

📊 OVERALL STATISTICS:
• Mean Test Accuracy: {np.mean(test_accuracies):.3f}
• Std Test Accuracy: {np.std(test_accuracies):.3f}
• Best Model: {best_accuracy}
• Recommendation: Use {best_cv} for production
  (best cross-validation performance)
"""
        
        axes[2, 2].text(0.05, 0.95, summary_text, transform=axes[2, 2].transAxes, 
                       fontsize=10, verticalalignment='top', fontfamily='monospace',
                       bbox=dict(boxstyle='round,pad=0.5', facecolor='lightblue', alpha=0.8))
        
        plt.tight_layout()
        
        # Ensure static directory exists
        script_dir = os.path.dirname(os.path.abspath(__file__))
        static_dir = os.path.join(script_dir, "static")
        os.makedirs(static_dir, exist_ok=True)
        plt.savefig(os.path.join(static_dir, "model_comparison.png"), dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"✅ Model comparison visualization saved!")
        print(f"🏆 Best model by accuracy: {best_accuracy} ({results[best_accuracy]['test_accuracy']:.3f})")
        print(f"🎯 Recommended model: {best_cv} (best CV: {results[best_cv]['cv_mean']:.3f})")
        
        return True
        
    except Exception as e:
        print(f"❌ Error in model comparison: {str(e)}")
        import traceback
        traceback.print_exc()
        return False
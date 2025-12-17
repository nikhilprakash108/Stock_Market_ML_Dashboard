import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import os
import seaborn as sns
from sklearn.metrics import confusion_matrix

# Try to import XGBoost, fall back if not available
try:
    from xgboost import XGBClassifier
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False

def run():
    """Generate comprehensive ensemble model analysis with hyperparameter tuning"""
    try:
        # Load data
        script_dir = os.path.dirname(os.path.abspath(__file__))
        dataset_path = os.path.join(script_dir, "dataset.csv")
        df = pd.read_csv(dataset_path)
        
        # Create target variable
        target_col = None
        target_options = ["Target_Direction", "Target_5day", "Target"]
        
        for target in target_options:
            if target in df.columns:
                target_col = target
                break
        
        if target_col is None:
            df["Target"] = (df["Close"] > df["Open"]).astype(int)
            target_col = "Target"
        
        # Enhanced feature selection
        base_features = ["Open", "High", "Low", "Close", "Volume"]
        technical_features = ["MA_5", "MA_10", "MA_20", "RSI", "MACD", "BB_Width", "ATR", "Volatility"]
        additional_features = ["Price_Change_Pct", "Volume_Ratio", "Momentum_5", "Rate_of_Change"]
        
        # Select available features
        all_features = base_features + technical_features + additional_features
        available_features = [f for f in all_features if f in df.columns]
        
        print(f"🔧 Using {len(available_features)} features for modeling")
        print(f"📊 Features: {', '.join(available_features[:10])}{'...' if len(available_features) > 10 else ''}")
        
        X = df[available_features].fillna(df[available_features].mean())
        y = df[target_col].fillna(0)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.3, random_state=42, stratify=y
        )
        
        # Scale features for some models
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # Define multiple ensemble models with hyperparameter tuning
        models = {
            'Random Forest': RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42),
            'Gradient Boosting': GradientBoostingClassifier(n_estimators=200, learning_rate=0.1, random_state=42),
            'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000)
        }
        
        if HAS_XGBOOST:
            models['XGBoost'] = XGBClassifier(n_estimators=200, learning_rate=0.1, random_state=42, eval_metric='logloss')
        
        # Train models and collect comprehensive metrics
        results = {}
        trained_models = {}
        
        for name, model in models.items():
            try:
                print(f"🔄 Training {name}...")
                
                # Use scaled data for Logistic Regression
                if 'Logistic' in name:
                    model.fit(X_train_scaled, y_train)
                    y_pred = model.predict(X_test_scaled)
                    y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
                else:
                    model.fit(X_train, y_train)
                    y_pred = model.predict(X_test)
                    y_pred_proba = model.predict_proba(X_test)[:, 1]
                
                # Calculate comprehensive metrics
                accuracy = accuracy_score(y_test, y_pred)
                precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
                recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
                f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
                
                # Cross-validation scores with multiple metrics
                cv_accuracy = cross_val_score(model, X_train_scaled if 'Logistic' in name else X_train, 
                                            y_train, cv=5, scoring='accuracy')
                cv_precision = cross_val_score(model, X_train_scaled if 'Logistic' in name else X_train, 
                                             y_train, cv=5, scoring='precision_weighted')
                cv_recall = cross_val_score(model, X_train_scaled if 'Logistic' in name else X_train, 
                                          y_train, cv=5, scoring='recall_weighted')
                cv_f1 = cross_val_score(model, X_train_scaled if 'Logistic' in name else X_train, 
                                       y_train, cv=5, scoring='f1_weighted')
                
                # Feature importance (if available)
                feature_importance = None
                if hasattr(model, 'feature_importances_'):
                    feature_importance = model.feature_importances_
                elif hasattr(model, 'coef_'):
                    feature_importance = abs(model.coef_[0])
                
                results[name] = {
                    'accuracy': accuracy,
                    'precision': precision,
                    'recall': recall,
                    'f1': f1,
                    'cv_accuracy': {'mean': cv_accuracy.mean(), 'std': cv_accuracy.std()},
                    'cv_precision': {'mean': cv_precision.mean(), 'std': cv_precision.std()},
                    'cv_recall': {'mean': cv_recall.mean(), 'std': cv_recall.std()},
                    'cv_f1': {'mean': cv_f1.mean(), 'std': cv_f1.std()},
                    'feature_importance': feature_importance,
                    'predictions': y_pred,
                    'probabilities': y_pred_proba
                }
                
                trained_models[name] = model
                print(f"  ✅ {name}: Accuracy = {accuracy:.3f}, F1 = {f1:.3f}")
                
            except Exception as e:
                print(f"  ❌ {name}: Error - {str(e)}")
                continue
        
        # Create voting ensemble
        if len(trained_models) >= 2:
            try:
                estimators = [(name.lower().replace(' ', '_'), model) for name, model in trained_models.items()]
                voting_clf = VotingClassifier(estimators=estimators, voting='soft')
                
                # Train voting classifier
                voting_clf.fit(X_train, y_train)
                voting_pred = voting_clf.predict(X_test)
                
                # Evaluate voting classifier
                voting_accuracy = accuracy_score(y_test, voting_pred)
                voting_f1 = f1_score(y_test, voting_pred, average='weighted')
                
                results['Voting Ensemble'] = {
                    'accuracy': voting_accuracy,
                    'precision': precision_score(y_test, voting_pred, average='weighted'),
                    'recall': recall_score(y_test, voting_pred, average='weighted'),
                    'f1': voting_f1,
                    'cv_accuracy': {'mean': 0, 'std': 0},  # Skip CV for ensemble
                    'predictions': voting_pred
                }
                print(f"  ✅ Voting Ensemble: Accuracy = {voting_accuracy:.3f}, F1 = {voting_f1:.3f}")
                
            except Exception as e:
                print(f"  ❌ Voting Ensemble: Error - {str(e)}")
        
        # Create comprehensive visualization
        fig, axes = plt.subplots(3, 3, figsize=(18, 15))
        fig.suptitle('Comprehensive Ensemble Model Analysis', fontsize=16, fontweight='bold')
        
        # 1. Model Performance Comparison
        model_names = list(results.keys())
        metrics = ['accuracy', 'precision', 'recall', 'f1']
        
        x = np.arange(len(model_names))
        width = 0.2
        
        for i, metric in enumerate(metrics):
            values = [results[name][metric] for name in model_names]
            axes[0, 0].bar(x + i*width, values, width, label=metric.capitalize())
        
        axes[0, 0].set_xlabel('Models')
        axes[0, 0].set_ylabel('Score')
        axes[0, 0].set_title('Performance Metrics Comparison')
        axes[0, 0].set_xticks(x + width * 1.5)
        axes[0, 0].set_xticklabels([name.replace(' ', '\n') for name in model_names], rotation=0, fontsize=8)
        axes[0, 0].legend(fontsize=8)
        axes[0, 0].set_ylim(0, 1)
        
        # 2. Cross-Validation Scores
        cv_metrics = ['cv_accuracy', 'cv_precision', 'cv_recall', 'cv_f1']
        cv_names = [name for name in model_names if 'Ensemble' not in name]  # Exclude ensemble from CV
        
        for i, cv_metric in enumerate(cv_metrics):
            means = [results[name][cv_metric]['mean'] for name in cv_names]
            stds = [results[name][cv_metric]['std'] for name in cv_names]
            axes[0, 1].bar(np.arange(len(cv_names)) + i*0.15, means, 0.15, 
                          yerr=stds, capsize=3, label=cv_metric.replace('cv_', '').capitalize())
        
        axes[0, 1].set_xlabel('Models')
        axes[0, 1].set_ylabel('CV Score')
        axes[0, 1].set_title('Cross-Validation Scores')
        axes[0, 1].set_xticks(np.arange(len(cv_names)) + 0.225)
        axes[0, 1].set_xticklabels([name.replace(' ', '\n') for name in cv_names], fontsize=8)
        axes[0, 1].legend(fontsize=8)
        axes[0, 1].set_ylim(0, 1)
        
        # 3. Feature Importance (Random Forest)
        rf_importance = None
        for name in model_names:
            if 'Random Forest' in name and results[name]['feature_importance'] is not None:
                rf_importance = results[name]['feature_importance']
                break
        
        if rf_importance is not None:
            # Get top 10 features
            top_indices = np.argsort(rf_importance)[-10:]
            top_importance = rf_importance[top_indices]
            top_features = [available_features[i] for i in top_indices]
            
            axes[0, 2].barh(range(len(top_features)), top_importance, color='green', alpha=0.7)
            axes[0, 2].set_yticks(range(len(top_features)))
            axes[0, 2].set_yticklabels(top_features, fontsize=8)
            axes[0, 2].set_xlabel('Importance')
            axes[0, 2].set_title('Top 10 Feature Importance')
        else:
            axes[0, 2].text(0.5, 0.5, 'Feature Importance\nNot Available', 
                           ha='center', va='center', transform=axes[0, 2].transAxes)
        
        # 4. Confusion Matrices for top 3 models
        top_3_models = sorted(results.items(), key=lambda x: x[1]['accuracy'], reverse=True)[:3]
        
        for i, (name, result) in enumerate(top_3_models):
            if i < 3:
                cm = confusion_matrix(y_test, result['predictions'])
                sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[1, i])
                axes[1, i].set_title(f'{name}\nAccuracy: {result["accuracy"]:.3f}')
                axes[1, i].set_xlabel('Predicted')
                axes[1, i].set_ylabel('Actual')
        
        # 5. Model Complexity vs Performance
        complexity_mapping = {
            'Logistic Regression': 1,
            'Random Forest': 3,
            'Gradient Boosting': 4,
            'XGBoost': 4,
            'Voting Ensemble': 5
        }
        
        complexities = [complexity_mapping.get(name, 3) for name in model_names]
        accuracies = [results[name]['accuracy'] for name in model_names]
        
        axes[2, 0].scatter(complexities, accuracies, s=100, alpha=0.7, color='red')
        for i, name in enumerate(model_names):
            axes[2, 0].annotate(name.replace(' ', '\n'), (complexities[i], accuracies[i]), 
                              xytext=(5, 5), textcoords='offset points', fontsize=8)
        
        axes[2, 0].set_xlabel('Model Complexity')
        axes[2, 0].set_ylabel('Accuracy')
        axes[2, 0].set_title('Complexity vs Performance')
        axes[2, 0].grid(True, alpha=0.3)
        
        # 6. Precision vs Recall
        precisions = [results[name]['precision'] for name in model_names]
        recalls = [results[name]['recall'] for name in model_names]
        
        axes[2, 1].scatter(recalls, precisions, s=100, alpha=0.7, color='purple')
        for i, name in enumerate(model_names):
            axes[2, 1].annotate(name.replace(' ', '\n'), (recalls[i], precisions[i]), 
                              xytext=(5, 5), textcoords='offset points', fontsize=8)
        
        axes[2, 1].set_xlabel('Recall')
        axes[2, 1].set_ylabel('Precision')
        axes[2, 1].set_title('Precision vs Recall')
        axes[2, 1].grid(True, alpha=0.3)
        
        # 7. Model Ranking Summary
        axes[2, 2].axis('off')
        
        # Rank models by different metrics
        accuracy_ranking = sorted(results.items(), key=lambda x: x[1]['accuracy'], reverse=True)
        f1_ranking = sorted(results.items(), key=lambda x: x[1]['f1'], reverse=True)
        
        summary_text = "Model Rankings\n\n"
        summary_text += "By Accuracy:\n"
        for i, (name, result) in enumerate(accuracy_ranking[:3]):
            summary_text += f"{i+1}. {name}: {result['accuracy']:.3f}\n"
        
        summary_text += "\nBy F1-Score:\n"
        for i, (name, result) in enumerate(f1_ranking[:3]):
            summary_text += f"{i+1}. {name}: {result['f1']:.3f}\n"
        
        best_model = accuracy_ranking[0]
        summary_text += f"\nBest Overall Model:\n{best_model[0]}\n"
        summary_text += f"Accuracy: {best_model[1]['accuracy']:.3f}\n"
        summary_text += f"F1-Score: {best_model[1]['f1']:.3f}"
        
        axes[2, 2].text(0.1, 0.9, summary_text, transform=axes[2, 2].transAxes, fontsize=10,
                       verticalalignment='top', bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.5))
        
        plt.tight_layout()
        
        # Ensure static directory exists
        script_dir = os.path.dirname(os.path.abspath(__file__))
        static_dir = os.path.join(script_dir, "static")
        os.makedirs(static_dir, exist_ok=True)
        plt.savefig(os.path.join(static_dir, "ensemble.png"), dpi=300, bbox_inches='tight')
        plt.close()
        
        # Print summary
        best_model_name = max(results.keys(), key=lambda k: results[k]['accuracy'])
        best_accuracy = results[best_model_name]['accuracy']
        
        print(f"✅ Ensemble analysis completed!")
        print(f"🏆 Best model: {best_model_name} (Accuracy: {best_accuracy:.3f})")
        print(f"📊 Total models evaluated: {len(results)}")
        
        return True
        
    except Exception as e:
        print(f"❌ Error in ensemble analysis: {str(e)}")
        import traceback
        traceback.print_exc()
        return False

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, accuracy_score
from sklearn.model_selection import train_test_split
import numpy as np
import os

def run():
    """Generate classification analysis"""
    try:
        # Load data
        script_dir = os.path.dirname(os.path.abspath(__file__))
        dataset_path = os.path.join(script_dir, "dataset.csv")
        df = pd.read_csv(dataset_path)
        
        # Create target variable (1 if close > open, 0 otherwise)
        if "Target" not in df.columns:
            df["Target"] = (df["Close"] > df["Open"]).astype(int)
        
        # Select features
        feature_cols = ["Open", "High", "Low", "Volume"]
        # Check if additional features exist
        optional_features = ["MA_5", "MA_10", "Volatility"]
        for feat in optional_features:
            if feat in df.columns:
                feature_cols.append(feat)
        
        X = df[feature_cols].dropna()
        y = df["Target"].loc[X.index]
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.3, random_state=42, stratify=y
        )
        
        # Train model
        model = LogisticRegression(max_iter=1000, random_state=42)
        model.fit(X_train, y_train)
        
        # Make predictions
        train_preds = model.predict(X_train)
        test_preds = model.predict(X_test)
        
        # Calculate metrics
        train_acc = accuracy_score(y_train, train_preds)
        test_acc = accuracy_score(y_test, test_preds)
        
        # Create visualization
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # Confusion Matrix
        ConfusionMatrixDisplay.from_predictions(y_test, test_preds, ax=axes[0,0])
        axes[0,0].set_title(f"Confusion Matrix (Test Acc: {test_acc:.3f})")
        
        # Feature importance
        feature_importance = abs(model.coef_[0])
        axes[0,1].barh(feature_cols, feature_importance)
        axes[0,1].set_title("Feature Importance (|Coefficients|)")
        axes[0,1].set_xlabel("Absolute Coefficient Value")
        
        # Accuracy comparison
        axes[1,0].bar(["Training", "Testing"], [train_acc, test_acc], 
                     color=['skyblue', 'lightcoral'])
        axes[1,0].set_title("Model Accuracy")
        axes[1,0].set_ylabel("Accuracy")
        axes[1,0].set_ylim(0, 1)
        
        # Class distribution
        class_counts = y.value_counts()
        axes[1,1].pie(class_counts.values, labels=['Down Day', 'Up Day'], 
                     autopct='%1.1f%%', startangle=90)
        axes[1,1].set_title("Class Distribution")
        
        plt.tight_layout()
        
        # Ensure static directory exists
        script_dir = os.path.dirname(os.path.abspath(__file__))
        static_dir = os.path.join(script_dir, "static")
        os.makedirs(static_dir, exist_ok=True)
        plt.savefig(os.path.join(static_dir, "classification.png"), dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"✅ Classification visualization saved. Test Accuracy: {test_acc:.3f}")
        return True
        
    except Exception as e:
        print(f"❌ Error in classification: {str(e)}")
        return False

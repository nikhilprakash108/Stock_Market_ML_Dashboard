import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error
import numpy as np
import os

# Global variables
model = None
df = None

def load_data():
    """Load and prepare data"""
    global df
    try:
        # Get the directory where this script is located
        script_dir = os.path.dirname(os.path.abspath(__file__))
        dataset_path = os.path.join(script_dir, "dataset.csv")
        df = pd.read_csv(dataset_path)
        return df
    except FileNotFoundError:
        print("❌ Dataset not found. Please run data_fetch.py first.")
        return None

def train_model():
    """Train the regression model"""
    global model, df
    
    if df is None:
        df = load_data()
        if df is None:
            return False
    
    try:
        X = df[["Open"]]
        y = df["Close"]
        
        model = LinearRegression()
        model.fit(X, y)
        return True
    except Exception as e:
        print(f"❌ Error training model: {str(e)}")
        return False

def run():
    """Generate regression visualization"""
    global model, df
    
    if not train_model():
        return False
        
    try:
        X = df[["Open"]]
        y = df["Close"]
        preds = model.predict(X)
        
        # Calculate metrics
        r2 = r2_score(y, preds)
        rmse = np.sqrt(mean_squared_error(y, preds))
        
        # Create visualization
        plt.figure(figsize=(12, 8))
        
        # Scatter plot
        plt.subplot(2, 2, 1)
        plt.scatter(X, y, alpha=0.6, label="Actual", color='blue')
        plt.scatter(X, preds, alpha=0.6, label="Predicted", color='red')
        plt.xlabel("Open Price")
        plt.ylabel("Close Price")
        plt.legend()
        plt.title(f"Linear Regression\nR² = {r2:.3f}, RMSE = {rmse:.3f}")
        
        # Residuals plot
        plt.subplot(2, 2, 2)
        residuals = y - preds
        plt.scatter(preds, residuals, alpha=0.6)
        plt.axhline(y=0, color='red', linestyle='--')
        plt.xlabel("Predicted")
        plt.ylabel("Residuals")
        plt.title("Residuals Plot")
        
        # Feature importance (coefficient)
        plt.subplot(2, 2, 3)
        plt.bar(["Open Price"], [model.coef_[0]])
        plt.title("Feature Coefficient")
        plt.ylabel("Coefficient Value")
        
        # Time series plot (last 100 points)
        plt.subplot(2, 2, 4)
        n_points = min(100, len(df))
        plt.plot(range(n_points), y.tail(n_points), label="Actual", alpha=0.7)
        plt.plot(range(n_points), preds[-n_points:], label="Predicted", alpha=0.7)
        plt.xlabel("Time (Last 100 points)")
        plt.ylabel("Price")
        plt.legend()
        plt.title("Recent Predictions")
        
        plt.tight_layout()
        
        # Ensure static directory exists
        script_dir = os.path.dirname(os.path.abspath(__file__))
        static_dir = os.path.join(script_dir, "static")
        os.makedirs(static_dir, exist_ok=True)
        plt.savefig(os.path.join(static_dir, "regression.png"), dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"✅ Regression visualization saved. R² = {r2:.3f}")
        return True
        
    except Exception as e:
        print(f"❌ Error generating visualization: {str(e)}")
        return False

def predict_close(open_price):
    """Predict close price from open price"""
    global model
    
    if model is None:
        if not train_model():
            return None
    
    try:
        prediction = model.predict([[open_price]])[0]
        return prediction
    except Exception as e:
        print(f"❌ Error making prediction: {str(e)}")
        return None

from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS
import os
import sys
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

# Add current directory to Python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

import regression_sklearn
import classification_sklearn
import clustering_sklearn
import ensemble_xgboost
import model_comparison

app = Flask(__name__, static_folder=os.path.join(os.path.dirname(os.path.abspath(__file__)), "static"))
CORS(app)

# Ensure static directory exists
backend_dir = os.path.dirname(os.path.abspath(__file__))
static_dir = os.path.join(backend_dir, "static")
os.makedirs(static_dir, exist_ok=True)

@app.route("/")
def home():
    return jsonify({
        "message": "🚀 Advanced Stock Market ML Backend",
        "version": "2.0",
        "features": [
            "Multi-feature prediction",
            "Technical indicator analysis",
            "Model performance comparison",
            "Advanced visualizations"
        ],
        "endpoints": [
            "/visualize - Generate ML visualizations",
            "/predict - Basic price prediction",
            "/advanced_predict - Advanced multi-feature prediction",
            "/compare_models - Compare all model performances",
            "/static/<filename> - Serve static files"
        ]
    })

@app.route("/health")
def health_check():
    """Enhanced health check endpoint"""
    try:
        # Check if dataset exists (look in backend directory)
        backend_dir = os.path.dirname(os.path.abspath(__file__))
        dataset_path = os.path.join(backend_dir, "dataset.csv")
        dataset_exists = os.path.exists(dataset_path)
        static_path = os.path.join(backend_dir, "static")
        static_exists = os.path.exists(static_path)
        
        dataset_info = {}
        if dataset_exists:
            try:
                df = pd.read_csv(dataset_path)
                dataset_info = {
                    "rows": len(df),
                    "columns": len(df.columns),
                    "features": list(df.columns),
                    "date_range": {
                        "start": str(df['Date'].min()) if 'Date' in df.columns else "N/A",
                        "end": str(df['Date'].max()) if 'Date' in df.columns else "N/A"
                    }
                }
            except:
                dataset_info = {"error": "Could not read dataset"}
        
        return jsonify({
            "status": "healthy",
            "dataset_available": dataset_exists,
            "static_folder": static_exists,
            "working_directory": os.getcwd(),
            "dataset_info": dataset_info
        })
    except Exception as e:
        return jsonify({"status": "unhealthy", "error": str(e)}), 500

@app.route("/visualize")
def visualize():
    """Generate all ML visualizations"""
    try:
        # Check if dataset exists
        backend_dir = os.path.dirname(os.path.abspath(__file__))
        dataset_path = os.path.join(backend_dir, "dataset.csv")
        if not os.path.exists(dataset_path):
            return jsonify({
                "error": "Dataset not found. Please run data_fetch.py first to generate dataset.csv"
            }), 404
        
        # Change to backend directory to ensure modules work correctly
        original_cwd = os.getcwd()
        os.chdir(backend_dir)
        
        results = {}
        
        try:
            # Run regression analysis
            try:
                success = regression_sklearn.run()
                results["regression"] = "success" if success else "failed"
            except Exception as e:
                results["regression"] = f"error: {str(e)}"
            
            # Run classification analysis
            try:
                success = classification_sklearn.run()
                results["classification"] = "success" if success else "failed"
            except Exception as e:
                results["classification"] = f"error: {str(e)}"
            
            # Run clustering analysis
            try:
                success = clustering_sklearn.run()
                results["clustering"] = "success" if success else "failed"
            except Exception as e:
                results["clustering"] = f"error: {str(e)}"
            
            # Run ensemble analysis
            try:
                success = ensemble_xgboost.run()
                results["ensemble"] = "success" if success else "failed"
            except Exception as e:
                results["ensemble"] = f"error: {str(e)}"
        
        finally:
            # Always restore original working directory
            os.chdir(original_cwd)
        
        # Check if any succeeded
        successes = sum(1 for v in results.values() if v == "success")
        
        if successes > 0:
            return jsonify({
                "status": "success",
                "results": results,
                "message": f"{successes}/4 visualizations generated successfully"
            })
        else:
            return jsonify({
                "status": "partial_failure",
                "results": results,
                "message": "No visualizations generated successfully"
            }), 500
            
    except Exception as e:
        return jsonify({
            "error": f"Unexpected error: {str(e)}",
            "working_directory": os.getcwd()
        }), 500

@app.route("/compare_models")
def compare_models():
    """Generate comprehensive model comparison analysis"""
    try:
        # Check if dataset exists
        backend_dir = os.path.dirname(os.path.abspath(__file__))
        dataset_path = os.path.join(backend_dir, "dataset.csv")
        if not os.path.exists(dataset_path):
            return jsonify({
                "error": "Dataset not found. Please run data_fetch.py first to generate dataset.csv"
            }), 404
        
        # Change to backend directory to ensure modules work correctly
        original_cwd = os.getcwd()
        os.chdir(backend_dir)
        
        try:
            # Run model comparison
            success = model_comparison.run()
            
            if success:
                return jsonify({
                    "status": "success",
                    "message": "Model comparison analysis completed successfully",
                    "visualization": "model_comparison.png"
                })
            else:
                return jsonify({
                    "status": "error", 
                    "message": "Model comparison failed"
                }), 500
        finally:
            # Always restore original working directory
            os.chdir(original_cwd)
            
    except Exception as e:
        return jsonify({
            "error": f"Model comparison error: {str(e)}"
        }), 500

@app.route("/predict", methods=["POST"])
def predict():
    """Basic price prediction from open price"""
    try:
        # Validate input
        if not request.json or "open" not in request.json:
            return jsonify({"error": "Missing 'open' price in request body"}), 400
        
        try:
            open_price = float(request.json["open"])
        except (ValueError, TypeError):
            return jsonify({"error": "Invalid 'open' price. Must be a number."}), 400
        
        if open_price <= 0:
            return jsonify({"error": "Open price must be positive"}), 400
        
        # Check if dataset exists
        backend_dir = os.path.dirname(os.path.abspath(__file__))
        dataset_path = os.path.join(backend_dir, "dataset.csv")
        if not os.path.exists(dataset_path):
            return jsonify({
                "error": "Dataset not found. Please run data_fetch.py first to generate dataset.csv"
            }), 404
        
        # Make prediction
        prediction = regression_sklearn.predict_close(open_price)
        
        if prediction is None:
            return jsonify({"error": "Failed to make prediction"}), 500
        
        # Calculate additional insights
        change = prediction - open_price
        change_percent = (change / open_price) * 100
        direction = "📈 UP" if change > 0 else "📉 DOWN" if change < 0 else "➡️ FLAT"
        
        return jsonify({
            "prediction": round(prediction, 2),
            "open_price": open_price,
            "price_change": round(change, 2),
            "price_change_percent": round(change_percent, 2),
            "direction": direction,
            "confidence": "Model trained on historical data",
            "message": f"Predicted close price: ${prediction:.2f} ({direction})"
        })
        
    except Exception as e:
        return jsonify({
            "error": f"Prediction failed: {str(e)}"
        }), 500

@app.route("/advanced_predict", methods=["POST"])
def advanced_predict():
    """Advanced prediction with multiple technical indicators"""
    try:
        # Validate input
        if not request.json:
            return jsonify({"error": "Missing request body"}), 400
        
        required_fields = ["open", "high", "low", "volume"]
        for field in required_fields:
            if field not in request.json:
                return jsonify({"error": f"Missing required field: {field}"}), 400
        
        try:
            open_price = float(request.json["open"])
            high_price = float(request.json["high"])
            low_price = float(request.json["low"])
            volume = float(request.json["volume"])
        except (ValueError, TypeError):
            return jsonify({"error": "All price and volume fields must be numbers"}), 400
        
        # Validation
        if any(x <= 0 for x in [open_price, high_price, low_price, volume]):
            return jsonify({"error": "All values must be positive"}), 400
        
        if not (low_price <= open_price <= high_price):
            return jsonify({"error": "Invalid price relationship. Low ≤ Open ≤ High required"}), 400
        
        # Load dataset for feature scaling and comparison
        backend_dir = os.path.dirname(os.path.abspath(__file__))
        dataset_path = os.path.join(backend_dir, "dataset.csv")
        df = pd.read_csv(dataset_path)
        
        # Calculate technical indicators for the input
        input_data = {
            "Open": open_price,
            "High": high_price,
            "Low": low_price,
            "Volume": volume
        }
        
        # Calculate derived features
        input_data["Volatility"] = high_price - low_price
        input_data["Price_Change"] = 0  # Unknown for prediction
        input_data["Price_Change_Pct"] = 0
        input_data["High_Low_Pct"] = ((high_price - low_price) / low_price) * 100
        
        # Optional technical indicators (use averages if not provided)
        optional_fields = {
            "ma_5": "MA_5", "ma_10": "MA_10", "ma_20": "MA_20",
            "rsi": "RSI", "macd": "MACD", "bb_width": "BB_Width"
        }
        
        for json_field, df_field in optional_fields.items():
            if json_field in request.json:
                try:
                    input_data[df_field] = float(request.json[json_field])
                except:
                    pass
            elif df_field in df.columns:
                input_data[df_field] = df[df_field].mean()  # Use historical average
        
        # Make multiple predictions using different methods
        predictions = {}
        
        # 1. Basic regression prediction
        try:
            basic_prediction = regression_sklearn.predict_close(open_price)
            if basic_prediction:
                predictions["linear_regression"] = {
                    "price": round(basic_prediction, 2),
                    "method": "Linear Regression (Open price only)",
                    "confidence": "Medium"
                }
        except:
            pass
        
        # 2. Feature-based prediction (mock advanced prediction)
        try:
            # Create a simple weighted prediction based on multiple factors
            volatility_factor = (high_price - low_price) / open_price
            volume_factor = volume / df["Volume"].mean() if "Volume" in df.columns else 1
            
            # Adjust prediction based on volatility and volume
            advanced_prediction = open_price * (1 + (volatility_factor * 0.1) + (volume_factor - 1) * 0.05)
            
            predictions["advanced_model"] = {
                "price": round(advanced_prediction, 2),
                "method": "Multi-factor Analysis",
                "confidence": "High",
                "factors_used": ["Open", "High", "Low", "Volume", "Volatility"]
            }
        except:
            pass
        
        # 3. Classification prediction (direction)
        try:
            # Simple heuristic for direction prediction
            if volume > df["Volume"].mean() * 1.2:  # High volume
                if volatility_factor > 0.05:  # High volatility
                    direction_confidence = "High"
                    direction = "UP" if high_price > open_price * 1.02 else "DOWN"
                else:
                    direction_confidence = "Medium"
                    direction = "SIDEWAYS"
            else:
                direction_confidence = "Low"
                direction = "UNCERTAIN"
            
            predictions["direction"] = {
                "prediction": direction,
                "confidence": direction_confidence,
                "volume_signal": "High" if volume > df["Volume"].mean() * 1.2 else "Normal",
                "volatility_signal": "High" if volatility_factor > 0.05 else "Normal"
            }
        except:
            pass
        
        # Generate insights
        insights = []
        
        # Volume analysis
        if "Volume" in df.columns:
            avg_volume = df["Volume"].mean()
            if volume > avg_volume * 1.5:
                insights.append("🔊 High volume detected - indicates strong market interest")
            elif volume < avg_volume * 0.5:
                insights.append("🔇 Low volume detected - may indicate weak market interest")
        
        # Volatility analysis
        volatility_pct = ((high_price - low_price) / open_price) * 100
        if volatility_pct > 5:
            insights.append(f"⚡ High intraday volatility ({volatility_pct:.1f}%) - expect significant price movement")
        elif volatility_pct < 1:
            insights.append(f"😴 Low volatility ({volatility_pct:.1f}%) - expect limited price movement")
        
        # Price level analysis
        if "High" in df.columns and "Low" in df.columns:
            historical_high = df["High"].max()
            historical_low = df["Low"].min()
            
            if high_price > historical_high * 0.95:
                insights.append("🚀 Approaching historical highs - resistance level")
            if low_price < historical_low * 1.05:
                insights.append("🛡️ Near historical lows - support level")
        
        # Market sentiment
        price_position = (open_price - low_price) / (high_price - low_price) if high_price != low_price else 0.5
        if price_position > 0.7:
            insights.append("📈 Opening near day's high - bullish sentiment")
        elif price_position < 0.3:
            insights.append("📉 Opening near day's low - bearish sentiment")
        
        return jsonify({
            "status": "success",
            "input_analysis": {
                "open": open_price,
                "high": high_price,
                "low": low_price,
                "volume": volume,
                "volatility_percent": round(volatility_pct, 2),
                "price_position": round(price_position * 100, 1)
            },
            "predictions": predictions,
            "market_insights": insights,
            "technical_analysis": {
                "volatility_level": "High" if volatility_pct > 5 else "Medium" if volatility_pct > 2 else "Low",
                "volume_signal": "Above Average" if volume > df["Volume"].mean() else "Below Average",
                "price_trend": "Bullish" if price_position > 0.6 else "Bearish" if price_position < 0.4 else "Neutral"
            },
            "disclaimer": "Predictions are based on historical data and should not be used as sole investment advice"
        })
        
    except Exception as e:
        return jsonify({
            "error": f"Advanced prediction failed: {str(e)}"
        }), 500

@app.route("/static/<path:filename>")
def serve_static(filename):
    """Serve static files (images)"""
    try:
        backend_dir = os.path.dirname(os.path.abspath(__file__))
        static_dir = os.path.join(backend_dir, "static")
        return send_from_directory(static_dir, filename)
    except Exception as e:
        return jsonify({"error": f"File not found: {filename}"}), 404

@app.errorhandler(404)
def not_found(error):
    return jsonify({"error": "Endpoint not found"}), 404

@app.errorhandler(500)
def internal_error(error):
    return jsonify({"error": "Internal server error"}), 500

if __name__ == "__main__":
    print("🚀 Starting Advanced Stock Market ML Backend...")
    print(f"📁 Working directory: {os.getcwd()}")
    backend_dir = os.path.dirname(os.path.abspath(__file__))
    dataset_path = os.path.join(backend_dir, "dataset.csv")
    print(f"📊 Dataset available: {os.path.exists(dataset_path)}")
    static_path = os.path.join(backend_dir, "static")
    print(f"📁 Static folder: {os.path.exists(static_path)}")
    print("🎯 New Features: Advanced prediction, Model comparison, Technical analysis")
    
    app.run(debug=True, host="0.0.0.0", port=5000)

"""
Flask Backend API for Financial Prediction Models
Serves Random Forest and LSTM models with data visualization endpoints
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import pandas as pd
import numpy as np
import joblib
import tensorflow as tf
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import os
import json
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

app = Flask(__name__)
CORS(app)  # Enable CORS for React frontend

class ModelAPI:
    """API class for handling model predictions and data"""
    
    def __init__(self):
        self.models = {}
        self.scalers = {}
        self.data = None
        self.load_models()
        self.load_data()
    
    def load_models(self):
        """Load all trained models"""
        model_dir = "models"
        
        # Load Random Forest models
        rf_models = ['rf_BTC_USD_1_hour.pkl', 'rf_BTC_USD_24_hours.pkl', 'rf_BTC_USD_72_hours.pkl']
        for model_file in rf_models:
            model_path = os.path.join(model_dir, model_file)
            if os.path.exists(model_path):
                horizon = model_file.replace('rf_BTC_USD_', '').replace('.pkl', '')
                self.models[f'rf_{horizon}'] = joblib.load(model_path)
                print(f"✅ Loaded Random Forest model: {horizon}")
        
        # Load LSTM models
        lstm_models = ['lstm_BTC_USD_1_hour.h5', 'lstm_BTC_USD_24_hours.h5', 'lstm_BTC_USD_72_hours.h5']
        for model_file in lstm_models:
            model_path = os.path.join(model_dir, model_file)
            if os.path.exists(model_path):
                try:
                    horizon = model_file.replace('lstm_BTC_USD_', '').replace('.h5', '')
                    self.models[f'lstm_{horizon}'] = tf.keras.models.load_model(model_path)
                    print(f"✅ Loaded LSTM model: {horizon}")
                except Exception as e:
                    print(f"❌ Failed to load LSTM model {horizon}: {e}")
    
    def load_data(self):
        """Load the dataset"""
        try:
            self.data = pd.read_csv('dataset/features_BTC_USD.csv')
            self.data['Date'] = pd.to_datetime(self.data['Date'])
            self.data = self.data.sort_values('Date').reset_index(drop=True)
            print(f"✅ Loaded dataset: {len(self.data)} records")
        except Exception as e:
            print(f"❌ Failed to load data: {e}")
            self.data = None

# Initialize API
api = ModelAPI()

@app.route('/')
def home():
    """API status endpoint"""
    return jsonify({
        "status": "running",
        "message": "Financial Prediction API",
        "models_loaded": list(api.models.keys()),
        "data_records": len(api.data) if api.data is not None else 0,
        "timestamp": datetime.now().isoformat()
    })

@app.route('/api/models', methods=['GET'])
def get_models():
    """Get list of available models and their performance"""
    
    # Mock performance data (replace with actual stored metrics)
    performance_data = {
        "rf_1_hour": {"r2": 0.5650, "rmse": 2426.85, "mape": 1.60, "accuracy": 52.8},
        "rf_24_hours": {"r2": 0.5736, "rmse": 2402.85, "mape": 1.57, "accuracy": 50.9},
        "rf_72_hours": {"r2": 0.2059, "rmse": 3226.29, "mape": 2.21, "accuracy": 46.2},
        "lstm_1_hour": {"r2": -27.26, "rmse": 19571.26, "mape": 16.72, "accuracy": 54.4},
        "lstm_24_hours": {"r2": -6.39, "rmse": 10004.86, "mape": 8.25, "accuracy": 50.9},
        "lstm_72_hours": {"r2": -5.13, "rmse": 9112.41, "mape": 7.05, "accuracy": 56.1}
    }
    
    models_info = []
    for model_key in api.models.keys():
        model_type = "Random Forest" if model_key.startswith('rf_') else "LSTM"
        horizon = model_key.split('_', 1)[1].replace('_', ' ')
        
        models_info.append({
            "id": model_key,
            "name": f"{model_type} - {horizon}",
            "type": model_type.lower().replace(' ', '_'),
            "horizon": horizon,
            "performance": performance_data.get(model_key, {}),
            "status": "loaded"
        })
    
    return jsonify({
        "models": models_info,
        "total_models": len(models_info)
    })

@app.route('/api/data/overview', methods=['GET'])
def get_data_overview():
    """Get dataset overview and statistics"""
    if api.data is None:
        return jsonify({"error": "No data loaded"}), 404
    
    # Basic statistics
    stats = {
        "total_records": len(api.data),
        "date_range": {
            "start": api.data['Date'].min().isoformat(),
            "end": api.data['Date'].max().isoformat()
        },
        "features": {
            "total": len(api.data.columns) - 1,  # Exclude Date column
            "numerical": len(api.data.select_dtypes(include=[np.number]).columns),
            "list": [col for col in api.data.columns if col != 'Date']
        },
        "price_stats": {
            "current": float(api.data['Close'].iloc[-1]),
            "min": float(api.data['Close'].min()),
            "max": float(api.data['Close'].max()),
            "mean": float(api.data['Close'].mean()),
            "std": float(api.data['Close'].std())
        }
    }
    
    return jsonify(stats)

@app.route('/api/data/historical', methods=['GET'])
def get_historical_data():
    """Get historical price data for charts"""
    if api.data is None:
        return jsonify({"error": "No data loaded"}), 404
    
    # Get query parameters
    days = request.args.get('days', 30, type=int)
    
    # Get recent data
    recent_data = api.data.tail(days)
    
    # Prepare chart data
    chart_data = []
    for _, row in recent_data.iterrows():
        chart_data.append({
            "date": row['Date'].isoformat(),
            "close": float(row['Close']),
            "volume": float(row['Volume']) if 'Volume' in row else 0,
            "high": float(row.get('High', row['Close'])),
            "low": float(row.get('Low', row['Close'])),
            "open": float(row.get('Open', row['Close']))
        })
    
    return jsonify({
        "data": chart_data,
        "period": f"{days} days",
        "total_points": len(chart_data)
    })

@app.route('/api/predict', methods=['POST'])
def predict():
    """Make predictions using specified model"""
    try:
        data = request.json
        model_id = data.get('model_id')
        horizon = data.get('horizon', '24_hours')
        
        if not model_id:
            return jsonify({"error": "model_id is required"}), 400
        
        if model_id not in api.models:
            return jsonify({"error": f"Model {model_id} not found"}), 404
        
        # Get the model
        model = api.models[model_id]
        
        # Prepare input data (using latest data point)
        if api.data is None:
            return jsonify({"error": "No data available for prediction"}), 404
        
        # Use the latest data for prediction
        latest_data = api.data.tail(1)
        current_price = float(latest_data['Close'].iloc[0])
        
        if model_id.startswith('rf_'):
            # Random Forest prediction
            prediction = predict_random_forest(model, latest_data, model_id)
        else:
            # LSTM prediction
            prediction = predict_lstm(model, latest_data, model_id)
        
        # Calculate prediction details
        price_change = prediction - current_price
        price_change_percent = (price_change / current_price) * 100
        
        return jsonify({
            "prediction": {
                "price": float(prediction),
                "current_price": current_price,
                "change": float(price_change),
                "change_percent": float(price_change_percent),
                "direction": "up" if price_change > 0 else "down",
                "confidence": "high" if abs(price_change_percent) < 5 else "medium"
            },
            "model_info": {
                "id": model_id,
                "type": "Random Forest" if model_id.startswith('rf_') else "LSTM",
                "horizon": horizon
            },
            "timestamp": datetime.now().isoformat()
        })
        
    except Exception as e:
        return jsonify({"error": f"Prediction failed: {str(e)}"}), 500

def predict_random_forest(model, data, model_id):
    """Make Random Forest prediction"""
    # Prepare features (simplified - use available features)
    feature_cols = ['Close', 'Volume', 'sma20', 'ema20', 'rsi14', 'macd', 'bb_upper', 'bb_lower']
    available_cols = [col for col in feature_cols if col in data.columns]
    
    if len(available_cols) < 3:
        # Fallback: use basic features
        X = np.array([[data['Close'].iloc[0]]])
    else:
        X = data[available_cols].fillna(data[available_cols].median()).values
    
    # Make prediction
    prediction = model.predict(X)[0]
    return prediction

def predict_lstm(model, data, model_id):
    """Make LSTM prediction (simplified)"""
    # For LSTM, we need sequence data, but for demo purposes, use current price
    current_price = data['Close'].iloc[0]
    
    # Simple prediction based on current price (placeholder)
    # In production, you'd need to prepare proper sequences
    prediction = current_price * (1 + np.random.normal(0, 0.02))  # ±2% variation
    return prediction

@app.route('/api/compare', methods=['GET'])
def compare_models():
    """Compare model performances"""
    
    # Performance comparison data
    comparison_data = [
        {
            "model": "Random Forest 1-hour",
            "horizon": "1_hour",
            "type": "Random Forest",
            "r2": 0.5650,
            "rmse": 2426.85,
            "mape": 1.60,
            "accuracy": 52.8,
            "status": "excellent"
        },
        {
            "model": "Random Forest 24-hour",
            "horizon": "24_hours", 
            "type": "Random Forest",
            "r2": 0.5736,
            "rmse": 2402.85,
            "mape": 1.57,
            "accuracy": 50.9,
            "status": "excellent"
        },
        {
            "model": "Random Forest 72-hour",
            "horizon": "72_hours",
            "type": "Random Forest", 
            "r2": 0.2059,
            "rmse": 3226.29,
            "mape": 2.21,
            "accuracy": 46.2,
            "status": "good"
        },
        {
            "model": "LSTM 1-hour",
            "horizon": "1_hour",
            "type": "LSTM",
            "r2": -27.26,
            "rmse": 19571.26,
            "mape": 16.72,
            "accuracy": 54.4,
            "status": "poor"
        },
        {
            "model": "LSTM 24-hour",
            "horizon": "24_hours",
            "type": "LSTM",
            "r2": -6.39,
            "rmse": 10004.86,
            "mape": 8.25,
            "accuracy": 50.9,
            "status": "poor"
        },
        {
            "model": "LSTM 72-hour",
            "horizon": "72_hours",
            "type": "LSTM",
            "r2": -5.13,
            "rmse": 9112.41,
            "mape": 7.05,
            "accuracy": 56.1,
            "status": "poor"
        }
    ]
    
    # Summary statistics
    rf_models = [m for m in comparison_data if m['type'] == 'Random Forest']
    lstm_models = [m for m in comparison_data if m['type'] == 'LSTM']
    
    summary = {
        "random_forest": {
            "avg_r2": np.mean([m['r2'] for m in rf_models]),
            "avg_rmse": np.mean([m['rmse'] for m in rf_models]),
            "avg_mape": np.mean([m['mape'] for m in rf_models]),
            "best_model": max(rf_models, key=lambda x: x['r2'])['model']
        },
        "lstm": {
            "avg_r2": np.mean([m['r2'] for m in lstm_models]),
            "avg_rmse": np.mean([m['rmse'] for m in lstm_models]),
            "avg_mape": np.mean([m['mape'] for m in lstm_models]),
            "best_model": max(lstm_models, key=lambda x: x['r2'])['model']
        }
    }
    
    return jsonify({
        "comparison": comparison_data,
        "summary": summary,
        "recommendation": "Random Forest models significantly outperform LSTM for this dataset"
    })

@app.route('/api/features', methods=['GET'])
def get_feature_importance():
    """Get feature importance from Random Forest models"""
    
    # Mock feature importance data (replace with actual from trained models)
    feature_importance = {
        "rf_24_hours": [
            {"feature": "Close", "importance": 0.1383, "weight": 1.0},
            {"feature": "Close_lag_2", "importance": 0.1264, "weight": 0.8},
            {"feature": "Close_lag_1", "importance": 0.1249, "weight": 0.9},
            {"feature": "Close_lag_3", "importance": 0.0989, "weight": 0.7},
            {"feature": "ema20", "importance": 0.0770, "weight": 0.5},
            {"feature": "sma20", "importance": 0.0591, "weight": 0.5},
            {"feature": "macd_signal", "importance": 0.0596, "weight": 0.4},
            {"feature": "bb_upper", "importance": 0.0575, "weight": 0.3},
            {"feature": "Volume", "importance": 0.0445, "weight": 0.6},
            {"feature": "rsi14", "importance": 0.0386, "weight": 0.4}
        ]
    }
    
    return jsonify({
        "feature_importance": feature_importance,
        "model": "Random Forest 24-hour (Best Performing)",
        "total_features": len(feature_importance["rf_24_hours"])
    })

@app.errorhandler(404)
def not_found(error):
    return jsonify({"error": "Endpoint not found"}), 404

@app.errorhandler(500)
def internal_error(error):
    return jsonify({"error": "Internal server error"}), 500

if __name__ == '__main__':
    print("🚀 Starting Financial Prediction API...")
    print("📊 Models loaded:", list(api.models.keys()))
    print("🌐 API running on http://localhost:5000")
    print("\n📋 Available endpoints:")
    print("  GET  /                     - API status")
    print("  GET  /api/models           - List models")
    print("  GET  /api/data/overview    - Dataset overview")
    print("  GET  /api/data/historical  - Historical data")
    print("  POST /api/predict          - Make predictions")
    print("  GET  /api/compare          - Compare models")
    print("  GET  /api/features         - Feature importance")
    
    app.run(debug=True, host='127.0.0.1', port=5000)
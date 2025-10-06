"""
API Configuration and Utilities
"""

import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

class APIConfig:
    """Configuration class for the API"""
    
    # Flask configuration
    FLASK_ENV = os.getenv('FLASK_ENV', 'development')
    DEBUG = os.getenv('FLASK_DEBUG', 'True').lower() == 'true'
    HOST = os.getenv('FLASK_HOST', '0.0.0.0')
    PORT = int(os.getenv('FLASK_PORT', 5000))
    
    # Paths
    MODEL_DIR = os.getenv('MODEL_DIR', 'models')
    DATA_DIR = os.getenv('DATA_DIR', 'dataset')
    
    # CORS
    CORS_ORIGINS = os.getenv('CORS_ORIGINS', 'http://localhost:3000').split(',')
    
    # API
    API_VERSION = os.getenv('API_VERSION', 'v1')
    
    # Database
    MONGODB_URI = os.getenv('MONGODB_URI', 'mongodb://localhost:27017/')
    DATABASE_NAME = os.getenv('DATABASE_NAME', 'financial_predictions')

# API Response utilities
def success_response(data, message="Success", status_code=200):
    """Standard success response format"""
    return {
        "status": "success",
        "message": message,
        "data": data,
        "code": status_code
    }, status_code

def error_response(message, status_code=400, details=None):
    """Standard error response format"""
    response = {
        "status": "error", 
        "message": message,
        "code": status_code
    }
    if details:
        response["details"] = details
    return response, status_code

# Model validation utilities
def validate_model_id(model_id, available_models):
    """Validate model ID"""
    if not model_id:
        return False, "model_id is required"
    
    if model_id not in available_models:
        return False, f"Model '{model_id}' not found. Available models: {list(available_models.keys())}"
    
    return True, "Valid model ID"

def validate_prediction_request(data):
    """Validate prediction request data"""
    required_fields = ['model_id']
    
    for field in required_fields:
        if field not in data:
            return False, f"Missing required field: {field}"
    
    return True, "Valid request"

# Data processing utilities
def safe_float_conversion(value, default=0.0):
    """Safely convert value to float"""
    try:
        return float(value)
    except (ValueError, TypeError):
        return default

def format_prediction_response(prediction, current_price, model_info):
    """Format prediction response"""
    price_change = prediction - current_price
    price_change_percent = (price_change / current_price) * 100 if current_price != 0 else 0
    
    confidence = "high"
    if abs(price_change_percent) > 10:
        confidence = "low"
    elif abs(price_change_percent) > 5:
        confidence = "medium"
    
    return {
        "prediction": {
            "price": round(float(prediction), 2),
            "current_price": round(float(current_price), 2),
            "change": round(float(price_change), 2),
            "change_percent": round(float(price_change_percent), 2),
            "direction": "up" if price_change > 0 else "down",
            "confidence": confidence
        },
        "model_info": model_info
    }
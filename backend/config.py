# config.py
# Configuration settings for the financial ML project

import os
from typing import Dict, Any

# MongoDB Configuration
MONGODB_CONFIG = {
    # Local MongoDB (default for development)
    "CONNECTION_STRING": os.getenv("MONGODB_URI", "mongodb://localhost:27017/"),
    "DATABASE_NAME": os.getenv("DB_NAME", "financial_ml"),
    
    # Collection names
    "COLLECTIONS": {
        "HISTORICAL_DATA": "historical_data",
        "FEATURES": "features", 
        "NEWS": "news",
        "PREDICTIONS": "predictions",
        "MODELS": "ml_models"  # For storing model metadata
    }
}

# Dataset Configuration
DATASET_CONFIG = {
    "FOLDER": "dataset",
    "SUPPORTED_FORMATS": [".csv", ".json"],
    "DEFAULT_SYMBOLS": ["BTC-USD", "ETH-USD", "AAPL", "TSLA"],
    "DATE_RANGE": {
        "START": "2024-10-05",
        "END": "2025-10-05"
    }
}

# Feature Extraction Configuration
FEATURE_CONFIG = {
    "TECHNICAL_INDICATORS": {
        "RSI_PERIOD": 14,
        "SMA_SHORT": 20,
        "SMA_LONG": 50,
        "EMA_PERIOD": 20,
        "BOLLINGER_PERIOD": 20,
        "BOLLINGER_STD": 2,
        "MACD_FAST": 12,
        "MACD_SLOW": 26,
        "MACD_SIGNAL": 9,
        "VOLATILITY_PERIOD": 20
    },
    "NEWS_SENTIMENT": {
        "ENABLED": True,
        "DAYS_LOOKBACK": 365,
        "MIN_SENTIMENT_SCORE": -1.0,
        "MAX_SENTIMENT_SCORE": 1.0
    }
}

# ML Model Configuration
ML_CONFIG = {
    "MODELS": {
        "LSTM": {
            "SEQUENCE_LENGTH": 60,
            "EPOCHS": 100,
            "BATCH_SIZE": 32,
            "VALIDATION_SPLIT": 0.2
        },
        "RANDOM_FOREST": {
            "N_ESTIMATORS": 100,
            "MAX_DEPTH": 10,
            "TEST_SIZE": 0.2
        }
    },
    "FEATURES": [
        "close", "volume", "ret1", "vol20", "sma20", "sma50", 
        "ema20", "rsi14", "bb_upper", "bb_lower", "macd", 
        "macd_signal", "sent_mean", "sent_max", "headlines"
    ]
}

# API Configuration (for future use)
API_CONFIG = {
    "HOST": "localhost",
    "PORT": 8000,
    "DEBUG": True,
    "CORS_ORIGINS": ["http://localhost:3000"],  # React frontend
    "RATE_LIMIT": "100/minute"
}

def get_mongodb_uri() -> str:
    """Get MongoDB connection URI."""
    return MONGODB_CONFIG["CONNECTION_STRING"]

def get_database_name() -> str:
    """Get database name."""
    return MONGODB_CONFIG["DATABASE_NAME"]

def get_collection_name(collection_type: str) -> str:
    """Get collection name by type."""
    return MONGODB_CONFIG["COLLECTIONS"].get(collection_type.upper(), collection_type)

def get_supported_symbols() -> list:
    """Get list of supported symbols."""
    return DATASET_CONFIG["DEFAULT_SYMBOLS"]

def get_feature_list() -> list:
    """Get list of features for ML models."""
    return ML_CONFIG["FEATURES"]

def get_config_summary() -> Dict[str, Any]:
    """Get summary of all configuration settings."""
    return {
        "mongodb": MONGODB_CONFIG,
        "dataset": DATASET_CONFIG,
        "features": FEATURE_CONFIG,
        "ml": ML_CONFIG,
        "api": API_CONFIG
    }

if __name__ == "__main__":
    print("📋 Financial ML Project Configuration")
    print("=" * 40)
    print(f"Database: {get_database_name()}")
    print(f"MongoDB URI: {get_mongodb_uri()}")
    print(f"Supported symbols: {', '.join(get_supported_symbols())}")
    print(f"Feature count: {len(get_feature_list())}")
    print(f"Dataset folder: {DATASET_CONFIG['FOLDER']}")
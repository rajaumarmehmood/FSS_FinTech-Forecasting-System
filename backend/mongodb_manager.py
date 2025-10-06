# mongodb_manager.py
# MongoDB database manager for financial ML project

import os
import json
import pandas as pd
from datetime import datetime, timedelta
from pymongo import MongoClient, ASCENDING, DESCENDING, UpdateOne, InsertOne
from pymongo.collection import Collection
from pymongo.database import Database
from typing import Dict, List, Optional, Any
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class FinancialDataManager:
    """MongoDB manager for storing and retrieving financial data, features, and predictions."""
    
    def __init__(self, connection_string: str = "mongodb://localhost:27017/", db_name: str = "financial_ml"):
        """
        Initialize MongoDB connection.
        
        Args:
            connection_string: MongoDB connection string (default: local MongoDB)
            db_name: Database name for the project
        """
        self.connection_string = connection_string
        self.db_name = db_name
        self.client = None
        self.db = None
        self.connect()
    
    def connect(self) -> bool:
        """Establish connection to MongoDB."""
        try:
            self.client = MongoClient(self.connection_string)
            self.db = self.client[self.db_name]
            # Test connection
            self.client.admin.command('ping')
            logger.info(f"✅ Connected to MongoDB database: {self.db_name}")
            self._create_indexes()
            return True
        except Exception as e:
            logger.error(f"❌ Failed to connect to MongoDB: {e}")
            return False
    
    def _create_indexes(self):
        """Create indexes for efficient querying."""
        try:
            # Historical data indexes
            self.db.historical_data.create_index([("symbol", ASCENDING), ("date", ASCENDING)], unique=True)
            self.db.historical_data.create_index([("symbol", ASCENDING), ("date", DESCENDING)])
            
            # Features indexes  
            self.db.features.create_index([("symbol", ASCENDING), ("date", ASCENDING)], unique=True)
            self.db.features.create_index([("symbol", ASCENDING), ("date", DESCENDING)])
            
            # Predictions indexes
            self.db.predictions.create_index([("symbol", ASCENDING), ("prediction_date", DESCENDING)])
            self.db.predictions.create_index([("model_name", ASCENDING), ("created_at", DESCENDING)])
            
            # News indexes
            self.db.news.create_index([("symbol", ASCENDING), ("date", ASCENDING)])
            self.db.news.create_index([("date", DESCENDING)])
            
            logger.info("✅ Database indexes created")
        except Exception as e:
            logger.warning(f"⚠️ Index creation warning: {e}")
    
    def store_historical_data(self, symbol: str, df: pd.DataFrame) -> bool:
        """
        Store historical price and volume data.
        
        Args:
            symbol: Stock/crypto symbol (e.g., 'BTC-USD', 'AAPL')
            df: DataFrame with Date, Close, Volume columns
            
        Returns:
            True if successful, False otherwise
        """
        try:
            df_copy = df.copy()
            
            # Ensure Date column is datetime
            if 'Date' in df_copy.columns:
                df_copy['Date'] = pd.to_datetime(df_copy['Date'])
            else:
                df_copy['Date'] = pd.to_datetime(df_copy.index)
            
            # Prepare documents for insertion
            documents = []
            for _, row in df_copy.iterrows():
                doc = {
                    "symbol": symbol,
                    "date": row['Date'],
                    "close": float(row['Close']),
                    "volume": float(row['Volume']),
                    "created_at": datetime.utcnow()
                }
                documents.append(doc)
            
            # Bulk insert with upsert (update if exists)
            operations = []
            for doc in documents:
                operations.append(
                    UpdateOne(
                        {"symbol": doc["symbol"], "date": doc["date"]},
                        {"$set": doc},
                        upsert=True
                    )
                )
            
            if operations:
                result = self.db.historical_data.bulk_write(operations)
                logger.info(f"✅ Stored {len(documents)} historical records for {symbol}")
                return True
            
        except Exception as e:
            logger.error(f"❌ Failed to store historical data for {symbol}: {e}")
            return False
    
    def store_features(self, symbol: str, df: pd.DataFrame) -> bool:
        """
        Store comprehensive features (technical indicators + sentiment).
        
        Args:
            symbol: Stock/crypto symbol
            df: DataFrame with all features
            
        Returns:
            True if successful, False otherwise
        """
        try:
            df_copy = df.copy()
            
            # Ensure Date column is datetime
            if 'Date' in df_copy.columns:
                df_copy['Date'] = pd.to_datetime(df_copy['Date'])
            else:
                df_copy['Date'] = pd.to_datetime(df_copy.index)
            
            # Prepare documents
            documents = []
            for _, row in df_copy.iterrows():
                doc = {
                    "symbol": symbol,
                    "date": row['Date'],
                    "created_at": datetime.utcnow()
                }
                
                # Add all feature columns
                for col in df_copy.columns:
                    if col not in ['Date']:
                        value = row[col]
                        # Handle different data types
                        if pd.isna(value):
                            doc[col.lower()] = None
                        elif isinstance(value, (int, float)):
                            doc[col.lower()] = float(value)
                        else:
                            doc[col.lower()] = str(value)
                
                documents.append(doc)
            
            # Bulk upsert
            operations = []
            for doc in documents:
                operations.append(
                    UpdateOne(
                        {"symbol": doc["symbol"], "date": doc["date"]},
                        {"$set": doc},
                        upsert=True
                    )
                )
            
            if operations:
                result = self.db.features.bulk_write(operations)
                logger.info(f"✅ Stored {len(documents)} feature records for {symbol}")
                return True
                
        except Exception as e:
            logger.error(f"❌ Failed to store features for {symbol}: {e}")
            return False
    
    def store_news_sentiment(self, symbol: str, df: pd.DataFrame) -> bool:
        """
        Store news sentiment data.
        
        Args:
            symbol: Stock/crypto symbol
            df: DataFrame with news sentiment data
            
        Returns:
            True if successful, False otherwise
        """
        try:
            df_copy = df.copy()
            
            # Convert date column
            if 'date' in df_copy.columns:
                df_copy['date'] = pd.to_datetime(df_copy['date'])
            elif 'datetime' in df_copy.columns:
                df_copy['date'] = pd.to_datetime(df_copy['datetime'])
            
            documents = []
            for _, row in df_copy.iterrows():
                doc = {
                    "symbol": symbol,
                    "date": row['date'],
                    "title": str(row.get('title', '')),
                    "sentiment": float(row.get('sentiment', 0.0)),
                    "publisher": str(row.get('publisher', '')),
                    "link": str(row.get('link', '')),
                    "created_at": datetime.utcnow()
                }
                documents.append(doc)
            
            if documents:
                self.db.news.insert_many(documents)
                logger.info(f"✅ Stored {len(documents)} news records for {symbol}")
                return True
                
        except Exception as e:
            logger.error(f"❌ Failed to store news data for {symbol}: {e}")
            return False
    
    def store_predictions(self, symbol: str, model_name: str, predictions: List[Dict]) -> bool:
        """
        Store model predictions.
        
        Args:
            symbol: Stock/crypto symbol
            model_name: Name of the ML model used
            predictions: List of prediction dictionaries
            
        Returns:
            True if successful, False otherwise
        """
        try:
            documents = []
            for pred in predictions:
                doc = {
                    "symbol": symbol,
                    "model_name": model_name,
                    "prediction_date": pred.get('date'),
                    "predicted_price": float(pred.get('predicted_price', 0)),
                    "actual_price": float(pred.get('actual_price', 0)) if pred.get('actual_price') else None,
                    "confidence": float(pred.get('confidence', 0)) if pred.get('confidence') else None,
                    "features_used": pred.get('features_used', []),
                    "created_at": datetime.utcnow()
                }
                documents.append(doc)
            
            if documents:
                self.db.predictions.insert_many(documents)
                logger.info(f"✅ Stored {len(documents)} predictions for {symbol} using {model_name}")
                return True
                
        except Exception as e:
            logger.error(f"❌ Failed to store predictions: {e}")
            return False
    
    def get_historical_data(self, symbol: str, start_date: Optional[datetime] = None, 
                           end_date: Optional[datetime] = None) -> pd.DataFrame:
        """
        Retrieve historical data for a symbol.
        
        Args:
            symbol: Stock/crypto symbol
            start_date: Start date filter (optional)
            end_date: End date filter (optional)
            
        Returns:
            DataFrame with historical data
        """
        try:
            query = {"symbol": symbol}
            
            if start_date or end_date:
                date_filter = {}
                if start_date:
                    date_filter["$gte"] = start_date
                if end_date:
                    date_filter["$lte"] = end_date
                query["date"] = date_filter
            
            cursor = self.db.historical_data.find(query).sort("date", ASCENDING)
            data = list(cursor)
            
            if data:
                df = pd.DataFrame(data)
                df = df[['date', 'close', 'volume']].rename(columns={
                    'date': 'Date', 'close': 'Close', 'volume': 'Volume'
                })
                return df
            else:
                return pd.DataFrame()
                
        except Exception as e:
            logger.error(f"❌ Failed to retrieve historical data for {symbol}: {e}")
            return pd.DataFrame()
    
    def get_features(self, symbol: str, start_date: Optional[datetime] = None,
                    end_date: Optional[datetime] = None) -> pd.DataFrame:
        """
        Retrieve feature data for a symbol.
        
        Args:
            symbol: Stock/crypto symbol
            start_date: Start date filter (optional)
            end_date: End date filter (optional)
            
        Returns:
            DataFrame with features
        """
        try:
            query = {"symbol": symbol}
            
            if start_date or end_date:
                date_filter = {}
                if start_date:
                    date_filter["$gte"] = start_date
                if end_date:
                    date_filter["$lte"] = end_date
                query["date"] = date_filter
            
            cursor = self.db.features.find(query).sort("date", ASCENDING)
            data = list(cursor)
            
            if data:
                df = pd.DataFrame(data)
                # Remove MongoDB metadata columns
                df = df.drop(['_id', 'symbol', 'created_at'], axis=1, errors='ignore')
                return df
            else:
                return pd.DataFrame()
                
        except Exception as e:
            logger.error(f"❌ Failed to retrieve features for {symbol}: {e}")
            return pd.DataFrame()
    
    def get_predictions(self, symbol: str, model_name: Optional[str] = None,
                       limit: int = 100) -> pd.DataFrame:
        """
        Retrieve predictions for a symbol.
        
        Args:
            symbol: Stock/crypto symbol
            model_name: Filter by model name (optional)
            limit: Maximum number of records to return
            
        Returns:
            DataFrame with predictions
        """
        try:
            query = {"symbol": symbol}
            if model_name:
                query["model_name"] = model_name
            
            cursor = self.db.predictions.find(query).sort("prediction_date", DESCENDING).limit(limit)
            data = list(cursor)
            
            if data:
                df = pd.DataFrame(data)
                df = df.drop(['_id'], axis=1, errors='ignore')
                return df
            else:
                return pd.DataFrame()
                
        except Exception as e:
            logger.error(f"❌ Failed to retrieve predictions for {symbol}: {e}")
            return pd.DataFrame()
    
    def get_available_symbols(self) -> List[str]:
        """Get list of all available symbols in the database."""
        try:
            symbols = self.db.historical_data.distinct("symbol")
            return sorted(symbols)
        except Exception as e:
            logger.error(f"❌ Failed to get available symbols: {e}")
            return []
    
    def get_database_stats(self) -> Dict[str, Any]:
        """Get database statistics."""
        try:
            stats = {
                "collections": {},
                "total_symbols": len(self.get_available_symbols()),
                "database_size": self.db.command("dbStats")
            }
            
            collections = ["historical_data", "features", "news", "predictions"]
            for collection in collections:
                count = self.db[collection].count_documents({})
                stats["collections"][collection] = count
            
            return stats
        except Exception as e:
            logger.error(f"❌ Failed to get database stats: {e}")
            return {}
    
    def close_connection(self):
        """Close MongoDB connection."""
        if self.client:
            self.client.close()
            logger.info("✅ MongoDB connection closed")


def import_csv_to_mongodb(csv_folder: str = "dataset", db_manager: Optional[FinancialDataManager] = None):
    """
    Import all CSV files from the dataset folder into MongoDB.
    
    Args:
        csv_folder: Path to folder containing CSV files
        db_manager: FinancialDataManager instance (creates new if None)
    """
    if db_manager is None:
        db_manager = FinancialDataManager()
    
    if not db_manager.client:
        logger.error("❌ Not connected to MongoDB")
        return
    
    csv_files = [f for f in os.listdir(csv_folder) if f.endswith('.csv')]
    
    for csv_file in csv_files:
        file_path = os.path.join(csv_folder, csv_file)
        
        try:
            df = pd.read_csv(file_path)
            
            if csv_file.startswith('features_'):
                # Extract symbol from filename
                symbol = csv_file.replace('features_', '').replace('.csv', '').replace('_', '-')
                db_manager.store_features(symbol, df)
                
            elif csv_file.startswith('news_'):
                # Extract symbol from filename  
                symbol = csv_file.replace('news_', '').replace('.csv', '').replace('_', '-')
                db_manager.store_news_sentiment(symbol, df)
                
            elif csv_file.startswith('data_'):
                # Basic historical data
                symbol = csv_file.replace('data_', '').replace('.csv', '').replace('_', '-')
                db_manager.store_historical_data(symbol, df)
                
        except Exception as e:
            logger.error(f"❌ Failed to import {csv_file}: {e}")
    
    logger.info("✅ CSV import completed")


if __name__ == "__main__":
    # Example usage
    db = FinancialDataManager()
    
    if db.client:
        print("🚀 MongoDB connection successful!")
        print("Available functions:")
        print("  - store_historical_data(symbol, dataframe)")
        print("  - store_features(symbol, dataframe)")
        print("  - store_news_sentiment(symbol, dataframe)")
        print("  - store_predictions(symbol, model_name, predictions)")
        print("  - get_historical_data(symbol)")
        print("  - get_features(symbol)")
        print("  - get_predictions(symbol)")
        print("  - get_available_symbols()")
        print("  - get_database_stats()")
        print("\n📊 To import your CSV datasets:")
        print("  from mongodb_manager import import_csv_to_mongodb")
        print("  import_csv_to_mongodb('dataset')")
    else:
        print("❌ MongoDB connection failed!")
        print("Make sure MongoDB is running on localhost:27017")
        print("Or update the connection string in the FinancialDataManager constructor")
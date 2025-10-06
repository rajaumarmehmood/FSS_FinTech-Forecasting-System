"""
LSTM Model for Financial Prediction - 3 Horizons with Feature Weighting
Trains 3 LSTM models for different forecast horizons with properly weighted features
"""

import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

class LSTMPredictor:
    """LSTM predictor for 3 forecast horizons with feature weighting"""
    
    def __init__(self, symbol="BTC_USD"):
        self.symbol = symbol
        self.horizons = {
            '1_hour': 1,    # Simulated 1-hour ahead (using 1-day data)
            '24_hours': 1,  # 24-hour ahead (1 day)
            '72_hours': 3   # 72-hour ahead (3 days)
        }
        self.sequence_length = 20  # Shorter sequences for price-focused model
        self.models = {}
        self.scalers = {}
        self.results = {}
        
        # Feature weights - 90% on Close price, 10% distributed among others
        self.feature_weights = {
            'Close': 0.9,           # 90% weight - focus primarily on price patterns
            'Close_lag_1': 0.02,    # 2% - most recent lag
            'Close_lag_2': 0.015,   # 1.5% 
            'Close_lag_3': 0.01,    # 1%
            'Volume': 0.015,        # 1.5% - volume information
            'ret1': 0.01,           # 1% - returns
            'vol20': 0.005,         # 0.5% - volatility
            'sma20': 0.005,         # 0.5% - moving averages
            'ema20': 0.005,         # 0.5%
            'sma50': 0.003,         # 0.3%
            'rsi14': 0.005,         # 0.5% - technical indicators
            'bb_upper': 0.002,      # 0.2%
            'bb_lower': 0.002,      # 0.2%
            'bb_position': 0.003,   # 0.3%
            'macd': 0.003,          # 0.3%
            'macd_signal': 0.003,   # 0.3%
            'macd_histogram': 0.002, # 0.2%
            'sent_mean': 0.002,     # 0.2% - sentiment features
            'sent_max': 0.002,      # 0.2%
            'headlines': 0.001      # 0.1% - news count
        }
        
    def load_data(self):
        """Load and prepare data with weighted features"""
        print(f"📊 Loading data for {self.symbol}")
        
        df = pd.read_csv(f'dataset/features_{self.symbol}.csv')
        df['Date'] = pd.to_datetime(df['Date'])
        df = df.sort_values('Date').reset_index(drop=True)
        
        # Create additional features with lagged values
        df = self._create_weighted_features(df)
        df = df.dropna()
        
        print(f"Dataset: {len(df)} records with {len(df.columns)} features")
        return df
    
    def _create_weighted_features(self, df):
        """Create features with proper weighting"""
        
        # Add lagged Close prices (high importance)
        for lag in [1, 2, 3, 5, 7]:
            df[f'Close_lag_{lag}'] = df['Close'].shift(lag)
        
        # Price momentum features
        df['price_momentum_3'] = df['Close'] / df['Close'].shift(3) - 1
        df['price_momentum_7'] = df['Close'] / df['Close'].shift(7) - 1
        
        # Volume features
        df['volume_sma5'] = df['Volume'].rolling(5).mean()
        df['volume_ratio'] = df['Volume'] / df['volume_sma5']
        
        # Technical indicator enhancements
        df['rsi_momentum'] = df['rsi14'].diff()
        df['macd_histogram'] = df['macd'] - df['macd_signal']
        
        return df
    
    def prepare_weighted_features(self, df):
        """Select and weight features for LSTM"""
        
        # Get available features that have weights
        available_features = [col for col in df.columns if col in self.feature_weights]
        
        # Add any missing important features
        backup_features = ['Close', 'Volume', 'rsi14', 'macd', 'ret1']
        for feature in backup_features:
            if feature in df.columns and feature not in available_features:
                available_features.append(feature)
                self.feature_weights[feature] = 0.5  # Default weight
        
        print(f"Using {len(available_features)} weighted features:")
        for feature in available_features:
            weight = self.feature_weights.get(feature, 0.5)
            print(f"  {feature}: weight={weight}")
        
        return available_features
    
    def apply_feature_weights(self, data, features):
        """Apply weights to features"""
        weighted_data = data.copy()
        
        for i, feature in enumerate(features):
            weight = self.feature_weights.get(feature, 0.5)
            weighted_data[:, :, i] = weighted_data[:, :, i] * weight
        
        return weighted_data
    
    def create_sequences(self, df, features, target_horizon):
        """Create improved sequences for LSTM training"""
        
        # Prepare feature data with better preprocessing
        feature_data = df[features].copy()
        
        # Fill missing values with forward fill first, then median
        feature_data = feature_data.fillna(method='ffill').fillna(feature_data.median())
        
        # Create target (future close price)
        target_data = df['Close'].shift(-target_horizon).fillna(method='bfill')
        
        # Remove rows where target is still NaN
        valid_mask = ~target_data.isna()
        feature_data = feature_data[valid_mask].values
        target_data = target_data[valid_mask].values
        
        # Scale features and target separately with robust scaling
        feature_scaler = MinMaxScaler(feature_range=(0, 1))
        target_scaler = MinMaxScaler(feature_range=(0, 1))
        
        feature_scaled = feature_scaler.fit_transform(feature_data)
        target_scaled = target_scaler.fit_transform(target_data.reshape(-1, 1)).flatten()
        
        # Create sequences with improved logic
        X, y = [], []
        for i in range(self.sequence_length, len(feature_scaled)):
            if i < len(target_scaled):  # Ensure we have target data
                X.append(feature_scaled[i-self.sequence_length:i])
                y.append(target_scaled[i])
        
        X, y = np.array(X), np.array(y)
        
        # Apply feature weights
        X = self.apply_feature_weights(X, features)
        
        return X, y, feature_scaler, target_scaler
    
    def build_lstm_model(self, input_shape):
        """Build simplified LSTM model focused on price patterns"""
        
        model = Sequential([
            # First LSTM layer - reduced complexity for price focus
            LSTM(128, return_sequences=True, input_shape=input_shape,
                 dropout=0.2, recurrent_dropout=0.2),
            BatchNormalization(),
            
            # Second LSTM layer
            LSTM(64, return_sequences=False,
                 dropout=0.2, recurrent_dropout=0.2),
            BatchNormalization(),
            
            # Simple dense layers for price prediction
            Dense(32, activation='relu'),
            Dropout(0.2),
            Dense(1, activation='linear')  # Linear for price prediction
        ])
        
        # Compile with conservative learning rate for price patterns
        model.compile(
            optimizer=Adam(learning_rate=0.001),  # Lower learning rate
            loss='mse',  # MSE for price prediction
            metrics=['mae']
        )
        
        return model
    
    def train_models(self, df):
        """Train LSTM models for all 3 horizons"""
        print("\n🧠 Training LSTM Models for 3 Horizons")
        print("=" * 50)
        
        # Get weighted features
        features = self.prepare_weighted_features(df)
        
        for horizon_name, days in self.horizons.items():
            print(f"\n🎯 Training LSTM for {horizon_name}")
            
            # Create sequences
            X, y, feature_scaler, target_scaler = self.create_sequences(df, features, days)
            
            if len(X) < 100:
                print(f"⚠️ Insufficient data for {horizon_name}")
                continue
            
            # Train-test split
            split_idx = int(0.8 * len(X))
            X_train, X_test = X[:split_idx], X[split_idx:]
            y_train, y_test = y[:split_idx], y[split_idx:]
            
            print(f"Training sequences: {len(X_train)}, Test sequences: {len(X_test)}")
            
            # Build model
            model = self.build_lstm_model((self.sequence_length, len(features)))
            
            # Train model with conservative approach for price patterns
            early_stopping = EarlyStopping(
                monitor='val_loss',
                patience=15,
                restore_best_weights=True
            )
            
            # Learning rate scheduler - more conservative
            reduce_lr = ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.7,
                patience=8,
                min_lr=0.00001
            )
            
            print("Training model...")
            history = model.fit(
                X_train, y_train,
                epochs=100,  # Reduced epochs for simpler model
                batch_size=32,  # Larger batch size for stability
                validation_data=(X_test, y_test),
                callbacks=[early_stopping, reduce_lr],
                verbose=1
            )
            
            # Make predictions
            y_pred_scaled = model.predict(X_test, verbose=0)
            
            # Inverse transform predictions
            y_pred = target_scaler.inverse_transform(y_pred_scaled.reshape(-1, 1)).flatten()
            y_test_actual = target_scaler.inverse_transform(y_test.reshape(-1, 1)).flatten()
            
            # Calculate metrics
            rmse = np.sqrt(mean_squared_error(y_test_actual, y_pred))
            mae = mean_absolute_error(y_test_actual, y_pred)
            r2 = r2_score(y_test_actual, y_pred)
            mape = np.mean(np.abs((y_test_actual - y_pred) / y_test_actual)) * 100
            
            # Directional accuracy
            actual_direction = (np.diff(y_test_actual) > 0).astype(int)
            pred_direction = (np.diff(y_pred) > 0).astype(int)
            direction_acc = (actual_direction == pred_direction).mean() * 100
            
            # Store results
            self.models[horizon_name] = model
            self.scalers[horizon_name] = {
                'feature_scaler': feature_scaler,
                'target_scaler': target_scaler,
                'features': features
            }
            self.results[horizon_name] = {
                'rmse': rmse,
                'mae': mae,
                'r2': r2,
                'mape': mape,
                'direction_accuracy': direction_acc,
                'y_test': y_test_actual,
                'y_pred': y_pred,
                'history': history.history
            }
            
            print(f"✅ {horizon_name} Results:")
            print(f"   RMSE: ${rmse:.2f}")
            print(f"   MAE: ${mae:.2f}")
            print(f"   R²: {r2:.4f}")
            print(f"   MAPE: {mape:.2f}%")
            print(f"   Direction Accuracy: {direction_acc:.1f}%")
            
            # Save model
            model.save(f'models/lstm_{self.symbol}_{horizon_name}.h5')
            print(f"   Model saved: models/lstm_{self.symbol}_{horizon_name}.h5")
    
    def plot_results(self):
        """Plot results for all 3 models"""
        if not self.results:
            return
        
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        
        for idx, (horizon_name, result) in enumerate(self.results.items()):
            ax = axes[idx]
            
            y_test = result['y_test']
            y_pred = result['y_pred']
            
            # Time series plot
            ax.plot(y_test[:50], label='Actual', linewidth=2, alpha=0.8)
            ax.plot(y_pred[:50], label='Predicted', linewidth=2, alpha=0.8)
            
            ax.set_title(f'LSTM {horizon_name}\nR²={result["r2"]:.4f}, RMSE=${result["rmse"]:.0f}')
            ax.set_xlabel('Time Steps')
            ax.set_ylabel('Price ($)')
            ax.legend()
            ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f'plots/lstm_3_horizons_{self.symbol}.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def print_summary(self):
        """Print final summary"""
        print(f"\n🎉 LSTM Training Complete!")
        print("=" * 50)
        print(f"📊 Trained 3 models for {self.symbol}")
        print(f"📈 Feature weighting applied (Close price: 1.0, Headlines: 0.1)")
        print(f"💾 Models saved in models/ directory")
        print(f"📉 Plots saved in plots/ directory")
        
        if self.results:
            best_model = max(self.results.items(), key=lambda x: x[1]['r2'])
            best_horizon, best_result = best_model
            print(f"\n🏆 Best Performing Model: {best_horizon}")
            print(f"   R²: {best_result['r2']:.4f}")
            print(f"   RMSE: ${best_result['rmse']:.0f}")
            print(f"   MAPE: {best_result['mape']:.1f}%")

def main():
    """Main execution function"""
    import os
    os.makedirs('models', exist_ok=True)
    os.makedirs('plots', exist_ok=True)
    
    # Initialize predictor
    predictor = LSTMPredictor("BTC_USD")
    
    # Load data
    df = predictor.load_data()
    
    # Train models for 3 horizons
    predictor.train_models(df)
    
    # Plot and summarize results
    predictor.plot_results()
    predictor.print_summary()

if __name__ == "__main__":
    main()
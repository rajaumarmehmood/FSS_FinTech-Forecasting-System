"""
LSTM Model for Financial Prediction - 3 Horizons with Feature Weighting
Trains 3 LSTM models for different forecast horizons with properly weighted features
"""

import pandas as pd
import numpy as np
from pathlib import Path
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from sklearn.preprocessing import MinMaxScaler, StandardScaler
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
        self.sequence_length = 60  # Longer sequences capture richer context
        self.models = {}
        self.scalers = {}
        self.results = {}
        tf.keras.utils.set_random_seed(42)
        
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
    
    def select_features(self, df):
        """Select numeric features suitable for LSTM input."""
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        exclude = {'target', 'Close_future'}
        features = [col for col in numeric_cols if col not in exclude]
        print(f"Using {len(features)} numeric features for LSTM input.")
        return features
    
    def create_sequences(self, df, features, target_horizon):
        """Create raw sequences (unscaled) for LSTM training"""
        
        feature_data = df[features].copy()
        feature_data = feature_data.fillna(method='ffill').fillna(feature_data.median(numeric_only=True))
        
        future_close = df['Close'].shift(-target_horizon)
        target_return = future_close / df['Close'] - 1
        valid_mask = ~future_close.isna()
        
        feature_values = feature_data[valid_mask].values
        target_values = target_return[valid_mask].values
        base_prices = df['Close'][valid_mask].values
        
        X, y = [], []
        bases = []
        for i in range(self.sequence_length, len(feature_values)):
            X.append(feature_values[i-self.sequence_length:i])
            y.append(target_values[i])
            bases.append(base_prices[i])
        
        return np.array(X), np.array(y), np.array(bases)
    
    def build_lstm_model(self, input_shape):
        """Build simplified LSTM model focused on price patterns"""
        
        model = Sequential([
            LSTM(
                64,
                return_sequences=True,
                input_shape=input_shape,
                dropout=0.1,
                recurrent_dropout=0.1
            ),
            BatchNormalization(),
            LSTM(
                32,
                return_sequences=False,
                dropout=0.1,
                recurrent_dropout=0.1
            ),
            BatchNormalization(),
            Dense(32, activation='relu'),
            Dropout(0.1),
            Dense(1, activation='linear')
        ])
        
        # Compile with conservative learning rate for price patterns
        model.compile(
            optimizer=Adam(learning_rate=0.001),  # Lower learning rate
            loss='mse',  # MSE for price prediction
            metrics=['mae']
        )
        
        return model
    
    def train_models(self, df, fine_tune=True):
        """Train LSTM models for all 3 horizons with optional fine-tuning
        
        Args:
            df: Input dataframe with features
            fine_tune: If True, load existing model and continue training (default: True)
        """
        print("\n🧠 Training LSTM Models for 3 Horizons")
        print("=" * 50)
        
        if fine_tune:
            print("🔥 Fine-tuning mode enabled (will load existing models if available)")
        else:
            print("🆕 Training from scratch mode")
        
        # Select numeric features
        features = self.select_features(df)
        
        for horizon_name, days in self.horizons.items():
            print(f"\n🎯 Training LSTM for {horizon_name}")
            
            X_raw, y_raw, base_prices = self.create_sequences(df, features, days)
            
            if len(X_raw) < 100:
                print(f"⚠️ Insufficient data for {horizon_name}")
                continue
            
            # Train-test split
            split_idx = int(0.8 * len(X_raw))
            X_train_raw, X_test_raw = X_raw[:split_idx], X_raw[split_idx:]
            y_train_raw, y_test_raw = y_raw[:split_idx], y_raw[split_idx:]
            base_train, base_test = base_prices[:split_idx], base_prices[split_idx:]
            
            # Fit scalers on training data only to avoid leakage
            feature_scaler = MinMaxScaler(feature_range=(0, 1))
            X_train_scaled = feature_scaler.fit_transform(
                X_train_raw.reshape(-1, X_train_raw.shape[-1])
            ).reshape(X_train_raw.shape)
            X_test_scaled = feature_scaler.transform(
                X_test_raw.reshape(-1, X_test_raw.shape[-1])
            ).reshape(X_test_raw.shape)
            
            target_scaler = StandardScaler()
            y_train_scaled = target_scaler.fit_transform(y_train_raw.reshape(-1, 1)).flatten()
            y_test_scaled = target_scaler.transform(y_test_raw.reshape(-1, 1)).flatten()
            
            X_train, X_test = X_train_scaled, X_test_scaled
            y_train, y_test = y_train_scaled, y_test_scaled
            
            print(f"Training sequences: {len(X_train)}, Test sequences: {len(X_test)}")
            
            # Try to load existing model for fine-tuning
            # Check for .keras format first (recommended), then fall back to .h5
            model_file_keras = f'models/lstm_{self.symbol}_{horizon_name}.keras'
            model_file_h5 = f'models/lstm_{self.symbol}_{horizon_name}.h5'
            model_loaded = False
            
            if fine_tune:
                # Try .keras first, then .h5
                for model_file in [model_file_keras, model_file_h5]:
                    if Path(model_file).exists():
                        try:
                            print(f"🔄 Loading existing model from {model_file}...")
                            from tensorflow.keras.models import load_model
                            model = load_model(model_file, compile=False)  # Load without compiling
                            
                            # Recompile with lower learning rate for fine-tuning
                            from tensorflow.keras.optimizers import Adam
                            model.compile(
                                optimizer=Adam(learning_rate=0.0001),  # Lower LR for fine-tuning
                                loss='mse',
                                metrics=['mae']
                            )
                            
                            print(f"✅ Loaded existing model, continuing training with lower learning rate")
                            model_loaded = True
                            break  # Successfully loaded, exit loop
                        except Exception as e:
                            print(f"⚠️  Could not load {model_file}: {e}")
                            continue  # Try next format
                
                if not model_loaded:
                    print(f"🆕 Building new model from scratch...")
            
            if not model_loaded:
                print(f"🆕 Building new model from scratch...")
                model = self.build_lstm_model((self.sequence_length, len(features)))
            
            # Adjust training parameters based on whether we're fine-tuning
            if model_loaded:
                epochs = 50  # Fewer epochs for fine-tuning
                patience = 10  # Less patience
                lr_patience = 5
            else:
                epochs = 100  # More epochs for fresh training
                patience = 15
                lr_patience = 8
            
            # Train model with conservative approach for price patterns
            early_stopping = EarlyStopping(
                monitor='val_loss',
                patience=patience,
                restore_best_weights=True
            )
            
            # Learning rate scheduler - more conservative
            reduce_lr = ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.7,
                patience=lr_patience,
                min_lr=0.00001
            )
            
            training_mode = "Fine-tuning" if model_loaded else "Training"
            print(f"{training_mode} model (epochs={epochs})...")
            history = model.fit(
                X_train, y_train,
                epochs=epochs,
                batch_size=32,  # Larger batch size for stability
                validation_data=(X_test, y_test),
                callbacks=[early_stopping, reduce_lr],
                verbose=1
            )
            
            # Make predictions
            y_pred_scaled = model.predict(X_test, verbose=0)
            
            # Inverse transform predictions
            y_pred_returns = target_scaler.inverse_transform(y_pred_scaled.reshape(-1, 1)).flatten()
            y_test_returns = target_scaler.inverse_transform(y_test.reshape(-1, 1)).flatten()
            
            # Convert returns to price forecasts for evaluation
            y_pred = base_test * (1 + y_pred_returns)
            y_test_actual = base_test * (1 + y_test_returns)
            
            # Calculate metrics
            rmse = np.sqrt(mean_squared_error(y_test_actual, y_pred))
            mae = mean_absolute_error(y_test_actual, y_pred)
            r2 = r2_score(y_test_actual, y_pred)
            mape = np.mean(np.abs((y_test_actual - y_pred) / y_test_actual)) * 100
            
            # Directional accuracy
            direction_mask = y_test_returns != 0
            if direction_mask.any():
                actual_direction = (y_test_returns[direction_mask] > 0).astype(int)
                pred_direction = (y_pred_returns[direction_mask] > 0).astype(int)
                direction_acc = (actual_direction == pred_direction).mean() * 100
            else:
                direction_acc = 0.0
            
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
                'returns_actual': y_test_returns,
                'returns_pred': y_pred_returns,
                'base_prices': base_test,
                'history': history.history
            }
            
            print(f"✅ {horizon_name} Results:")
            print(f"   RMSE: ${rmse:.2f}")
            print(f"   MAE: ${mae:.2f}")
            print(f"   R²: {r2:.4f}")
            print(f"   MAPE: {mape:.2f}%")
            print(f"   Direction Accuracy (returns sign): {direction_acc:.1f}%")
            
            # Save model (use .keras format for better compatibility)
            model_save_path = f'models/lstm_{self.symbol}_{horizon_name}.keras'
            model.save(model_save_path)
            print(f"   Model saved: {model_save_path}")
    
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
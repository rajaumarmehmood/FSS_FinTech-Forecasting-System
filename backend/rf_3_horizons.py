"""
Random Forest Model for Financial Prediction - 3 Horizons with Feature Weighting
Trains 3 Random Forest models for different forecast horizons with properly weighted features
"""

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import matplotlib.pyplot as plt
import joblib
import warnings
warnings.filterwarnings('ignore')

class RandomForestPredictor:
    """Random Forest predictor for 3 forecast horizons with feature weighting"""
    
    def __init__(self, symbol="BTC_USD"):
        self.symbol = symbol
        self.horizons = {
            '1_hour': 1,    # Simulated 1-hour ahead (using 1-day data)
            '24_hours': 1,  # 24-hour ahead (1 day)
            '72_hours': 3   # 72-hour ahead (3 days)
        }
        self.models = {}
        self.scalers = {}
        self.results = {}
        
        # Feature weights - Higher weight = more important for prediction
        self.feature_weights = {
            'Close': 1.0,           # Highest weight - current price is most important
            'Close_lag_1': 0.9,     # Recent price history
            'Close_lag_2': 0.8,
            'Close_lag_3': 0.7,
            'Close_lag_5': 0.6,
            'price_vs_sma20': 0.9,  # Price ratio features - very predictive
            'price_vs_ema20': 0.9,
            'sma20_slope': 0.8,     # Trend direction
            'ema20_slope': 0.8,
            'momentum_5_20': 0.8,   # Multi-timeframe momentum
            'momentum_10_30': 0.7,
            'Volume': 0.6,          # Trading volume
            'volume_ratio': 0.5,    # Volume indicators
            'volume_price_trend': 0.7,  # Volume-price relationship
            'sma20': 0.5,           # Technical indicators
            'ema20': 0.5,
            'sma50': 0.4,
            'rsi14': 0.4,
            'rsi_momentum': 0.3,
            'rsi_divergence': 0.6,  # RSI patterns
            'macd': 0.4,
            'macd_signal': 0.4,
            'macd_histogram': 0.3,
            'macd_acceleration': 0.5,  # MACD momentum
            'bb_upper': 0.3,
            'bb_lower': 0.3,
            'bb_position': 0.3,
            'bb_squeeze': 0.6,      # Bollinger Band squeeze
            'ret1': 0.5,            # Returns
            'price_momentum_3': 0.4,
            'price_momentum_7': 0.3,
            'vol20': 0.3,           # Volatility
            'volatility_5': 0.3,
            'price_volatility_ratio': 0.7,  # Price vs volatility
            'volatility_momentum': 0.5,
            'volume_rsi_signal': 0.6,    # Cross-feature signals
            'momentum_volume': 0.6,
            'sent_mean': 0.2,       # News sentiment
            'sent_max': 0.2,
            'headlines': 0.1        # Lowest weight - news headlines count
        }
    
    def load_data(self):
        """Load and prepare data with weighted features"""
        print(f"📊 Loading data for {self.symbol}")
        
        df = pd.read_csv(f'dataset/features_{self.symbol}.csv')
        df['Date'] = pd.to_datetime(df['Date'])
        df = df.sort_values('Date').reset_index(drop=True)
        
        # Create additional features with proper weighting
        df = self._create_weighted_features(df)
        df = df.dropna()
        
        print(f"Dataset: {len(df)} records with {len(df.columns)} features")
        return df
    
    def _create_weighted_features(self, df):
        """Create features with proper weighting for Random Forest"""
        
        # High-weight features: Lagged Close prices
        for lag in [1, 2, 3, 5, 7, 10]:
            df[f'Close_lag_{lag}'] = df['Close'].shift(lag)
            
        # Medium-weight features: Price momentum
        df['price_momentum_3'] = (df['Close'] / df['Close'].shift(3) - 1) * 100
        df['price_momentum_7'] = (df['Close'] / df['Close'].shift(7) - 1) * 100
        df['price_momentum_14'] = (df['Close'] / df['Close'].shift(14) - 1) * 100
        
        # Volume features (medium weight)
        df['volume_sma5'] = df['Volume'].rolling(5).mean()
        df['volume_sma20'] = df['Volume'].rolling(20).mean()
        df['volume_ratio'] = df['Volume'] / df['volume_sma20']
        df['volume_momentum'] = df['Volume'].pct_change(5)
        
        # Technical indicators (medium weight)
        df['rsi_momentum'] = df['rsi14'].diff()
        df['rsi_oversold'] = (df['rsi14'] < 30).astype(int)
        df['rsi_overbought'] = (df['rsi14'] > 70).astype(int)
        
        # MACD enhancements
        df['macd_histogram'] = df['macd'] - df['macd_signal']
        df['macd_bullish'] = (df['macd'] > df['macd_signal']).astype(int)
        
        # Additional high-value features for better accuracy
        # Price ratio features (very important for prediction)
        df['price_vs_sma20'] = df['Close'] / df['sma20']
        df['price_vs_ema20'] = df['Close'] / df['ema20']
        df['sma20_slope'] = df['sma20'].diff(5)
        df['ema20_slope'] = df['ema20'].diff(5)
        
        # Volatility-based features
        df['price_volatility_ratio'] = df['Close'] / df['vol20']
        df['volume_price_trend'] = df['Volume'] * df['ret1']
        df['volatility_momentum'] = df['vol20'].pct_change(3)
        
        # Multi-timeframe momentum
        df['momentum_5_20'] = df['Close'].rolling(5).mean() / df['Close'].rolling(20).mean()
        df['momentum_10_30'] = df['Close'].rolling(10).mean() / df['Close'].rolling(30).mean()
        
        # Advanced technical patterns
        df['bb_squeeze'] = (df['bb_upper'] - df['bb_lower']) / df['Close']
        df['rsi_divergence'] = df['rsi14'] - df['rsi14'].rolling(10).mean()
        df['macd_acceleration'] = df['macd_histogram'].diff()
        
        # Cross-feature interactions
        df['volume_rsi_signal'] = df['volume_ratio'] * (df['rsi14'] / 50)
        df['momentum_volume'] = df['price_momentum_3'] * np.log1p(df['volume_ratio'])
        
        # Bollinger Bands
        df['bb_position'] = (df['Close'] - df['bb_lower']) / (df['bb_upper'] - df['bb_lower'] + 1e-8)
        df['bb_width'] = (df['bb_upper'] - df['bb_lower']) / df['Close']
        
        # Volatility features (lower weight)
        df['volatility_5'] = df['ret1'].rolling(5).std()
        df['volatility_10'] = df['ret1'].rolling(10).std()
        df['volatility_rank'] = df['vol20'].rolling(50).rank(pct=True)
        
        # Moving averages ratios
        df['sma5'] = df['Close'].rolling(5).mean()
        df['sma10'] = df['Close'].rolling(10).mean()
        df['price_to_sma5'] = df['Close'] / df['sma5']
        df['price_to_sma20'] = df['Close'] / df['sma20']
        df['sma5_to_sma20'] = df['sma5'] / df['sma20']
        
        # Market regime indicators
        df['trending_up'] = (df['sma5'] > df['sma20']).astype(int)
        df['high_volatility'] = (df['vol20'] > df['vol20'].rolling(50).quantile(0.8)).astype(int)
        
        return df
    
    def prepare_weighted_features(self, df):
        """Select and prepare features with weights"""
        
        # Get available features that have defined weights
        available_features = []
        for col in df.columns:
            if col in self.feature_weights:
                available_features.append(col)
        
        # Add backup features if not enough weighted features
        backup_features = ['Close', 'Volume', 'rsi14', 'macd', 'ret1', 'vol20']
        for feature in backup_features:
            if feature in df.columns and feature not in available_features:
                available_features.append(feature)
                self.feature_weights[feature] = 0.5  # Default weight
        
        print(f"\nUsing {len(available_features)} weighted features:")
        
        # Sort features by weight for display
        weighted_features = [(f, self.feature_weights.get(f, 0.5)) for f in available_features]
        weighted_features.sort(key=lambda x: x[1], reverse=True)
        
        for feature, weight in weighted_features[:15]:  # Show top 15
            print(f"  {feature:20}: weight={weight}")
        
        return available_features
    
    def apply_feature_weights(self, X, features):
        """Apply weights to features by scaling them"""
        X_weighted = X.copy()
        
        for i, feature in enumerate(features):
            weight = self.feature_weights.get(feature, 0.5)
            X_weighted[:, i] = X_weighted[:, i] * weight
        
        return X_weighted
    
    def train_models(self, df, warm_start=True):
        """Train Random Forest models for all 3 horizons using return-based prediction
        
        Args:
            df: Input dataframe with features
            warm_start: If True, add trees to existing model (incremental learning)
        """
        print("\n🌲 Training Random Forest Models for 3 Horizons")
        print("=" * 50)
        
        if warm_start:
            print("🔥 Warm-start mode enabled (will extend existing models if available)")
        else:
            print("🆕 Training from scratch mode")
        
        # Get weighted features
        features = self.prepare_weighted_features(df)
        
        for horizon_name, days in self.horizons.items():
            print(f"\n🎯 Training Random Forest for {horizon_name}")
            
            # Prepare target - predict returns instead of absolute prices
            df_work = df.copy()
            
            # Create return targets for different horizons
            df_work['Close_future'] = df_work['Close'].shift(-days)
            df_work['target_return'] = (df_work['Close_future'] / df_work['Close']) - 1
            df_work['base_price'] = df_work['Close']
            
            df_work = df_work.dropna()
            
            if len(df_work) < 50:
                print(f"⚠️ Insufficient data for {horizon_name}")
                continue
            
            # Prepare features
            X = df_work[features].fillna(df_work[features].median()).values
            y_returns = df_work['target_return'].values
            base_prices = df_work['base_price'].values
            actual_future_prices = df_work['Close_future'].values
            
            # Apply feature weights
            X_weighted = self.apply_feature_weights(X, features)
            
            # Scale features
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X_weighted)
            
            # Scale target returns
            target_scaler = StandardScaler()
            y_returns_scaled = target_scaler.fit_transform(y_returns.reshape(-1, 1)).ravel()
            
            # Train-test split (time series aware)
            split_idx = int(0.8 * len(X_scaled))
            X_train, X_test = X_scaled[:split_idx], X_scaled[split_idx:]
            y_train, y_test = y_returns_scaled[:split_idx], y_returns_scaled[split_idx:]
            
            # Store unscaled values for evaluation
            test_base_prices = base_prices[split_idx:]
            test_actual_prices = actual_future_prices[split_idx:]
            test_actual_returns = y_returns[split_idx:]
            
            print(f"Training samples: {len(X_train)}, Test samples: {len(X_test)}")
            
            # Try to load existing model for warm-start
            model_file = f'models/rf_{self.symbol}_{horizon_name}.pkl'
            model_loaded = False
            
            if warm_start and Path(model_file).exists():
                try:
                    print(f"🔄 Loading existing model from {model_file}...")
                    existing_model = joblib.load(model_file)
                    
                    # Create new model with warm_start enabled
                    rf_model = RandomForestRegressor(
                        n_estimators=existing_model.n_estimators + 100,  # Add 100 more trees
                        max_depth=25,
                        min_samples_split=2,
                        min_samples_leaf=1,
                        max_features='sqrt',
                        bootstrap=True,
                        max_samples=0.8,
                        oob_score=True,
                        warm_start=True,  # Enable warm start
                        random_state=42,
                        n_jobs=-1
                    )
                    
                    # Copy existing trees
                    rf_model.estimators_ = existing_model.estimators_
                    rf_model.n_estimators = existing_model.n_estimators
                    
                    print(f"✅ Loaded {existing_model.n_estimators} existing trees, adding 100 more...")
                    model_loaded = True
                    
                    # Continue training (adds new trees)
                    rf_model.fit(X_train, y_train)
                    
                except Exception as e:
                    print(f"⚠️  Could not load existing model: {e}")
                    print(f"🆕 Building new model from scratch...")
                    model_loaded = False
            
            if not model_loaded:
                print(f"🆕 Training new model from scratch...")
                # Train Random Forest model with improved hyperparameters
                rf_model = RandomForestRegressor(
                    n_estimators=500,           # More trees for better performance
                    max_depth=25,               # Deeper trees for complex patterns
                    min_samples_split=2,        # More flexible splitting
                    min_samples_leaf=1,         # Allow smaller leaves
                    max_features='sqrt',        # Use sqrt of features
                    bootstrap=True,
                    max_samples=0.8,            # Sample 80% of data per tree
                    oob_score=True,             # Out-of-bag validation
                    random_state=42,
                    n_jobs=-1                   # Use all CPU cores
                )
                
                print("Training model...")
                rf_model.fit(X_train, y_train)
            
            # Make predictions (scaled returns)
            y_pred_scaled = rf_model.predict(X_test)
            
            # Inverse transform to get actual return predictions
            y_pred_returns = target_scaler.inverse_transform(y_pred_scaled.reshape(-1, 1)).ravel()
            
            # Reconstruct predicted prices from returns
            y_pred_prices = test_base_prices * (1 + y_pred_returns)
            
            # Calculate metrics on prices
            rmse = np.sqrt(mean_squared_error(test_actual_prices, y_pred_prices))
            mae = mean_absolute_error(test_actual_prices, y_pred_prices)
            r2 = r2_score(test_actual_prices, y_pred_prices)
            mape = np.mean(np.abs((test_actual_prices - y_pred_prices) / test_actual_prices)) * 100
            
            # Directional accuracy based on return sign (ignore zeros)
            mask = test_actual_returns != 0
            if mask.sum() > 0:
                actual_signs = (test_actual_returns[mask] > 0).astype(int)
                pred_signs = (y_pred_returns[mask] > 0).astype(int)
                direction_acc = (actual_signs == pred_signs).mean() * 100
            else:
                direction_acc = 0.0
            
            # Feature importance analysis
            feature_importance = pd.DataFrame({
                'feature': features,
                'importance': rf_model.feature_importances_,
                'weight': [self.feature_weights.get(f, 0.5) for f in features]
            }).sort_values('importance', ascending=False)
            
            # Store results
            self.models[horizon_name] = rf_model
            self.scalers[horizon_name] = {
                'scaler': scaler,
                'target_scaler': target_scaler,
                'features': features
            }
            self.results[horizon_name] = {
                'rmse': rmse,
                'mae': mae,
                'r2': r2,
                'mape': mape,
                'direction_accuracy': direction_acc,
                'oob_score': rf_model.oob_score_,
                'y_test': test_actual_prices,
                'y_pred': y_pred_prices,
                'y_test_returns': test_actual_returns,
                'y_pred_returns': y_pred_returns,
                'feature_importance': feature_importance
            }
            
            print(f"✅ {horizon_name} Results:")
            print(f"   RMSE: ${rmse:.2f}")
            print(f"   MAE: ${mae:.2f}")
            print(f"   R²: {r2:.4f}")
            print(f"   MAPE: {mape:.2f}%")
            print(f"   Direction Accuracy (returns sign): {direction_acc:.1f}%")
            print(f"   OOB Score: {rf_model.oob_score_:.4f}")
            
            # Show top features
            print(f"   Top 5 Features:")
            for i, row in feature_importance.head(5).iterrows():
                print(f"     {row['feature']:15}: importance={row['importance']:.4f}, weight={row['weight']}")
            
            # Save model
            joblib.dump(rf_model, f'models/rf_{self.symbol}_{horizon_name}.pkl')
            print(f"   Model saved: models/rf_{self.symbol}_{horizon_name}.pkl")
    
    def plot_results(self):
        """Plot results for all 3 models"""
        if not self.results:
            return
        
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        
        for idx, (horizon_name, result) in enumerate(self.results.items()):
            # Prediction vs Actual plot
            ax1 = axes[0, idx]
            y_test = result['y_test']
            y_pred = result['y_pred']
            
            ax1.scatter(y_test, y_pred, alpha=0.6, color='forestgreen')
            min_val, max_val = min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())
            ax1.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2)
            ax1.set_xlabel('Actual Price ($)')
            ax1.set_ylabel('Predicted Price ($)')
            ax1.set_title(f'RF {horizon_name}\nR²={result["r2"]:.4f}')
            ax1.grid(True, alpha=0.3)
            
            # Feature importance plot
            ax2 = axes[1, idx]
            importance_df = result['feature_importance'].head(10)
            bars = ax2.barh(range(len(importance_df)), importance_df['importance'])
            ax2.set_yticks(range(len(importance_df)))
            ax2.set_yticklabels(importance_df['feature'], fontsize=8)
            ax2.set_xlabel('Importance')
            ax2.set_title(f'Top 10 Features - {horizon_name}')
            
            # Color bars by weight
            for i, (bar, weight) in enumerate(zip(bars, importance_df['weight'])):
                if weight >= 0.7:
                    bar.set_color('darkgreen')  # High weight
                elif weight >= 0.4:
                    bar.set_color('green')      # Medium weight
                else:
                    bar.set_color('lightgreen') # Low weight
        
        plt.tight_layout()
        plt.savefig(f'plots/rf_3_horizons_{self.symbol}.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def print_summary(self):
        """Print final summary"""
        print(f"\n🎉 Random Forest Training Complete!")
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
            print(f"   OOB Score: {best_result['oob_score']:.4f}")
            
            # Show overall most important features
            print(f"\n📊 Most Important Features Overall:")
            all_importance = {}
            for horizon, result in self.results.items():
                for _, row in result['feature_importance'].iterrows():
                    feature = row['feature']
                    importance = row['importance']
                    if feature not in all_importance:
                        all_importance[feature] = []
                    all_importance[feature].append(importance)
            
            # Calculate average importance
            avg_importance = {f: np.mean(scores) for f, scores in all_importance.items()}
            sorted_features = sorted(avg_importance.items(), key=lambda x: x[1], reverse=True)
            
            for i, (feature, avg_imp) in enumerate(sorted_features[:10], 1):
                weight = self.feature_weights.get(feature, 0.5)
                print(f"   {i:2d}. {feature:20}: importance={avg_imp:.4f}, weight={weight}")

def main():
    """Main execution function"""
    import os
    os.makedirs('models', exist_ok=True)
    os.makedirs('plots', exist_ok=True)
    
    # Initialize predictor
    predictor = RandomForestPredictor("BTC_USD")
    
    # Load data
    df = predictor.load_data()
    
    # Train models for 3 horizons
    predictor.train_models(df)
    
    # Plot and summarize results
    predictor.plot_results()
    predictor.print_summary()

if __name__ == "__main__":
    main()
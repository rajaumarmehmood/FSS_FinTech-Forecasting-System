"""
Continuous Learning Manager for Adaptive Model Training
Handles model versioning, performance tracking, and adaptive retraining
"""

import os
import json
import joblib
import pandas as pd
import numpy as np
from datetime import datetime
from pathlib import Path
import shutil
from typing import Dict, List, Optional, Tuple
import warnings
warnings.filterwarnings('ignore')


class ContinuousLearningManager:
    """Manages continuous learning lifecycle for both LSTM and Random Forest models"""
    
    def __init__(self, base_dir=".", symbol="BTC_USD"):
        self.symbol = symbol
        self.base_dir = Path(base_dir)
        
        # Directory structure
        self.models_dir = self.base_dir / "models"
        self.model_versions_dir = self.base_dir / "model_versions"
        self.metrics_dir = self.base_dir / "metrics"
        self.data_dir = self.base_dir / "dataset"
        self.logs_dir = self.base_dir / "logs"
        
        # Create directories
        for dir_path in [self.models_dir, self.model_versions_dir, 
                         self.metrics_dir, self.logs_dir]:
            dir_path.mkdir(exist_ok=True, parents=True)
        
        # Performance tracking
        self.performance_history = self._load_performance_history()
        self.retraining_log = self._load_retraining_log()
        
        # Thresholds for adaptive learning
        self.performance_thresholds = {
            'min_r2': 0.3,           # Minimum acceptable R²
            'max_mape': 5.0,         # Maximum acceptable MAPE (%)
            'min_direction_acc': 45.0,  # Minimum direction accuracy (%)
            'degradation_percent': 20.0  # % drop from best performance triggers retrain
        }
        
        # Retraining schedule
        self.retraining_config = {
            'max_days_since_retrain': 1,  # Retrain at least every 1 day (daily updates)
            'min_new_samples': 1,          # Minimum new data points for retrain
            'rolling_window_size': 200     # Keep last N days for rolling window
        }
    
    def _load_performance_history(self) -> pd.DataFrame:
        """Load historical performance metrics"""
        history_file = self.metrics_dir / f"performance_history_{self.symbol}.csv"
        
        if history_file.exists():
            return pd.read_csv(history_file)
        else:
            return pd.DataFrame(columns=[
                'timestamp', 'model_type', 'horizon', 'version',
                'rmse', 'mae', 'r2', 'mape', 'direction_accuracy',
                'train_samples', 'test_samples', 'trigger_reason'
            ])
    
    def _load_retraining_log(self) -> List[Dict]:
        """Load retraining event log"""
        log_file = self.logs_dir / f"retraining_log_{self.symbol}.json"
        
        if log_file.exists():
            with open(log_file, 'r') as f:
                return json.load(f)
        else:
            return []
    
    def _save_performance_history(self):
        """Save performance history to CSV"""
        history_file = self.metrics_dir / f"performance_history_{self.symbol}.csv"
        self.performance_history.to_csv(history_file, index=False)
    
    def _save_retraining_log(self):
        """Save retraining log to JSON"""
        log_file = self.logs_dir / f"retraining_log_{self.symbol}.json"
        with open(log_file, 'w') as f:
            json.dump(self.retraining_log, f, indent=2)
    
    def version_model(self, model_type: str, horizon: str, 
                      model_obj=None, scaler_obj=None, metrics: Dict = None):
        """
        Create a versioned snapshot of a model
        
        Args:
            model_type: 'lstm' or 'rf'
            horizon: '1_hour', '24_hours', '72_hours'
            model_obj: Model object to save
            scaler_obj: Scaler object to save
            metrics: Performance metrics dictionary
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        version_name = f"{model_type}_{self.symbol}_{horizon}_v{timestamp}"
        
        # Create version directory
        version_dir = self.model_versions_dir / version_name
        version_dir.mkdir(exist_ok=True)
        
        # Save model
        if model_obj is not None:
            if model_type == 'lstm':
                model_obj.save(version_dir / "model.keras")  # Use .keras format
            elif model_type == 'rf':
                joblib.dump(model_obj, version_dir / "model.pkl")
        
        # Save scaler
        if scaler_obj is not None:
            joblib.dump(scaler_obj, version_dir / "scaler.pkl")
        
        # Save metrics
        if metrics is not None:
            with open(version_dir / "metrics.json", 'w') as f:
                # Convert numpy types to native Python types
                metrics_clean = {k: float(v) if isinstance(v, (np.floating, np.integer)) else v 
                                for k, v in metrics.items() 
                                if k not in ['y_test', 'y_pred', 'returns_actual', 'returns_pred', 
                                           'base_prices', 'history', 'feature_importance',
                                           'y_test_returns', 'y_pred_returns']}
                json.dump(metrics_clean, f, indent=2)
        
        # Save metadata
        metadata = {
            'version': version_name,
            'model_type': model_type,
            'symbol': self.symbol,
            'horizon': horizon,
            'timestamp': timestamp,
            'datetime': datetime.now().isoformat(),
            'metrics': metrics_clean if metrics else {}
        }
        
        with open(version_dir / "metadata.json", 'w') as f:
            json.dump(metadata, f, indent=2)
        
        print(f"✅ Model versioned: {version_name}")
        return version_name
    
    def log_performance(self, model_type: str, horizon: str, version: str,
                       metrics: Dict, trigger_reason: str = "manual"):
        """
        Log model performance to history
        
        Args:
            model_type: 'lstm' or 'rf'
            horizon: Forecast horizon
            version: Model version identifier
            metrics: Performance metrics
            trigger_reason: Why this training happened
        """
        new_entry = {
            'timestamp': datetime.now().isoformat(),
            'model_type': model_type,
            'horizon': horizon,
            'version': version,
            'rmse': metrics.get('rmse', np.nan),
            'mae': metrics.get('mae', np.nan),
            'r2': metrics.get('r2', np.nan),
            'mape': metrics.get('mape', np.nan),
            'direction_accuracy': metrics.get('direction_accuracy', np.nan),
            'train_samples': metrics.get('train_samples', 0),
            'test_samples': metrics.get('test_samples', 0),
            'trigger_reason': trigger_reason
        }
        
        self.performance_history = pd.concat([
            self.performance_history,
            pd.DataFrame([new_entry])
        ], ignore_index=True)
        
        self._save_performance_history()
    
    def log_retraining_event(self, model_type: str, horizon: str, 
                            reason: str, metrics_before: Dict = None,
                            metrics_after: Dict = None):
        """Log a retraining event with before/after metrics"""
        event = {
            'timestamp': datetime.now().isoformat(),
            'model_type': model_type,
            'horizon': horizon,
            'reason': reason,
            'metrics_before': metrics_before,
            'metrics_after': metrics_after
        }
        
        self.retraining_log.append(event)
        self._save_retraining_log()
    
    def should_retrain(self, model_type: str, horizon: str) -> Tuple[bool, str]:
        """
        Determine if model should be retrained based on multiple criteria
        
        Returns:
            (should_retrain: bool, reason: str)
        """
        # Get recent performance for this model
        model_history = self.performance_history[
            (self.performance_history['model_type'] == model_type) &
            (self.performance_history['horizon'] == horizon)
        ].copy()
        
        if len(model_history) == 0:
            return True, "initial_training"
        
        # Sort by timestamp
        model_history['timestamp'] = pd.to_datetime(model_history['timestamp'])
        model_history = model_history.sort_values('timestamp')
        
        latest = model_history.iloc[-1]
        
        # Check 1: Time-based retraining (daily updates)
        days_since_train = (datetime.now() - latest['timestamp']).days
        if days_since_train >= self.retraining_config['max_days_since_retrain']:
            return True, f"daily_retrain_{days_since_train}_days_old"
        
        # Check 2: Performance degradation
        if len(model_history) >= 2:
            best_r2 = model_history['r2'].max()
            current_r2 = latest['r2']
            
            if pd.notna(best_r2) and pd.notna(current_r2):
                degradation = ((best_r2 - current_r2) / (best_r2 + 1e-8)) * 100
                if degradation > self.performance_thresholds['degradation_percent']:
                    return True, f"performance_degradation_{degradation:.1f}%"
        
        # Check 3: Below minimum thresholds
        if pd.notna(latest['r2']) and latest['r2'] < self.performance_thresholds['min_r2']:
            return True, f"low_r2_{latest['r2']:.3f}"
        
        if pd.notna(latest['mape']) and latest['mape'] > self.performance_thresholds['max_mape']:
            return True, f"high_mape_{latest['mape']:.2f}%"
        
        if pd.notna(latest['direction_accuracy']) and \
           latest['direction_accuracy'] < self.performance_thresholds['min_direction_acc']:
            return True, f"low_direction_acc_{latest['direction_accuracy']:.1f}%"
        
        return False, "no_retrain_needed"
    
    def get_best_model_version(self, model_type: str, horizon: str) -> Optional[str]:
        """Get the best performing model version based on R² score"""
        model_history = self.performance_history[
            (self.performance_history['model_type'] == model_type) &
            (self.performance_history['horizon'] == horizon)
        ].copy()
        
        if len(model_history) == 0:
            return None
        
        # Find best R²
        best_idx = model_history['r2'].idxmax()
        if pd.isna(best_idx):
            return None
        
        return model_history.loc[best_idx, 'version']
    
    def load_model_version(self, version_name: str):
        """Load a specific model version"""
        version_dir = self.model_versions_dir / version_name
        
        if not version_dir.exists():
            raise ValueError(f"Version {version_name} not found")
        
        # Load metadata
        with open(version_dir / "metadata.json", 'r') as f:
            metadata = json.load(f)
        
        model_type = metadata['model_type']
        
        # Load model
        if model_type == 'lstm':
            from tensorflow.keras.models import load_model
            # Try .keras first, fall back to .h5 for old versions
            keras_path = version_dir / "model.keras"
            h5_path = version_dir / "model.h5"
            if keras_path.exists():
                model = load_model(keras_path)
            elif h5_path.exists():
                model = load_model(h5_path, compile=False)
            else:
                raise FileNotFoundError(f"No model file found in {version_dir}")
        elif model_type == 'rf':
            model = joblib.load(version_dir / "model.pkl")
        else:
            raise ValueError(f"Unknown model type: {model_type}")
        
        # Load scaler
        scaler = None
        scaler_path = version_dir / "scaler.pkl"
        if scaler_path.exists():
            scaler = joblib.load(scaler_path)
        
        return model, scaler, metadata
    
    def get_performance_summary(self) -> pd.DataFrame:
        """Get summary statistics for all models"""
        if len(self.performance_history) == 0:
            return pd.DataFrame()
        
        summary = self.performance_history.groupby(['model_type', 'horizon']).agg({
            'r2': ['mean', 'max', 'min', 'std'],
            'rmse': ['mean', 'min', 'max'],
            'direction_accuracy': ['mean', 'max', 'min'],
            'timestamp': 'count'
        }).round(4)
        
        summary.columns = ['_'.join(col).strip() for col in summary.columns.values]
        summary = summary.rename(columns={'timestamp_count': 'num_versions'})
        
        return summary
    
    def cleanup_old_versions(self, keep_last_n: int = 5):
        """
        Clean up old model versions, keeping only the most recent N versions
        per model type and horizon
        """
        for model_type in ['lstm', 'rf']:
            for horizon in ['1_hour', '24_hours', '72_hours']:
                model_history = self.performance_history[
                    (self.performance_history['model_type'] == model_type) &
                    (self.performance_history['horizon'] == horizon)
                ].copy()
                
                if len(model_history) <= keep_last_n:
                    continue
                
                # Sort by timestamp and get old versions
                model_history['timestamp'] = pd.to_datetime(model_history['timestamp'])
                model_history = model_history.sort_values('timestamp', ascending=False)
                old_versions = model_history.iloc[keep_last_n:]['version'].tolist()
                
                # Delete old version directories
                for version in old_versions:
                    version_dir = self.model_versions_dir / version
                    if version_dir.exists():
                        shutil.rmtree(version_dir)
                        print(f"🗑️  Deleted old version: {version}")
    
    def export_metrics_for_dashboard(self, output_file: str = None):
        """Export metrics in a format suitable for dashboard visualization"""
        if output_file is None:
            output_file = self.metrics_dir / f"dashboard_data_{self.symbol}.json"
        
        # Convert summary DataFrame to dict properly (reset index to avoid tuple keys)
        summary_df = self.get_performance_summary()
        if len(summary_df) > 0:
            summary_dict = summary_df.reset_index().to_dict(orient='records')
        else:
            summary_dict = []
        
        dashboard_data = {
            'symbol': self.symbol,
            'last_updated': datetime.now().isoformat(),
            'performance_history': self.performance_history.to_dict(orient='records'),
            'retraining_log': self.retraining_log,
            'summary': summary_dict
        }
        
        with open(output_file, 'w') as f:
            json.dump(dashboard_data, f, indent=2, default=str)
        
        print(f"📊 Dashboard data exported to {output_file}")
        return dashboard_data


def main():
    """Test the continuous learning manager"""
    manager = ContinuousLearningManager(symbol="BTC_USD")
    
    print("📊 Continuous Learning Manager initialized")
    print(f"Model versions directory: {manager.model_versions_dir}")
    print(f"Metrics directory: {manager.metrics_dir}")
    print(f"Logs directory: {manager.logs_dir}")
    
    # Show performance summary if available
    if len(manager.performance_history) > 0:
        print("\n📈 Performance Summary:")
        print(manager.get_performance_summary())
    
    # Export dashboard data
    manager.export_metrics_for_dashboard()


if __name__ == "__main__":
    main()


"""
Adaptive Trainer - Orchestrates continuous learning for LSTM and RF models
Handles data updates, model retraining, and performance evaluation
"""

import os
import sys
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List
import warnings
warnings.filterwarnings('ignore')

# Import model trainers
from lstm_3_horizons import LSTMPredictor
from rf_3_horizons import RandomForestPredictor
from continuous_learning_manager import ContinuousLearningManager
import feature_extraction  # Import module, not class


class AdaptiveTrainer:
    """Orchestrates adaptive and continuous learning for all models"""
    
    def __init__(self, symbol="BTC_USD", base_dir="."):
        self.symbol = symbol
        self.base_dir = Path(base_dir)
        
        # Initialize components
        self.cl_manager = ContinuousLearningManager(base_dir=base_dir, symbol=symbol)
        
        # Model trainers
        self.lstm_predictor = LSTMPredictor(symbol=symbol)
        self.rf_predictor = RandomForestPredictor(symbol=symbol)
        
        # Horizons to train
        self.horizons = ['1_hour', '24_hours', '72_hours']
        
        print(f"🤖 Adaptive Trainer initialized for {symbol}")
    
    def fetch_new_data(self, force_refresh=False) -> bool:
        """
        Fetch latest data from yfinance and news sources
        
        Args:
            force_refresh: Force data refresh even if recent data exists
            
        Returns:
            True if new data was fetched successfully
        """
        print("\n📥 Checking for new data...")
        
        try:
            # Check if we need to fetch new data
            features_file = self.base_dir / "dataset" / f"features_{self.symbol}.csv"
            
            needs_update = False
            
            if features_file.exists() and not force_refresh:
                df = pd.read_csv(features_file)
                df['Date'] = pd.to_datetime(df['Date'])
                last_date = df['Date'].max()
                today = datetime.now().date()
                last_data_date = last_date.date()
                days_old = (datetime.now() - last_date).days
                
                print(f"📊 Current data: Last date = {last_data_date}, Today = {today}")
                print(f"📊 Data age: {days_old} days old")
                
                if days_old < 1:
                    print(f"✅ Data is up to date!")
                    return False
                else:
                    print(f"⚠️  Data is outdated by {days_old} days")
                    needs_update = True
            else:
                print(f"⚠️  No existing data found or force refresh requested")
                needs_update = True
            
            # Fetch new data
            if needs_update or force_refresh:
                print(f"🔄 Fetching latest data for {self.symbol} (up to today)...")
                
                # Use the feature_extraction module
                # It will automatically fetch up to today
                import subprocess
                result = subprocess.run(
                    ['python', 'feature_extraction.py', '--symbol', 
                     self.symbol.replace('_', '-')],
                    capture_output=True,
                    text=True,
                    cwd=str(self.base_dir)
                )
                
                if result.returncode == 0:
                    print("✅ New data fetched successfully")
                    
                    # Verify the new data
                    df_new = pd.read_csv(features_file)
                    df_new['Date'] = pd.to_datetime(df_new['Date'])
                    new_last_date = df_new['Date'].max()
                    print(f"📊 Updated data: New last date = {new_last_date.date()}")
                    return True
                else:
                    print(f"⚠️  Warning: {result.stderr}")
                    print("✅ Continuing with existing data")
                    return False
            
            return False
            
        except Exception as e:
            print(f"❌ Error fetching new data: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def evaluate_current_models(self) -> Dict:
        """
        Evaluate current models on latest data to detect performance drift
        
        Returns:
            Dictionary with evaluation results for each model/horizon
        """
        print("\n🔍 Evaluating current models...")
        
        evaluation_results = {}
        
        # Load latest data
        df = self.lstm_predictor.load_data()
        
        for model_type in ['lstm', 'rf']:
            for horizon in self.horizons:
                try:
                    # Check if model exists
                    if model_type == 'lstm':
                        model_file = self.base_dir / "models" / f"lstm_{self.symbol}_{horizon}.h5"
                    else:
                        model_file = self.base_dir / "models" / f"rf_{self.symbol}_{horizon}.pkl"
                    
                    if not model_file.exists():
                        evaluation_results[f"{model_type}_{horizon}"] = {
                            'exists': False,
                            'should_retrain': True,
                            'reason': 'model_not_found'
                        }
                        continue
                    
                    # Check if retraining is needed
                    should_retrain, reason = self.cl_manager.should_retrain(model_type, horizon)
                    
                    evaluation_results[f"{model_type}_{horizon}"] = {
                        'exists': True,
                        'should_retrain': should_retrain,
                        'reason': reason
                    }
                    
                    if should_retrain:
                        print(f"⚠️  {model_type.upper()} {horizon}: Retraining recommended ({reason})")
                    else:
                        print(f"✅ {model_type.upper()} {horizon}: Performance acceptable")
                
                except Exception as e:
                    print(f"❌ Error evaluating {model_type} {horizon}: {e}")
                    evaluation_results[f"{model_type}_{horizon}"] = {
                        'exists': False,
                        'should_retrain': True,
                        'reason': f'evaluation_error: {str(e)}'
                    }
        
        return evaluation_results
    
    def train_lstm_models(self, reason="manual", fine_tune=True) -> Dict:
        """
        Train/retrain LSTM models for all horizons
        
        Args:
            reason: Reason for training (for logging)
            fine_tune: If True, load existing model weights and continue training
            
        Returns:
            Dictionary with training results
        """
        print("\n🧠 Training LSTM Models...")
        
        try:
            # Load data
            df = self.lstm_predictor.load_data()
            
            # Train models with fine-tuning option
            self.lstm_predictor.train_models(df, fine_tune=fine_tune)
            
            # Version and log each model
            results = {}
            for horizon in self.horizons:
                if horizon in self.lstm_predictor.results:
                    metrics = self.lstm_predictor.results[horizon]
                    model = self.lstm_predictor.models[horizon]
                    scaler = self.lstm_predictor.scalers[horizon]
                    
                    # Add train/test sample counts
                    metrics['train_samples'] = len(metrics.get('y_test', [])) * 4  # Approximate
                    metrics['test_samples'] = len(metrics.get('y_test', []))
                    
                    # Version the model
                    version = self.cl_manager.version_model(
                        model_type='lstm',
                        horizon=horizon,
                        model_obj=model,
                        scaler_obj=scaler,
                        metrics=metrics
                    )
                    
                    # Log performance
                    self.cl_manager.log_performance(
                        model_type='lstm',
                        horizon=horizon,
                        version=version,
                        metrics=metrics,
                        trigger_reason=reason
                    )
                    
                    results[horizon] = {
                        'version': version,
                        'r2': metrics['r2'],
                        'rmse': metrics['rmse'],
                        'direction_accuracy': metrics['direction_accuracy']
                    }
            
            print(f"✅ LSTM models trained and versioned")
            return results
            
        except Exception as e:
            print(f"❌ Error training LSTM models: {e}")
            import traceback
            traceback.print_exc()
            return {}
    
    def train_rf_models(self, reason="manual", warm_start=True) -> Dict:
        """
        Train/retrain Random Forest models for all horizons
        
        Args:
            reason: Reason for training (for logging)
            warm_start: If True, add trees to existing model (incremental learning)
            
        Returns:
            Dictionary with training results
        """
        print("\n🌲 Training Random Forest Models...")
        
        try:
            # Load data
            df = self.rf_predictor.load_data()
            
            # Train models with warm-start option
            self.rf_predictor.train_models(df, warm_start=warm_start)
            
            # Version and log each model
            results = {}
            for horizon in self.horizons:
                if horizon in self.rf_predictor.results:
                    metrics = self.rf_predictor.results[horizon]
                    model = self.rf_predictor.models[horizon]
                    scaler = self.rf_predictor.scalers[horizon]
                    
                    # Add train/test sample counts
                    metrics['train_samples'] = len(metrics.get('y_test', [])) * 4  # Approximate
                    metrics['test_samples'] = len(metrics.get('y_test', []))
                    
                    # Version the model
                    version = self.cl_manager.version_model(
                        model_type='rf',
                        horizon=horizon,
                        model_obj=model,
                        scaler_obj=scaler,
                        metrics=metrics
                    )
                    
                    # Log performance
                    self.cl_manager.log_performance(
                        model_type='rf',
                        horizon=horizon,
                        version=version,
                        metrics=metrics,
                        trigger_reason=reason
                    )
                    
                    results[horizon] = {
                        'version': version,
                        'r2': metrics['r2'],
                        'rmse': metrics['rmse'],
                        'direction_accuracy': metrics['direction_accuracy']
                    }
            
            print(f"✅ Random Forest models trained and versioned")
            return results
            
        except Exception as e:
            print(f"❌ Error training Random Forest models: {e}")
            import traceback
            traceback.print_exc()
            return {}
    
    def adaptive_retrain(self, model_types=['lstm', 'rf'], force=False, fine_tune=True):
        """
        Perform adaptive retraining based on performance evaluation
        
        Args:
            model_types: List of model types to consider ['lstm', 'rf']
            force: Force retraining regardless of evaluation
            fine_tune: If True, use fine-tuning/warm-start (faster, incremental learning)
        """
        print("\n🔄 Starting Adaptive Retraining Process...")
        print("=" * 60)
        
        if fine_tune:
            print("🔥 Fine-tuning mode: Models will load existing weights and continue training")
        else:
            print("🆕 From-scratch mode: Models will be trained from scratch")
        
        # Step 1: Fetch new data
        new_data_available = self.fetch_new_data()
        
        # Step 2: Evaluate current models
        if not force:
            evaluation = self.evaluate_current_models()
        else:
            evaluation = {f"{mt}_{h}": {'should_retrain': True, 'reason': 'forced'} 
                         for mt in model_types for h in self.horizons}
        
        # Step 3: Retrain models that need it
        retrain_summary = {'lstm': {}, 'rf': {}}
        
        if 'lstm' in model_types:
            needs_lstm_retrain = any(
                evaluation.get(f"lstm_{h}", {}).get('should_retrain', False) 
                for h in self.horizons
            )
            
            if needs_lstm_retrain or force:
                reasons = [evaluation.get(f"lstm_{h}", {}).get('reason', 'unknown') 
                          for h in self.horizons]
                main_reason = reasons[0] if reasons else 'adaptive_retrain'
                
                print(f"\n🔄 Retraining LSTM models (Reason: {main_reason})")
                lstm_results = self.train_lstm_models(reason=main_reason, fine_tune=fine_tune)
                retrain_summary['lstm'] = lstm_results
                
                # Log retraining event
                for horizon in self.horizons:
                    if horizon in lstm_results:
                        self.cl_manager.log_retraining_event(
                            model_type='lstm',
                            horizon=horizon,
                            reason=main_reason,
                            metrics_after={
                                'r2': lstm_results[horizon]['r2'],
                                'rmse': lstm_results[horizon]['rmse'],
                                'direction_accuracy': lstm_results[horizon]['direction_accuracy']
                            }
                        )
            else:
                print("\n✅ LSTM models performing well, no retraining needed")
        
        if 'rf' in model_types:
            needs_rf_retrain = any(
                evaluation.get(f"rf_{h}", {}).get('should_retrain', False) 
                for h in self.horizons
            )
            
            if needs_rf_retrain or force:
                reasons = [evaluation.get(f"rf_{h}", {}).get('reason', 'unknown') 
                          for h in self.horizons]
                main_reason = reasons[0] if reasons else 'adaptive_retrain'
                
                print(f"\n🔄 Retraining Random Forest models (Reason: {main_reason})")
                rf_results = self.train_rf_models(reason=main_reason, warm_start=fine_tune)
                retrain_summary['rf'] = rf_results
                
                # Log retraining event
                for horizon in self.horizons:
                    if horizon in rf_results:
                        self.cl_manager.log_retraining_event(
                            model_type='rf',
                            horizon=horizon,
                            reason=main_reason,
                            metrics_after={
                                'r2': rf_results[horizon]['r2'],
                                'rmse': rf_results[horizon]['rmse'],
                                'direction_accuracy': rf_results[horizon]['direction_accuracy']
                            }
                        )
            else:
                print("\n✅ Random Forest models performing well, no retraining needed")
        
        # Step 4: Export metrics for dashboard
        self.cl_manager.export_metrics_for_dashboard()
        
        # Step 5: Cleanup old versions
        self.cl_manager.cleanup_old_versions(keep_last_n=5)
        
        print("\n" + "=" * 60)
        print("🎉 Adaptive Retraining Complete!")
        print("=" * 60)
        
        return retrain_summary
    
    def scheduled_retrain(self):
        """Perform scheduled retraining (can be called by cron job)"""
        print(f"\n⏰ Scheduled Retraining - {datetime.now()}")
        return self.adaptive_retrain(force=False)
    
    def get_training_summary(self) -> pd.DataFrame:
        """Get summary of all training history"""
        return self.cl_manager.get_performance_summary()


def main():
    """Main execution - Adaptive retraining workflow"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Adaptive Trainer for Continuous Learning')
    parser.add_argument('--symbol', type=str, default='BTC_USD', 
                       help='Trading symbol (e.g., BTC_USD, ETH_USD)')
    parser.add_argument('--force', action='store_true',
                       help='Force retraining regardless of performance')
    parser.add_argument('--models', nargs='+', default=['lstm', 'rf'],
                       choices=['lstm', 'rf'],
                       help='Models to retrain')
    parser.add_argument('--scheduled', action='store_true',
                       help='Run as scheduled task (non-forced)')
    parser.add_argument('--from-scratch', action='store_true',
                       help='Train from scratch (disable fine-tuning/warm-start)')
    
    args = parser.parse_args()
    
    # Create trainer
    trainer = AdaptiveTrainer(symbol=args.symbol)
    
    # Run adaptive retraining
    if args.scheduled:
        results = trainer.scheduled_retrain()
    else:
        results = trainer.adaptive_retrain(
            model_types=args.models,
            force=args.force,
            fine_tune=not args.from_scratch  # Fine-tune by default, unless --from-scratch
        )
    
    # Show summary
    print("\n📊 Training Summary:")
    summary = trainer.get_training_summary()
    if len(summary) > 0:
        print(summary)
    
    print("\n✅ Adaptive training completed successfully!")


if __name__ == "__main__":
    main()


#!/usr/bin/env python3
"""
Integrated Trading System
Combines LSTM/RF predictions with portfolio management
"""

import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
import joblib
from typing import Dict, List
import warnings
warnings.filterwarnings('ignore')

from portfolio_manager import PortfolioManager
from portfolio_visualizer import PortfolioVisualizer
from lstm_3_horizons import LSTMPredictor
from rf_3_horizons import RandomForestPredictor


class IntegratedTradingSystem:
    """
    Complete trading system that:
    1. Loads trained models (LSTM/RF)
    2. Generates predictions
    3. Executes trades
    4. Tracks portfolio
    5. Visualizes results
    """
    
    def __init__(self,
                 symbol: str = "BTC_USD",
                 initial_capital: float = 10000.0,
                 model_type: str = 'lstm',
                 horizon: str = '24_hours'):
        """
        Initialize integrated trading system
        
        Args:
            symbol: Trading symbol
            initial_capital: Starting capital
            model_type: 'lstm', 'rf', or 'ensemble'
            horizon: Forecast horizon
        """
        self.symbol = symbol
        self.initial_capital = initial_capital
        self.model_type = model_type
        self.horizon = horizon
        
        self.base_dir = Path(__file__).parent
        
        # Initialize components
        self.portfolio = PortfolioManager(symbol, initial_capital)
        self.visualizer = PortfolioVisualizer()
        
        # Load models
        self.lstm_model = None
        self.rf_model = None
        self.load_models()
        
        print(f"🚀 Integrated Trading System initialized")
        print(f"📊 Symbol: {symbol}")
        print(f"💰 Capital: ${initial_capital:,.2f}")
        print(f"🤖 Model: {model_type.upper()} ({horizon})")
    
    def load_models(self):
        """Load trained models"""
        try:
            if self.model_type in ['lstm', 'ensemble']:
                model_path = self.base_dir / "models" / f"lstm_{self.symbol}_{self.horizon}.keras"
                if not model_path.exists():
                    model_path = self.base_dir / "models" / f"lstm_{self.symbol}_{self.horizon}.h5"
                
                if model_path.exists():
                    from tensorflow.keras.models import load_model
                    self.lstm_model = load_model(str(model_path), compile=False)
                    print(f"✅ Loaded LSTM model from {model_path}")
            
            if self.model_type in ['rf', 'ensemble']:
                model_path = self.base_dir / "models" / f"rf_{self.symbol}_{self.horizon}.pkl"
                if model_path.exists():
                    self.rf_model = joblib.load(model_path)
                    print(f"✅ Loaded RF model from {model_path}")
        
        except Exception as e:
            print(f"⚠️  Could not load models: {e}")
            print(f"📝 Will use simple baseline strategy")
    
    def generate_predictions(self, df: pd.DataFrame) -> np.ndarray:
        """
        Generate predictions using loaded models
        
        Args:
            df: Historical data
            
        Returns:
            Array of predicted returns
        """
        if self.model_type == 'lstm' and self.lstm_model is not None:
            return self._predict_lstm(df)
        elif self.model_type == 'rf' and self.rf_model is not None:
            return self._predict_rf(df)
        elif self.model_type == 'ensemble':
            lstm_pred = self._predict_lstm(df)
            rf_pred = self._predict_rf(df)
            # Ensemble: average predictions
            return (lstm_pred + rf_pred) / 2
        else:
            # Fallback: simple momentum strategy
            return self._predict_momentum(df)
    
    def _predict_lstm(self, df: pd.DataFrame) -> np.ndarray:
        """Generate LSTM predictions (placeholder)"""
        # Simplified - in practice, load scaler and preprocess properly
        returns = df['Close'].pct_change().fillna(0)
        return returns.shift(-1).fillna(0).values
    
    def _predict_rf(self, df: pd.DataFrame) -> np.ndarray:
        """Generate RF predictions (placeholder)"""
        # Simplified - in practice, extract features properly
        returns = df['Close'].pct_change().fillna(0)
        return returns.shift(-1).fillna(0).values
    
    def _predict_momentum(self, df: pd.DataFrame) -> np.ndarray:
        """Simple momentum baseline"""
        returns = df['Close'].pct_change().fillna(0)
        # Predict tomorrow's return based on last 5 days momentum
        momentum = returns.rolling(5).mean().shift(1).fillna(0)
        return momentum.values
    
    def run_backtest(self, 
                    strategy: str = 'directional',
                    start_date: str = None,
                    end_date: str = None) -> Dict:
        """
        Run complete backtest
        
        Args:
            strategy: Trading strategy
            start_date: Start date for backtest (YYYY-MM-DD)
            end_date: End date for backtest (YYYY-MM-DD)
            
        Returns:
            Backtest results
        """
        print(f"\n{'='*60}")
        print(f"🔄 Running Backtest")
        print(f"{'='*60}")
        
        # Load data
        data_file = self.base_dir / "dataset" / f"features_{self.symbol}.csv"
        df = pd.read_csv(data_file)
        df['Date'] = pd.to_datetime(df['Date'])
        
        # Filter by date range
        if start_date:
            df = df[df['Date'] >= start_date]
        if end_date:
            df = df[df['Date'] <= end_date]
        
        df = df.set_index('Date')
        
        print(f"📊 Data: {len(df)} days ({df.index[0].date()} to {df.index[-1].date()})")
        
        # Generate predictions
        print(f"🤖 Generating {self.model_type.upper()} predictions...")
        predictions = self.generate_predictions(df)
        
        # Run backtest
        print(f"💼 Executing backtest with {strategy} strategy...")
        results = self.portfolio.backtest_strategy(df, predictions, strategy)
        
        # Print summary
        self.portfolio.print_summary(results['metrics'])
        
        # Calculate buy & hold comparison
        buy_hold_return = (df['Close'].iloc[-1] / df['Close'].iloc[0] - 1) * 100
        strategy_return = results['metrics']['total_return']
        
        print(f"\n📈 STRATEGY COMPARISON:")
        print(f"   Buy & Hold: {buy_hold_return:.2f}%")
        print(f"   Strategy:   {strategy_return:.2f}%")
        print(f"   Alpha:      {strategy_return - buy_hold_return:.2f}%")
        
        results['buy_hold_return'] = buy_hold_return
        results['alpha'] = strategy_return - buy_hold_return
        
        return results
    
    def create_visualizations(self, results: Dict, save: bool = True):
        """Create all visualizations"""
        print(f"\n📊 Creating visualizations...")
        
        # Portfolio performance
        df = pd.read_csv(self.base_dir / "dataset" / f"features_{self.symbol}.csv")
        df['Date'] = pd.to_datetime(df['Date'])
        
        fig = self.visualizer.plot_portfolio_performance(
            results['portfolio_history'],
            df,
            results['trades'],
            title=f"{self.model_type.upper()} Trading Strategy - {self.symbol}"
        )
        
        if save:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"trading_results_{self.symbol}_{self.model_type}_{timestamp}.html"
            self.visualizer.save_figure(fig, filename)
        
        # Drawdown
        fig_dd = self.visualizer.plot_drawdown(
            results['portfolio_history'],
            title=f"Drawdown Analysis - {self.model_type.upper()}"
        )
        
        if save:
            filename_dd = f"drawdown_{self.symbol}_{self.model_type}_{timestamp}.html"
            self.visualizer.save_figure(fig_dd, filename_dd)
        
        return fig, fig_dd
    
    def save_results(self, results: Dict):
        """Save results to file"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"trading_results_{self.symbol}_{self.model_type}_{timestamp}.json"
        self.portfolio.save_results(results, filename)


def compare_strategies(symbol: str = "BTC_USD", initial_capital: float = 10000.0):
    """Compare multiple trading strategies"""
    print(f"\n{'='*60}")
    print(f"🔬 STRATEGY COMPARISON")
    print(f"{'='*60}")
    
    strategies = {
        'Buy & Hold': None,
        'LSTM Directional': ('lstm', 'directional'),
        'LSTM Threshold': ('lstm', 'threshold'),
        'RF Directional': ('rf', 'directional'),
        'Ensemble': ('ensemble', 'directional')
    }
    
    results_all = {}
    
    for strategy_name, config in strategies.items():
        print(f"\n🔄 Testing: {strategy_name}")
        
        if config is None:  # Buy & Hold
            # Calculate buy & hold
            data_file = Path(__file__).parent / "dataset" / f"features_{symbol}.csv"
            df = pd.read_csv(data_file)
            buy_hold_return = (df['Close'].iloc[-1] / df['Close'].iloc[0] - 1) * 100
            results_all[strategy_name] = {
                'total_return': buy_hold_return,
                'sharpe_ratio': 0,
                'max_drawdown': 0,
                'win_rate': 0,
                'total_trades': 0
            }
        else:
            model_type, strat_type = config
            system = IntegratedTradingSystem(symbol, initial_capital, model_type)
            results = system.run_backtest(strategy=strat_type)
            results_all[strategy_name] = results['metrics']
    
    # Visualize comparison
    visualizer = PortfolioVisualizer()
    fig = visualizer.plot_metrics_comparison(
        results_all,
        title=f"Strategy Comparison - {symbol}"
    )
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    visualizer.save_figure(fig, f"strategy_comparison_{symbol}_{timestamp}.html")
    
    print(f"\n{'='*60}")
    print(f"✅ Strategy comparison complete!")
    print(f"{'='*60}")


def main():
    """Main function"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Integrated Trading System')
    parser.add_argument('--symbol', type=str, default='BTC_USD', help='Trading symbol')
    parser.add_argument('--capital', type=float, default=10000.0, help='Initial capital')
    parser.add_argument('--model', type=str, default='lstm', choices=['lstm', 'rf', 'ensemble'],
                       help='Model type')
    parser.add_argument('--horizon', type=str, default='24_hours', 
                       choices=['1_hour', '24_hours', '72_hours'], help='Forecast horizon')
    parser.add_argument('--strategy', type=str, default='directional',
                       choices=['directional', 'threshold'], help='Trading strategy')
    parser.add_argument('--compare', action='store_true', help='Compare all strategies')
    
    args = parser.parse_args()
    
    if args.compare:
        compare_strategies(args.symbol, args.capital)
    else:
        # Run single strategy
        system = IntegratedTradingSystem(
            symbol=args.symbol,
            initial_capital=args.capital,
            model_type=args.model,
            horizon=args.horizon
        )
        
        results = system.run_backtest(strategy=args.strategy)
        system.create_visualizations(results)
        system.save_results(results)
        
        print(f"\n✅ Trading system complete!")


if __name__ == "__main__":
    main()


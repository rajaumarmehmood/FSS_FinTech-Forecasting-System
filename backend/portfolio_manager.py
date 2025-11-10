#!/usr/bin/env python3
"""
Portfolio Manager for Simulated Trading
Integrates with LSTM and Random Forest predictions
"""

import pandas as pd
import numpy as np
from datetime import datetime
from pathlib import Path
import json
import joblib
from typing import Dict, List, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')


class PortfolioManager:
    """
    Manages a simulated trading portfolio with buy/sell/hold decisions
    based on model predictions
    """
    
    def __init__(self, 
                 symbol: str = "BTC_USD",
                 initial_capital: float = 10000.0,
                 commission_rate: float = 0.001,  # 0.1% per trade
                 risk_per_trade: float = 0.02):   # Risk 2% per trade
        """
        Initialize portfolio manager
        
        Args:
            symbol: Trading symbol
            initial_capital: Starting capital in USD
            commission_rate: Trading commission (0.001 = 0.1%)
            risk_per_trade: Maximum risk per trade as fraction of capital
        """
        self.symbol = symbol
        self.initial_capital = initial_capital
        self.commission_rate = commission_rate
        self.risk_per_trade = risk_per_trade
        
        # Portfolio state
        self.cash = initial_capital
        self.positions = {}  # {symbol: quantity}
        self.portfolio_value_history = []
        self.trades_history = []
        
        # Performance metrics
        self.metrics = {
            'total_return': 0.0,
            'sharpe_ratio': 0.0,
            'max_drawdown': 0.0,
            'win_rate': 0.0,
            'total_trades': 0,
            'profitable_trades': 0
        }
        
        # Directories
        self.base_dir = Path(__file__).parent
        self.portfolio_dir = self.base_dir / "portfolio_data"
        self.portfolio_dir.mkdir(exist_ok=True)
        
        print(f"💼 Portfolio Manager initialized for {symbol}")
        print(f"💰 Initial Capital: ${initial_capital:,.2f}")
    
    def load_predictions(self, model_type: str = 'lstm', horizon: str = '24_hours') -> pd.DataFrame:
        """
        Load model predictions from saved results
        
        Args:
            model_type: 'lstm' or 'rf'
            horizon: Forecast horizon
            
        Returns:
            DataFrame with predictions and actual prices
        """
        # Load historical data
        data_file = self.base_dir / "dataset" / f"features_{self.symbol}.csv"
        df = pd.read_csv(data_file)
        df['Date'] = pd.to_datetime(df['Date'])
        
        return df
    
    def generate_signals(self, 
                        predictions: pd.DataFrame,
                        actual_prices: pd.DataFrame,
                        strategy: str = 'directional') -> pd.DataFrame:
        """
        Generate trading signals based on predictions
        
        Args:
            predictions: Model predictions
            actual_prices: Actual price data
            strategy: Trading strategy ('directional', 'threshold', 'ensemble')
            
        Returns:
            DataFrame with signals (1=buy, 0=hold, -1=sell)
        """
        signals = pd.DataFrame(index=actual_prices.index)
        signals['price'] = actual_prices['Close']
        
        if strategy == 'directional':
            # Simple directional strategy: buy if predicted return > 0
            signals['predicted_return'] = predictions['predicted_return']
            signals['signal'] = 0
            signals.loc[signals['predicted_return'] > 0.005, 'signal'] = 1  # Buy if >0.5% gain
            signals.loc[signals['predicted_return'] < -0.005, 'signal'] = -1  # Sell if >0.5% loss
            
        elif strategy == 'threshold':
            # Confidence-based strategy
            signals['predicted_return'] = predictions['predicted_return']
            signals['confidence'] = abs(predictions['predicted_return'])
            signals['signal'] = 0
            
            # Only trade with high confidence
            high_conf = signals['confidence'] > signals['confidence'].quantile(0.7)
            signals.loc[high_conf & (signals['predicted_return'] > 0), 'signal'] = 1
            signals.loc[high_conf & (signals['predicted_return'] < 0), 'signal'] = -1
        
        return signals
    
    def execute_trade(self, 
                     date: datetime,
                     price: float,
                     signal: int,
                     quantity: Optional[float] = None) -> Dict:
        """
        Execute a trade (buy/sell/hold)
        
        Args:
            date: Trade date
            price: Asset price
            signal: 1 (buy), -1 (sell), 0 (hold)
            quantity: Amount to trade (if None, use risk-based sizing)
            
        Returns:
            Trade details
        """
        if signal == 0:  # Hold
            return {'action': 'hold', 'quantity': 0, 'value': 0}
        
        # Calculate position size based on risk
        if quantity is None:
            portfolio_value = self.get_portfolio_value(price)
            risk_amount = portfolio_value * self.risk_per_trade
            quantity = risk_amount / price
        
        trade = {
            'date': date,
            'price': price,
            'action': 'buy' if signal == 1 else 'sell',
            'quantity': abs(quantity),
            'commission': 0,
            'value': 0
        }
        
        if signal == 1:  # Buy
            cost = quantity * price
            commission = cost * self.commission_rate
            total_cost = cost + commission
            
            # Check if we have enough cash
            if total_cost <= self.cash:
                self.cash -= total_cost
                self.positions[self.symbol] = self.positions.get(self.symbol, 0) + quantity
                trade['commission'] = commission
                trade['value'] = total_cost
                self.trades_history.append(trade)
                return trade
            else:
                return {'action': 'hold', 'quantity': 0, 'value': 0, 'reason': 'insufficient_funds'}
        
        elif signal == -1:  # Sell
            current_position = self.positions.get(self.symbol, 0)
            sell_quantity = min(quantity, current_position)
            
            if sell_quantity > 0:
                proceeds = sell_quantity * price
                commission = proceeds * self.commission_rate
                net_proceeds = proceeds - commission
                
                self.cash += net_proceeds
                self.positions[self.symbol] -= sell_quantity
                trade['quantity'] = sell_quantity
                trade['commission'] = commission
                trade['value'] = net_proceeds
                self.trades_history.append(trade)
                return trade
            else:
                return {'action': 'hold', 'quantity': 0, 'value': 0, 'reason': 'no_position'}
        
        return trade
    
    def get_portfolio_value(self, current_price: float) -> float:
        """Calculate current portfolio value"""
        position_value = self.positions.get(self.symbol, 0) * current_price
        return self.cash + position_value
    
    def backtest_strategy(self, 
                         df: pd.DataFrame,
                         predictions: np.ndarray,
                         strategy: str = 'directional') -> Dict:
        """
        Backtest a trading strategy
        
        Args:
            df: Historical data with prices
            predictions: Model predictions (returns)
            strategy: Trading strategy to use
            
        Returns:
            Backtest results and metrics
        """
        # Reset portfolio
        self.cash = self.initial_capital
        self.positions = {}
        self.trades_history = []
        self.portfolio_value_history = []
        
        # Ensure we have matching lengths
        min_len = min(len(df), len(predictions))
        df = df.iloc[:min_len].copy()
        predictions = predictions[:min_len]
        
        # Create predictions DataFrame
        pred_df = pd.DataFrame({
            'predicted_return': predictions
        }, index=df.index)
        
        # Generate signals
        signals = self.generate_signals(pred_df, df, strategy)
        
        # Execute trades
        for i, (idx, row) in enumerate(df.iterrows()):
            price = row['Close']
            signal = signals.iloc[i]['signal'] if i < len(signals) else 0
            
            # Execute trade
            self.execute_trade(idx, price, signal)
            
            # Record portfolio value
            portfolio_value = self.get_portfolio_value(price)
            self.portfolio_value_history.append({
                'date': idx,
                'value': portfolio_value,
                'cash': self.cash,
                'position_value': portfolio_value - self.cash,
                'price': price
            })
        
        # Calculate metrics
        metrics = self.calculate_metrics()
        
        return {
            'portfolio_history': pd.DataFrame(self.portfolio_value_history),
            'trades': pd.DataFrame(self.trades_history),
            'metrics': metrics,
            'signals': signals
        }
    
    def calculate_metrics(self) -> Dict:
        """Calculate portfolio performance metrics"""
        if not self.portfolio_value_history:
            return self.metrics
        
        portfolio_df = pd.DataFrame(self.portfolio_value_history)
        
        # Total return
        initial_value = self.initial_capital
        final_value = portfolio_df['value'].iloc[-1]
        total_return = (final_value - initial_value) / initial_value
        
        # Daily returns
        portfolio_df['returns'] = portfolio_df['value'].pct_change()
        daily_returns = portfolio_df['returns'].dropna()
        
        # Sharpe ratio (assuming 252 trading days, 0% risk-free rate)
        if len(daily_returns) > 1 and daily_returns.std() > 0:
            sharpe_ratio = np.sqrt(252) * daily_returns.mean() / daily_returns.std()
        else:
            sharpe_ratio = 0.0
        
        # Maximum drawdown
        cumulative = (1 + daily_returns).cumprod()
        running_max = cumulative.expanding().max()
        drawdown = (cumulative - running_max) / running_max
        max_drawdown = drawdown.min()
        
        # Win rate
        trades_df = pd.DataFrame(self.trades_history)
        if len(trades_df) > 0:
            buy_trades = trades_df[trades_df['action'] == 'buy'].copy()
            sell_trades = trades_df[trades_df['action'] == 'sell'].copy()
            
            total_trades = min(len(buy_trades), len(sell_trades))
            profitable_trades = 0
            
            for i in range(total_trades):
                buy_price = buy_trades.iloc[i]['price']
                sell_price = sell_trades.iloc[i]['price']
                if sell_price > buy_price:
                    profitable_trades += 1
            
            win_rate = profitable_trades / total_trades if total_trades > 0 else 0
        else:
            total_trades = 0
            profitable_trades = 0
            win_rate = 0.0
        
        # Volatility
        volatility = daily_returns.std() * np.sqrt(252) if len(daily_returns) > 1 else 0.0
        
        self.metrics = {
            'total_return': total_return * 100,  # Percentage
            'sharpe_ratio': sharpe_ratio,
            'max_drawdown': max_drawdown * 100,  # Percentage
            'volatility': volatility * 100,  # Percentage
            'win_rate': win_rate * 100,  # Percentage
            'total_trades': total_trades,
            'profitable_trades': profitable_trades,
            'final_value': final_value,
            'total_pnl': final_value - initial_value
        }
        
        return self.metrics
    
    def save_results(self, results: Dict, filename: str = None):
        """Save portfolio results to file"""
        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"portfolio_{self.symbol}_{timestamp}.json"
        
        filepath = self.portfolio_dir / filename
        
        # Convert DataFrames to dict for JSON serialization
        results_json = {
            'symbol': self.symbol,
            'initial_capital': self.initial_capital,
            'timestamp': datetime.now().isoformat(),
            'metrics': results['metrics'],
            'portfolio_history': results['portfolio_history'].to_dict(orient='records'),
            'trades': results['trades'].to_dict(orient='records') if len(results['trades']) > 0 else []
        }
        
        with open(filepath, 'w') as f:
            json.dump(results_json, f, indent=2, default=str)
        
        print(f"💾 Portfolio results saved to {filepath}")
    
    def print_summary(self, metrics: Dict):
        """Print portfolio performance summary"""
        print("\n" + "="*60)
        print("📊 PORTFOLIO PERFORMANCE SUMMARY")
        print("="*60)
        print(f"💰 Initial Capital:    ${self.initial_capital:,.2f}")
        print(f"💰 Final Value:        ${metrics['final_value']:,.2f}")
        print(f"📈 Total P&L:          ${metrics['total_pnl']:,.2f} ({metrics['total_return']:.2f}%)")
        print(f"📊 Sharpe Ratio:       {metrics['sharpe_ratio']:.2f}")
        print(f"📉 Max Drawdown:       {metrics['max_drawdown']:.2f}%")
        print(f"📊 Volatility:         {metrics['volatility']:.2f}%")
        print(f"🎯 Win Rate:           {metrics['win_rate']:.1f}%")
        print(f"🔄 Total Trades:       {metrics['total_trades']}")
        print(f"✅ Profitable Trades:  {metrics['profitable_trades']}")
        print("="*60)


def main():
    """Demo portfolio management"""
    print("💼 Portfolio Management System Demo")
    print("="*60)
    
    # Initialize portfolio
    portfolio = PortfolioManager(
        symbol="BTC_USD",
        initial_capital=10000.0,
        commission_rate=0.001,
        risk_per_trade=0.02
    )
    
    # Load data
    data_file = Path(__file__).parent / "dataset" / "features_BTC_USD.csv"
    df = pd.read_csv(data_file)
    df['Date'] = pd.to_datetime(df['Date'])
    df = df.set_index('Date')
    
    # Generate simple predictions (for demo)
    # In practice, load from LSTM/RF predictions
    df['returns'] = df['Close'].pct_change()
    predictions = df['returns'].shift(-1).fillna(0).values  # Next day's return
    
    # Backtest strategy
    print(f"\n🔄 Running backtest on {len(df)} days of data...")
    results = portfolio.backtest_strategy(df, predictions, strategy='directional')
    
    # Print summary
    portfolio.print_summary(results['metrics'])
    
    # Save results
    portfolio.save_results(results)
    
    print(f"\n✅ Backtest complete!")
    print(f"📈 Portfolio grew from ${portfolio.initial_capital:,.2f} to ${results['metrics']['final_value']:,.2f}")


if __name__ == "__main__":
    main()


#!/usr/bin/env python3
"""
Portfolio Visualization
Create interactive charts for portfolio performance
"""

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np
from pathlib import Path
from datetime import datetime


class PortfolioVisualizer:
    """Create visualizations for portfolio performance"""
    
    def __init__(self, output_dir: str = "portfolio_visualizations"):
        self.base_dir = Path(__file__).parent
        self.output_dir = self.base_dir / output_dir
        self.output_dir.mkdir(exist_ok=True)
    
    def plot_portfolio_performance(self,
                                   portfolio_history: pd.DataFrame,
                                   price_data: pd.DataFrame,
                                   trades: pd.DataFrame = None,
                                   title: str = "Portfolio Performance"):
        """
        Create comprehensive portfolio performance visualization
        
        Args:
            portfolio_history: DataFrame with portfolio values over time
            price_data: DataFrame with asset prices
            trades: DataFrame with trade history
            title: Chart title
        """
        # Create subplots
        fig = make_subplots(
            rows=3, cols=1,
            shared_xaxes=True,
            vertical_spacing=0.05,
            subplot_titles=(
                'Portfolio Value & Asset Price',
                'Cash vs Position Value',
                'Cumulative Returns'
            ),
            row_heights=[0.4, 0.3, 0.3]
        )
        
        # Plot 1: Portfolio Value and Asset Price
        fig.add_trace(
            go.Scatter(
                x=portfolio_history['date'],
                y=portfolio_history['value'],
                name='Portfolio Value',
                line=dict(color='green', width=2),
                hovertemplate='<b>Portfolio</b><br>Date: %{x}<br>Value: $%{y:,.2f}<extra></extra>'
            ),
            row=1, col=1
        )
        
        # Add asset price on secondary y-axis
        fig.add_trace(
            go.Scatter(
                x=portfolio_history['date'],
                y=portfolio_history['price'],
                name='Asset Price',
                line=dict(color='blue', width=1, dash='dash'),
                yaxis='y2',
                hovertemplate='<b>Price</b><br>Date: %{x}<br>Price: $%{y:,.2f}<extra></extra>'
            ),
            row=1, col=1
        )
        
        # Add buy/sell markers if trades provided
        if trades is not None and len(trades) > 0:
            buys = trades[trades['action'] == 'buy']
            sells = trades[trades['action'] == 'sell']
            
            if len(buys) > 0:
                fig.add_trace(
                    go.Scatter(
                        x=buys['date'],
                        y=buys['price'],
                        mode='markers',
                        name='Buy',
                        marker=dict(symbol='triangle-up', size=10, color='green'),
                        yaxis='y2',
                        hovertemplate='<b>BUY</b><br>Date: %{x}<br>Price: $%{y:,.2f}<extra></extra>'
                    ),
                    row=1, col=1
                )
            
            if len(sells) > 0:
                fig.add_trace(
                    go.Scatter(
                        x=sells['date'],
                        y=sells['price'],
                        mode='markers',
                        name='Sell',
                        marker=dict(symbol='triangle-down', size=10, color='red'),
                        yaxis='y2',
                        hovertemplate='<b>SELL</b><br>Date: %{x}<br>Price: $%{y:,.2f}<extra></extra>'
                    ),
                    row=1, col=1
                )
        
        # Plot 2: Cash vs Position Value
        fig.add_trace(
            go.Scatter(
                x=portfolio_history['date'],
                y=portfolio_history['cash'],
                name='Cash',
                fill='tozeroy',
                line=dict(color='lightblue'),
                hovertemplate='<b>Cash</b><br>Date: %{x}<br>Amount: $%{y:,.2f}<extra></extra>'
            ),
            row=2, col=1
        )
        
        fig.add_trace(
            go.Scatter(
                x=portfolio_history['date'],
                y=portfolio_history['position_value'],
                name='Position Value',
                fill='tozeroy',
                line=dict(color='orange'),
                hovertemplate='<b>Position</b><br>Date: %{x}<br>Value: $%{y:,.2f}<extra></extra>'
            ),
            row=2, col=1
        )
        
        # Plot 3: Cumulative Returns
        initial_value = portfolio_history['value'].iloc[0]
        cumulative_returns = (portfolio_history['value'] / initial_value - 1) * 100
        
        # Buy & hold returns
        initial_price = portfolio_history['price'].iloc[0]
        buy_hold_returns = (portfolio_history['price'] / initial_price - 1) * 100
        
        fig.add_trace(
            go.Scatter(
                x=portfolio_history['date'],
                y=cumulative_returns,
                name='Strategy Returns',
                line=dict(color='green', width=2),
                hovertemplate='<b>Strategy</b><br>Date: %{x}<br>Return: %{y:.2f}%<extra></extra>'
            ),
            row=3, col=1
        )
        
        fig.add_trace(
            go.Scatter(
                x=portfolio_history['date'],
                y=buy_hold_returns,
                name='Buy & Hold Returns',
                line=dict(color='gray', width=1, dash='dash'),
                hovertemplate='<b>Buy & Hold</b><br>Date: %{x}<br>Return: %{y:.2f}%<extra></extra>'
            ),
            row=3, col=1
        )
        
        # Add zero line
        fig.add_hline(y=0, line_dash="dot", line_color="gray", row=3, col=1)
        
        # Update layout
        fig.update_xaxes(title_text="Date", row=3, col=1)
        fig.update_yaxes(title_text="Value ($)", row=1, col=1)
        fig.update_yaxes(title_text="Price ($)", secondary_y=True, row=1, col=1)
        fig.update_yaxes(title_text="Amount ($)", row=2, col=1)
        fig.update_yaxes(title_text="Return (%)", row=3, col=1)
        
        fig.update_layout(
            title=title,
            height=1000,
            showlegend=True,
            hovermode='x unified',
            template='plotly_white'
        )
        
        return fig
    
    def plot_metrics_comparison(self, metrics_dict: dict, title: str = "Strategy Comparison"):
        """
        Compare metrics across different strategies
        
        Args:
            metrics_dict: Dictionary of {strategy_name: metrics}
            title: Chart title
        """
        strategies = list(metrics_dict.keys())
        metric_names = ['total_return', 'sharpe_ratio', 'max_drawdown', 'win_rate']
        metric_labels = ['Total Return (%)', 'Sharpe Ratio', 'Max Drawdown (%)', 'Win Rate (%)']
        
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=metric_labels,
            specs=[[{'type': 'bar'}, {'type': 'bar'}],
                   [{'type': 'bar'}, {'type': 'bar'}]]
        )
        
        positions = [(1, 1), (1, 2), (2, 1), (2, 2)]
        colors = ['green', 'blue', 'red', 'orange']
        
        for idx, (metric, label) in enumerate(zip(metric_names, metric_labels)):
            row, col = positions[idx]
            values = [metrics_dict[s].get(metric, 0) for s in strategies]
            
            fig.add_trace(
                go.Bar(
                    x=strategies,
                    y=values,
                    name=label,
                    marker_color=colors[idx],
                    showlegend=False,
                    hovertemplate='<b>%{x}</b><br>' + label + ': %{y:.2f}<extra></extra>'
                ),
                row=row, col=col
            )
        
        fig.update_layout(
            title=title,
            height=600,
            showlegend=False,
            template='plotly_white'
        )
        
        return fig
    
    def plot_drawdown(self, portfolio_history: pd.DataFrame, title: str = "Drawdown Analysis"):
        """Plot portfolio drawdown over time"""
        portfolio_df = portfolio_history.copy()
        portfolio_df['cumulative'] = portfolio_df['value'] / portfolio_df['value'].iloc[0]
        portfolio_df['running_max'] = portfolio_df['cumulative'].expanding().max()
        portfolio_df['drawdown'] = (portfolio_df['cumulative'] - portfolio_df['running_max']) / portfolio_df['running_max'] * 100
        
        fig = go.Figure()
        
        fig.add_trace(
            go.Scatter(
                x=portfolio_df['date'],
                y=portfolio_df['drawdown'],
                fill='tozeroy',
                name='Drawdown',
                line=dict(color='red'),
                fillcolor='rgba(255, 0, 0, 0.3)',
                hovertemplate='<b>Drawdown</b><br>Date: %{x}<br>Drawdown: %{y:.2f}%<extra></extra>'
            )
        )
        
        fig.add_hline(y=0, line_dash="dot", line_color="gray")
        
        fig.update_layout(
            title=title,
            xaxis_title="Date",
            yaxis_title="Drawdown (%)",
            template='plotly_white',
            hovermode='x'
        )
        
        return fig
    
    def save_figure(self, fig, filename: str):
        """Save figure as HTML"""
        filepath = self.output_dir / filename
        fig.write_html(str(filepath))
        print(f"📊 Visualization saved to {filepath}")
        return filepath


def main():
    """Demo visualization"""
    print("📊 Portfolio Visualization Demo")
    
    # Load sample portfolio results
    from portfolio_manager import PortfolioManager
    
    portfolio = PortfolioManager("BTC_USD", initial_capital=10000.0)
    
    # Load data
    data_file = Path(__file__).parent / "dataset" / "features_BTC_USD.csv"
    df = pd.read_csv(data_file)
    df['Date'] = pd.to_datetime(df['Date'])
    df = df.set_index('Date')
    
    # Simple predictions
    df['returns'] = df['Close'].pct_change()
    predictions = df['returns'].shift(-1).fillna(0).values
    
    # Backtest
    results = portfolio.backtest_strategy(df, predictions)
    
    # Visualize
    visualizer = PortfolioVisualizer()
    
    fig = visualizer.plot_portfolio_performance(
        results['portfolio_history'],
        df.reset_index(),
        results['trades'],
        title=f"Portfolio Performance - {portfolio.symbol}"
    )
    
    visualizer.save_figure(fig, f"portfolio_performance_{portfolio.symbol}.html")
    
    # Drawdown
    fig_drawdown = visualizer.plot_drawdown(results['portfolio_history'])
    visualizer.save_figure(fig_drawdown, f"portfolio_drawdown_{portfolio.symbol}.html")
    
    print("✅ Visualizations created!")


if __name__ == "__main__":
    main()


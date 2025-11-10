"""
Interactive Candlestick Chart Visualizer with Prediction Error Overlays
Shows actual vs predicted prices with error visualization
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.dates import DateFormatter
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime, timedelta
from pathlib import Path
import joblib
import warnings
warnings.filterwarnings('ignore')


class CandlestickVisualizer:
    """Create interactive candlestick charts with prediction error overlays"""
    
    def __init__(self, symbol="BTC_USD", base_dir="."):
        self.symbol = symbol
        self.base_dir = Path(base_dir)
        self.plots_dir = self.base_dir / "plots"
        self.plots_dir.mkdir(exist_ok=True)
    
    def load_predictions(self, model_type='lstm', horizon='24_hours'):
        """Load model predictions from saved results"""
        try:
            if model_type == 'lstm':
                from lstm_3_horizons import LSTMPredictor
                predictor = LSTMPredictor(self.symbol)
            else:
                from rf_3_horizons import RandomForestPredictor
                predictor = RandomForestPredictor(self.symbol)
            
            # Load data and get predictions
            df = predictor.load_data()
            
            # Check if we have saved results
            if hasattr(predictor, 'results') and horizon in predictor.results:
                return predictor.results[horizon]
            
            return None
        except Exception as e:
            print(f"Error loading predictions: {e}")
            return None
    
    def create_candlestick_with_errors(self, df, predictions, horizon='24_hours',
                                       model_type='lstm', save=True, show=True):
        """
        Create interactive candlestick chart with prediction errors
        
        Args:
            df: DataFrame with OHLCV data
            predictions: Dictionary with prediction results (y_test, y_pred)
            horizon: Forecast horizon
            model_type: 'lstm' or 'rf'
            save: Save the plot
            show: Display the plot
        """
        # Prepare data
        df = df.copy()
        df['Date'] = pd.to_datetime(df['Date'])
        df = df.sort_values('Date')
        
        # Get test period data
        if predictions is None or 'y_test' not in predictions:
            print("No predictions available")
            return
        
        y_test = predictions['y_test']
        y_pred = predictions['y_pred']
        
        # Get the test period dates (last N points)
        test_size = len(y_test)
        test_df = df.iloc[-test_size:].copy()
        test_df['Actual'] = y_test
        test_df['Predicted'] = y_pred
        test_df['Error'] = y_pred - y_test
        test_df['Error_Pct'] = (test_df['Error'] / y_test) * 100
        
        # Create figure with subplots
        fig = make_subplots(
            rows=3, cols=1,
            shared_xaxes=True,
            vertical_spacing=0.05,
            subplot_titles=(
                f'{self.symbol} - Candlestick with Predictions ({model_type.upper()} {horizon})',
                'Prediction Error ($)',
                'Prediction Error (%)'
            ),
            row_heights=[0.6, 0.2, 0.2]
        )
        
        # Row 1: Candlestick chart
        fig.add_trace(
            go.Candlestick(
                x=test_df['Date'],
                open=test_df['Open'],
                high=test_df['High'],
                low=test_df['Low'],
                close=test_df['Close'],
                name='Actual Price',
                increasing_line_color='green',
                decreasing_line_color='red'
            ),
            row=1, col=1
        )
        
        # Add predicted prices as scatter
        fig.add_trace(
            go.Scatter(
                x=test_df['Date'],
                y=test_df['Predicted'],
                mode='markers+lines',
                name='Predicted Close',
                marker=dict(size=8, color='blue', symbol='diamond'),
                line=dict(color='blue', width=2, dash='dash')
            ),
            row=1, col=1
        )
        
        # Add error bands
        fig.add_trace(
            go.Scatter(
                x=test_df['Date'],
                y=test_df['Actual'],
                mode='lines',
                name='Actual Close',
                line=dict(color='black', width=1),
                showlegend=False
            ),
            row=1, col=1
        )
        
        # Row 2: Absolute error
        colors = ['red' if e > 0 else 'green' for e in test_df['Error']]
        fig.add_trace(
            go.Bar(
                x=test_df['Date'],
                y=test_df['Error'],
                name='Error ($)',
                marker_color=colors,
                showlegend=True
            ),
            row=2, col=1
        )
        
        # Add zero line
        fig.add_hline(y=0, line_dash="dash", line_color="gray", row=2, col=1)
        
        # Row 3: Percentage error
        colors_pct = ['red' if e > 0 else 'green' for e in test_df['Error_Pct']]
        fig.add_trace(
            go.Bar(
                x=test_df['Date'],
                y=test_df['Error_Pct'],
                name='Error (%)',
                marker_color=colors_pct,
                showlegend=True
            ),
            row=3, col=1
        )
        
        # Add zero line
        fig.add_hline(y=0, line_dash="dash", line_color="gray", row=3, col=1)
        
        # Update layout
        fig.update_layout(
            height=1000,
            title_text=f"{self.symbol} Price Predictions - {model_type.upper()} {horizon}",
            showlegend=True,
            hovermode='x unified',
            xaxis_rangeslider_visible=False
        )
        
        # Update axes
        fig.update_xaxes(title_text="Date", row=3, col=1)
        fig.update_yaxes(title_text="Price ($)", row=1, col=1)
        fig.update_yaxes(title_text="Error ($)", row=2, col=1)
        fig.update_yaxes(title_text="Error (%)", row=3, col=1)
        
        # Save
        if save:
            output_file = self.plots_dir / f"candlestick_{model_type}_{self.symbol}_{horizon}.html"
            fig.write_html(str(output_file))
            print(f"📊 Candlestick chart saved: {output_file}")
        
        # Show
        if show:
            fig.show()
        
        return fig
    
    def create_prediction_comparison(self, df, lstm_results, rf_results, 
                                    horizon='24_hours', save=True):
        """
        Compare LSTM and RF predictions side by side
        
        Args:
            df: DataFrame with price data
            lstm_results: LSTM prediction results
            rf_results: RF prediction results
            horizon: Forecast horizon
            save: Save the plot
        """
        df = df.copy()
        df['Date'] = pd.to_datetime(df['Date'])
        df = df.sort_values('Date')
        
        # Get test data
        lstm_test = lstm_results.get('y_test', [])
        lstm_pred = lstm_results.get('y_pred', [])
        rf_test = rf_results.get('y_test', [])
        rf_pred = rf_results.get('y_pred', [])
        
        if len(lstm_test) == 0 or len(rf_test) == 0:
            print("Insufficient prediction data")
            return
        
        # Use the smaller test size
        test_size = min(len(lstm_test), len(rf_test))
        test_df = df.iloc[-test_size:].copy()
        
        # Create figure
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=(
                f'LSTM Predictions - {horizon}',
                f'Random Forest Predictions - {horizon}',
                'LSTM Error Distribution',
                'RF Error Distribution'
            ),
            specs=[[{"secondary_y": False}, {"secondary_y": False}],
                   [{"secondary_y": False}, {"secondary_y": False}]]
        )
        
        # LSTM actual vs predicted
        fig.add_trace(
            go.Scatter(x=test_df['Date'], y=lstm_test[:test_size], 
                      name='Actual', line=dict(color='black')),
            row=1, col=1
        )
        fig.add_trace(
            go.Scatter(x=test_df['Date'], y=lstm_pred[:test_size], 
                      name='LSTM Pred', line=dict(color='blue', dash='dash')),
            row=1, col=1
        )
        
        # RF actual vs predicted
        fig.add_trace(
            go.Scatter(x=test_df['Date'], y=rf_test[:test_size], 
                      name='Actual', line=dict(color='black'), showlegend=False),
            row=1, col=2
        )
        fig.add_trace(
            go.Scatter(x=test_df['Date'], y=rf_pred[:test_size], 
                      name='RF Pred', line=dict(color='green', dash='dash')),
            row=1, col=2
        )
        
        # LSTM error distribution
        lstm_errors = lstm_pred[:test_size] - lstm_test[:test_size]
        fig.add_trace(
            go.Histogram(x=lstm_errors, name='LSTM Errors', 
                        marker_color='blue', nbinsx=20),
            row=2, col=1
        )
        
        # RF error distribution
        rf_errors = rf_pred[:test_size] - rf_test[:test_size]
        fig.add_trace(
            go.Histogram(x=rf_errors, name='RF Errors', 
                        marker_color='green', nbinsx=20),
            row=2, col=2
        )
        
        # Update layout
        fig.update_layout(
            height=800,
            title_text=f"{self.symbol} - Model Comparison ({horizon})",
            showlegend=True
        )
        
        # Save
        if save:
            output_file = self.plots_dir / f"comparison_{self.symbol}_{horizon}.html"
            fig.write_html(str(output_file))
            print(f"📊 Comparison chart saved: {output_file}")
        
        return fig
    
    def create_performance_over_time(self, metrics_history, save=True):
        """
        Visualize model performance metrics over time
        
        Args:
            metrics_history: DataFrame with historical metrics
            save: Save the plot
        """
        if len(metrics_history) == 0:
            print("No metrics history available")
            return
        
        metrics_history['timestamp'] = pd.to_datetime(metrics_history['timestamp'])
        
        # Create subplots for different metrics
        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=('R² Score Over Time', 'RMSE Over Time',
                          'Direction Accuracy Over Time', 'MAPE Over Time'),
            specs=[[{"secondary_y": False}, {"secondary_y": False}],
                   [{"secondary_y": False}, {"secondary_y": False}]]
        )
        
        # Plot for each model type and horizon
        for model_type in metrics_history['model_type'].unique():
            for horizon in metrics_history['horizon'].unique():
                mask = (metrics_history['model_type'] == model_type) & \
                       (metrics_history['horizon'] == horizon)
                data = metrics_history[mask].sort_values('timestamp')
                
                if len(data) == 0:
                    continue
                
                label = f"{model_type.upper()} {horizon}"
                
                # R²
                fig.add_trace(
                    go.Scatter(x=data['timestamp'], y=data['r2'], 
                              name=label, mode='lines+markers'),
                    row=1, col=1
                )
                
                # RMSE
                fig.add_trace(
                    go.Scatter(x=data['timestamp'], y=data['rmse'], 
                              name=label, showlegend=False, mode='lines+markers'),
                    row=1, col=2
                )
                
                # Direction Accuracy
                fig.add_trace(
                    go.Scatter(x=data['timestamp'], y=data['direction_accuracy'], 
                              name=label, showlegend=False, mode='lines+markers'),
                    row=2, col=1
                )
                
                # MAPE
                fig.add_trace(
                    go.Scatter(x=data['timestamp'], y=data['mape'], 
                              name=label, showlegend=False, mode='lines+markers'),
                    row=2, col=2
                )
        
        # Update layout
        fig.update_layout(
            height=800,
            title_text=f"{self.symbol} - Performance Metrics Over Time",
            showlegend=True,
            hovermode='x unified'
        )
        
        fig.update_yaxes(title_text="R²", row=1, col=1)
        fig.update_yaxes(title_text="RMSE ($)", row=1, col=2)
        fig.update_yaxes(title_text="Direction Acc (%)", row=2, col=1)
        fig.update_yaxes(title_text="MAPE (%)", row=2, col=2)
        
        # Save
        if save:
            output_file = self.plots_dir / f"performance_over_time_{self.symbol}.html"
            fig.write_html(str(output_file))
            print(f"📊 Performance chart saved: {output_file}")
        
        return fig


def main():
    """Test candlestick visualizer"""
    visualizer = CandlestickVisualizer(symbol="BTC_USD")
    
    # Load data
    df = pd.read_csv("dataset/features_BTC_USD.csv")
    
    # Try to load LSTM predictions
    from lstm_3_horizons import LSTMPredictor
    lstm_predictor = LSTMPredictor("BTC_USD")
    lstm_predictor.load_data()
    
    # Create visualizations if results are available
    print("📊 Creating candlestick visualizations...")
    
    # Load metrics history
    from continuous_learning_manager import ContinuousLearningManager
    cl_manager = ContinuousLearningManager(symbol="BTC_USD")
    
    if len(cl_manager.performance_history) > 0:
        visualizer.create_performance_over_time(cl_manager.performance_history)
    
    print("✅ Visualizations created!")


if __name__ == "__main__":
    main()


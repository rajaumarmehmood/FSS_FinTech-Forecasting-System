import React, { useState, useEffect } from 'react';
import axios from 'axios';
import { LineChart, Line, AreaChart, Area, BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer } from 'recharts';
import './PortfolioDashboard.css';

const API_BASE_URL = 'http://127.0.0.1:5000';

const PortfolioDashboard = () => {
  const [portfolioStatus, setPortfolioStatus] = useState(null);
  const [portfolioHistory, setPortfolioHistory] = useState(null);
  const [learningStatus, setLearningStatus] = useState(null);
  const [predictions, setPredictions] = useState(null);
  const [systemStatus, setSystemStatus] = useState(null);
  const [loading, setLoading] = useState(true);
  const [activeTab, setActiveTab] = useState('overview');
  const [backtesting, setBacktesting] = useState(false);

  useEffect(() => {
    fetchAllData();
    const interval = setInterval(fetchAllData, 30000); // Refresh every 30s
    return () => clearInterval(interval);
  }, []);

  const fetchAllData = async () => {
    try {
      setLoading(true);
      const [statusRes, historyRes, learningRes, predsRes, sysRes] = await Promise.all([
        axios.get(`${API_BASE_URL}/api/portfolio/status?symbol=BTC_USD`),
        axios.get(`${API_BASE_URL}/api/portfolio/history?symbol=BTC_USD`),
        axios.get(`${API_BASE_URL}/api/learning/status?symbol=BTC_USD`),
        axios.get(`${API_BASE_URL}/api/predictions/latest?symbol=BTC_USD`),
        axios.get(`${API_BASE_URL}/api/system/status?symbol=BTC_USD`)
      ]);

      setPortfolioStatus(statusRes.data.data);
      setPortfolioHistory(historyRes.data.data);
      setLearningStatus(learningRes.data.data);
      setPredictions(predsRes.data.data);
      setSystemStatus(sysRes.data.data);
    } catch (error) {
      console.error('Error fetching data:', error);
    } finally {
      setLoading(false);
    }
  };

  const handleBacktest = async (params) => {
    try {
      setBacktesting(true);
      const response = await axios.post(`${API_BASE_URL}/api/portfolio/backtest`, {
        symbol: 'BTC_USD',
        model_type: params.modelType || 'lstm',
        strategy: params.strategy || 'directional',
        initial_capital: params.capital || 10000
      });
      
      alert('Backtest completed! Check the results.');
      fetchAllData();
    } catch (error) {
      console.error('Backtest error:', error);
      alert('Backtest failed: ' + (error.response?.data?.error || error.message));
    } finally {
      setBacktesting(false);
    }
  };

  const handleRetrain = async () => {
    if (!window.confirm('Trigger model retraining? This may take a few minutes.')) return;
    
    try {
      await axios.post(`${API_BASE_URL}/api/learning/retrain`, {
        symbol: 'BTC_USD',
        models: ['lstm', 'rf']
      });
      alert('Retraining started successfully!');
      fetchAllData();
    } catch (error) {
      console.error('Retrain error:', error);
      alert('Retraining failed: ' + error.message);
    }
  };

  const formatCurrency = (value) => {
    return new Intl.NumberFormat('en-US', {
      style: 'currency',
      currency: 'USD',
      minimumFractionDigits: 2
    }).format(value);
  };

  const formatPercent = (value) => {
    return `${value >= 0 ? '+' : ''}${value.toFixed(2)}%`;
  };

  if (loading && !portfolioStatus) {
    return (
      <div className="portfolio-loading">
        <div className="spinner"></div>
        <p>Loading Portfolio Dashboard...</p>
      </div>
    );
  }

  return (
    <div className="portfolio-dashboard">
      {/* Header */}
      <div className="dashboard-header">
        <div className="header-content">
          <h1>💼 Portfolio Management Dashboard</h1>
          <div className="header-stats">
            {systemStatus && (
              <>
                <div className="stat-badge">
                  <span className="badge-label">Data Age</span>
                  <span className={`badge-value ${systemStatus.data_age_days > 1 ? 'warning' : 'success'}`}>
                    {systemStatus.data_age_days} days
                  </span>
                </div>
                <div className="stat-badge">
                  <span className="badge-label">Models</span>
                  <span className="badge-value success">Active</span>
                </div>
                <div className="stat-badge">
                  <span className="badge-label">Status</span>
                  <span className="badge-value success">Online</span>
                </div>
              </>
            )}
          </div>
        </div>
      </div>

      {/* Tab Navigation */}
      <div className="tab-navigation">
        {['overview', 'portfolio', 'learning', 'predictions', 'backtest'].map(tab => (
          <button
            key={tab}
            className={`tab-btn ${activeTab === tab ? 'active' : ''}`}
            onClick={() => setActiveTab(tab)}
          >
            {tab.charAt(0).toUpperCase() + tab.slice(1)}
          </button>
        ))}
      </div>

      {/* Tab Content */}
      <div className="tab-content">
        
        {/* Overview Tab */}
        {activeTab === 'overview' && portfolioStatus && (
          <div className="overview-tab">
            <div className="metrics-grid">
              {/* Portfolio Metrics */}
              <div className="metric-card highlight">
                <h3>💰 Portfolio Value</h3>
                <div className="metric-value large">
                  {formatCurrency(portfolioStatus.metrics.final_value)}
                </div>
                <div className="metric-detail">
                  Initial: {formatCurrency(portfolioStatus.initial_capital)}
                </div>
              </div>

              <div className="metric-card positive">
                <h3>📈 Total Return</h3>
                <div className="metric-value large">
                  {formatPercent(portfolioStatus.metrics.total_return)}
                </div>
                <div className="metric-detail">
                  P&L: {formatCurrency(portfolioStatus.metrics.total_pnl)}
                </div>
              </div>

              <div className="metric-card">
                <h3>📊 Sharpe Ratio</h3>
                <div className="metric-value large">
                  {portfolioStatus.metrics.sharpe_ratio.toFixed(2)}
                </div>
                <div className="metric-detail">
                  {portfolioStatus.metrics.sharpe_ratio > 2 ? 'Excellent' : 
                   portfolioStatus.metrics.sharpe_ratio > 1 ? 'Good' : 'Fair'}
                </div>
              </div>

              <div className="metric-card">
                <h3>📉 Max Drawdown</h3>
                <div className="metric-value large">
                  {formatPercent(portfolioStatus.metrics.max_drawdown)}
                </div>
                <div className="metric-detail">
                  {Math.abs(portfolioStatus.metrics.max_drawdown) < 5 ? 'Low Risk' : 'Moderate Risk'}
                </div>
              </div>

              <div className="metric-card">
                <h3>🎯 Win Rate</h3>
                <div className="metric-value large">
                  {formatPercent(portfolioStatus.metrics.win_rate)}
                </div>
                <div className="metric-detail">
                  {portfolioStatus.metrics.profitable_trades}/{portfolioStatus.metrics.total_trades} trades
                </div>
              </div>

              <div className="metric-card">
                <h3>📊 Volatility</h3>
                <div className="metric-value large">
                  {formatPercent(portfolioStatus.metrics.volatility)}
                </div>
                <div className="metric-detail">
                  {portfolioStatus.metrics.volatility < 5 ? 'Stable' : 'Moderate'}
                </div>
              </div>
            </div>

            {/* Quick Actions */}
            <div className="quick-actions">
              <button className="action-btn primary" onClick={() => setActiveTab('backtest')}>
                🔄 Run Backtest
              </button>
              <button className="action-btn secondary" onClick={handleRetrain}>
                🤖 Retrain Models
              </button>
              <button className="action-btn secondary" onClick={fetchAllData}>
                🔄 Refresh Data
              </button>
            </div>
          </div>
        )}

        {/* Portfolio Tab */}
        {activeTab === 'portfolio' && portfolioHistory && (
          <div className="portfolio-tab">
            <h2>📈 Portfolio Performance</h2>
            
            {/* Portfolio Value Chart */}
            <div className="chart-container">
              <h3>Portfolio Value Over Time</h3>
              <ResponsiveContainer width="100%" height={400}>
                <AreaChart data={portfolioHistory.portfolio_history}>
                  <CartesianGrid strokeDasharray="3 3" />
                  <XAxis dataKey="date" />
                  <YAxis domain={['auto', 'auto']} />
                  <Tooltip formatter={(value) => formatCurrency(value)} />
                  <Legend />
                  <Area 
                    type="monotone" 
                    dataKey="value" 
                    stroke="#3498db" 
                    fill="#3498db" 
                    fillOpacity={0.3} 
                    name="Portfolio Value"
                  />
                  <Line 
                    type="monotone" 
                    dataKey="price" 
                    stroke="#e74c3c" 
                    strokeDasharray="5 5"
                    name="Asset Price"
                  />
                </AreaChart>
              </ResponsiveContainer>
            </div>

            {/* Cash vs Position */}
            <div className="chart-container">
              <h3>Cash vs Position Value</h3>
              <ResponsiveContainer width="100%" height={300}>
                <AreaChart data={portfolioHistory.portfolio_history}>
                  <CartesianGrid strokeDasharray="3 3" />
                  <XAxis dataKey="date" />
                  <YAxis />
                  <Tooltip formatter={(value) => formatCurrency(value)} />
                  <Legend />
                  <Area 
                    type="monotone" 
                    dataKey="cash" 
                    stackId="1"
                    stroke="#27ae60" 
                    fill="#27ae60" 
                    name="Cash"
                  />
                  <Area 
                    type="monotone" 
                    dataKey="position_value" 
                    stackId="1"
                    stroke="#f39c12" 
                    fill="#f39c12" 
                    name="Position"
                  />
                </AreaChart>
              </ResponsiveContainer>
            </div>

            {/* Recent Trades */}
            <div className="trades-section">
              <h3>Recent Trades</h3>
              <div className="trades-table">
                <table>
                  <thead>
                    <tr>
                      <th>Date</th>
                      <th>Action</th>
                      <th>Price</th>
                      <th>Quantity</th>
                      <th>Value</th>
                      <th>Commission</th>
                    </tr>
                  </thead>
                  <tbody>
                    {portfolioHistory.trades.slice(-10).reverse().map((trade, idx) => (
                      <tr key={idx}>
                        <td>{new Date(trade.date).toLocaleDateString()}</td>
                        <td>
                          <span className={`trade-action ${trade.action}`}>
                            {trade.action.toUpperCase()}
                          </span>
                        </td>
                        <td>{formatCurrency(trade.price)}</td>
                        <td>{trade.quantity.toFixed(4)}</td>
                        <td>{formatCurrency(trade.value)}</td>
                        <td>{formatCurrency(trade.commission)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        )}

        {/* Learning Tab */}
        {activeTab === 'learning' && learningStatus && (
          <div className="learning-tab">
            <h2>🤖 Continuous Learning Status</h2>
            
            {/* Model Performance Summary */}
            <div className="model-grid">
              <h3 style={{ gridColumn: '1 / -1', marginBottom: '20px', fontSize: '22px', color: '#2c3e50' }}>
                📊 All Models Performance Summary
              </h3>
              
              {learningStatus.performance_summary && learningStatus.performance_summary.length > 0 ? (
                learningStatus.performance_summary.map((model, index) => {
                  const modelType = model.model_type || 'Unknown';
                  const horizon = model.horizon || 'Unknown';
                  
                  return (
                    <div 
                      key={`${modelType}-${horizon}-${index}`}
                      style={{
                        background: 'white',
                        padding: '25px',
                        borderRadius: '12px',
                        boxShadow: '0 2px 8px rgba(0, 0, 0, 0.1)',
                        border: '1px solid #e0e0e0'
                      }}
                    >
                      <div style={{ 
                        display: 'flex', 
                        justifyContent: 'space-between', 
                        alignItems: 'center',
                        marginBottom: '20px',
                        paddingBottom: '15px',
                        borderBottom: '2px solid #f0f0f0'
                      }}>
                        <h4 style={{ 
                          margin: 0, 
                          fontSize: '20px', 
                          fontWeight: '700',
                          color: '#2c3e50'
                        }}>
                          {modelType.toUpperCase()} - {horizon.replace('_', ' ')}
                        </h4>
                        <span style={{ fontSize: '18px' }}>
                          {modelType.toLowerCase() === 'lstm' ? '🧠' : '🌲'}
                        </span>
                      </div>
                      
                      <div style={{ 
                        display: 'grid', 
                        gridTemplateColumns: 'repeat(3, 1fr)', 
                        gap: '15px'
                      }}>
                        <div className="detail-item" style={{ 
                          background: '#f8f9fa', 
                          padding: '15px', 
                          borderRadius: '8px',
                          gridColumn: 'span 1'
                        }}>
                          <span className="label" style={{ 
                            display: 'block', 
                            fontWeight: '600', 
                            color: '#666', 
                            marginBottom: '8px',
                            fontSize: '13px'
                          }}>
                            Model Type:
                          </span>
                          <span className="value" style={{ 
                            display: 'block', 
                            fontSize: '18px', 
                            fontWeight: '700', 
                            color: '#2c3e50'
                          }}>
                            {modelType.toUpperCase()}
                          </span>
                        </div>
                        
                        <div className="detail-item" style={{ 
                          background: '#f8f9fa', 
                          padding: '15px', 
                          borderRadius: '8px',
                          gridColumn: 'span 1'
                        }}>
                          <span className="label" style={{ 
                            display: 'block', 
                            fontWeight: '600', 
                            color: '#666', 
                            marginBottom: '8px',
                            fontSize: '13px'
                          }}>
                            Horizon:
                          </span>
                          <span className="value" style={{ 
                            display: 'block', 
                            fontSize: '18px', 
                            fontWeight: '700', 
                            color: '#2c3e50'
                          }}>
                            {horizon.replace('_', ' ')}
                          </span>
                        </div>
                        
                        <div className="detail-item" style={{ 
                          background: '#f8f9fa', 
                          padding: '15px', 
                          borderRadius: '8px',
                          gridColumn: 'span 1'
                        }}>
                          <span className="label" style={{ 
                            display: 'block', 
                            fontWeight: '600', 
                            color: '#666', 
                            marginBottom: '8px',
                            fontSize: '13px'
                          }}>
                            R² Score:
                          </span>
                          <span className="value" style={{ 
                            display: 'block', 
                            fontSize: '18px', 
                            fontWeight: '700', 
                            color: '#3498db'
                          }}>
                            {model.r2 !== undefined && model.r2 !== null ? model.r2.toFixed(4) : 'N/A'}
                          </span>
                        </div>
                        
                        <div className="detail-item" style={{ 
                          background: '#f8f9fa', 
                          padding: '15px', 
                          borderRadius: '8px',
                          gridColumn: 'span 1'
                        }}>
                          <span className="label" style={{ 
                            display: 'block', 
                            fontWeight: '600', 
                            color: '#666', 
                            marginBottom: '8px',
                            fontSize: '13px'
                          }}>
                            Direction Accuracy:
                          </span>
                          <span className="value" style={{ 
                            display: 'block', 
                            fontSize: '18px', 
                            fontWeight: '700', 
                            color: '#27ae60'
                          }}>
                            {model.direction_accuracy !== undefined && model.direction_accuracy !== null ? model.direction_accuracy.toFixed(1) : 'N/A'}%
                          </span>
                        </div>
                        
                        <div className="detail-item" style={{ 
                          background: '#f8f9fa', 
                          padding: '15px', 
                          borderRadius: '8px',
                          gridColumn: 'span 1'
                        }}>
                          <span className="label" style={{ 
                            display: 'block', 
                            fontWeight: '600', 
                            color: '#666', 
                            marginBottom: '8px',
                            fontSize: '13px'
                          }}>
                            Timestamp:
                          </span>
                          <span className="value" style={{ 
                            display: 'block', 
                            fontSize: '14px', 
                            fontWeight: '600', 
                            color: '#2c3e50'
                          }}>
                            {model.timestamp && model.timestamp !== null ? new Date(model.timestamp).toLocaleString() : 'N/A'}
                          </span>
                        </div>
                        
                        <div className="detail-item" style={{ 
                          background: '#f8f9fa', 
                          padding: '15px', 
                          borderRadius: '8px',
                          gridColumn: 'span 1'
                        }}>
                          <span className="label" style={{ 
                            display: 'block', 
                            fontWeight: '600', 
                            color: '#666', 
                            marginBottom: '8px',
                            fontSize: '13px'
                          }}>
                            Trigger Reason:
                          </span>
                          <span className="value" style={{ 
                            display: 'block', 
                            fontSize: '14px', 
                            fontWeight: '600', 
                            color: '#e74c3c'
                          }}>
                            {model.trigger_reason && model.trigger_reason !== 'N/A' ? model.trigger_reason : 'N/A'}
                          </span>
                        </div>
                      </div>
                    </div>
                  );
                })
              ) : (
                <div style={{ gridColumn: '1 / -1', textAlign: 'center', padding: '40px' }}>
                  <p style={{ fontSize: '18px', color: '#666' }}>No model performance data available</p>
                </div>
              )}
            </div>

            {/* Last Training Session */}
            {learningStatus.last_training && (
              <div className="last-training-card" style={{ marginTop: '30px' }}>
                <h3 style={{ fontSize: '22px', marginBottom: '20px' }}>🔄 Most Recent Training Session</h3>
                <div className="training-details" style={{ 
                  display: 'grid', 
                  gridTemplateColumns: 'repeat(auto-fit, minmax(250px, 1fr))', 
                  gap: '15px',
                  background: '#f8f9fa',
                  padding: '25px',
                  borderRadius: '12px'
                }}>
                  <div className="detail-item" style={{ background: 'white', padding: '15px', borderRadius: '8px' }}>
                    <span className="label" style={{ display: 'block', fontWeight: '600', color: '#666', marginBottom: '5px' }}>
                      Model Type:
                    </span>
                    <span className="value" style={{ display: 'block', fontSize: '20px', fontWeight: '700', color: '#2c3e50' }}>
                      {learningStatus.last_training.model_type?.toUpperCase()}
                    </span>
                  </div>
                  <div className="detail-item" style={{ background: 'white', padding: '15px', borderRadius: '8px' }}>
                    <span className="label" style={{ display: 'block', fontWeight: '600', color: '#666', marginBottom: '5px' }}>
                      Horizon:
                    </span>
                    <span className="value" style={{ display: 'block', fontSize: '20px', fontWeight: '700', color: '#2c3e50' }}>
                      {learningStatus.last_training.horizon}
                    </span>
                  </div>
                  <div className="detail-item" style={{ background: 'white', padding: '15px', borderRadius: '8px' }}>
                    <span className="label" style={{ display: 'block', fontWeight: '600', color: '#666', marginBottom: '5px' }}>
                      R² Score:
                    </span>
                    <span className="value" style={{ display: 'block', fontSize: '20px', fontWeight: '700', color: '#3498db' }}>
                      {learningStatus.last_training.r2?.toFixed(4)}
                    </span>
                  </div>
                  <div className="detail-item" style={{ background: 'white', padding: '15px', borderRadius: '8px' }}>
                    <span className="label" style={{ display: 'block', fontWeight: '600', color: '#666', marginBottom: '5px' }}>
                      Direction Accuracy:
                    </span>
                    <span className="value" style={{ display: 'block', fontSize: '20px', fontWeight: '700', color: '#27ae60' }}>
                      {learningStatus.last_training.direction_accuracy?.toFixed(1)}%
                    </span>
                  </div>
                  <div className="detail-item" style={{ background: 'white', padding: '15px', borderRadius: '8px' }}>
                    <span className="label" style={{ display: 'block', fontWeight: '600', color: '#666', marginBottom: '5px' }}>
                      Timestamp:
                    </span>
                    <span className="value" style={{ display: 'block', fontSize: '16px', fontWeight: '600', color: '#2c3e50' }}>
                      {new Date(learningStatus.last_training.timestamp).toLocaleString()}
                    </span>
                  </div>
                  <div className="detail-item" style={{ background: 'white', padding: '15px', borderRadius: '8px' }}>
                    <span className="label" style={{ display: 'block', fontWeight: '600', color: '#666', marginBottom: '5px' }}>
                      Trigger Reason:
                    </span>
                    <span className="value" style={{ display: 'block', fontSize: '16px', fontWeight: '600', color: '#e74c3c' }}>
                      {learningStatus.last_training.trigger_reason}
                    </span>
                  </div>
                </div>
              </div>
            )}

            <button 
              className="action-btn primary" 
              onClick={handleRetrain}
              style={{ 
                marginTop: '30px',
                padding: '15px 30px',
                fontSize: '18px',
                fontWeight: '700'
              }}
            >
              🔄 Trigger Retraining for All Models
            </button>
          </div>
        )}

        {/* Predictions Tab */}
        {activeTab === 'predictions' && predictions && (
          <div className="predictions-tab">
            <h2>🔮 Model Predictions</h2>
            
            <div className="current-price-card">
              <h3>Current Price</h3>
              <div className="price-large">{formatCurrency(predictions.current_price)}</div>
              <div className="price-timestamp">{new Date(predictions.timestamp).toLocaleString()}</div>
            </div>

            <div className="predictions-grid">
              {/* LSTM Predictions */}
              <div className="model-predictions">
                <h3>🧠 LSTM Predictions</h3>
                {Object.entries(predictions.predictions.lstm).map(([horizon, pred]) => (
                  <div key={horizon} className="prediction-card">
                    <div className="pred-header">
                      <span className="horizon">{horizon.replace('_', ' ')}</span>
                      <span className={`direction ${pred.price > predictions.current_price ? 'up' : 'down'}`}>
                        {pred.price > predictions.current_price ? '📈 UP' : '📉 DOWN'}
                      </span>
                    </div>
                    <div className="pred-price">{formatCurrency(pred.price)}</div>
                    <div className="pred-change">
                      {formatPercent(((pred.price - predictions.current_price) / predictions.current_price) * 100)}
                    </div>
                    <div className="pred-metrics">
                      <div>Confidence (R²): {(pred.confidence * 100).toFixed(1)}%</div>
                      <div>Direction Acc: {pred.direction_accuracy.toFixed(1)}%</div>
                    </div>
                  </div>
                ))}
              </div>

              {/* RF Predictions */}
              <div className="model-predictions">
                <h3>🌲 Random Forest Predictions</h3>
                {Object.entries(predictions.predictions.rf).map(([horizon, pred]) => (
                  <div key={horizon} className="prediction-card">
                    <div className="pred-header">
                      <span className="horizon">{horizon.replace('_', ' ')}</span>
                      <span className={`direction ${pred.price > predictions.current_price ? 'up' : 'down'}`}>
                        {pred.price > predictions.current_price ? '📈 UP' : '📉 DOWN'}
                      </span>
                    </div>
                    <div className="pred-price">{formatCurrency(pred.price)}</div>
                    <div className="pred-change">
                      {formatPercent(((pred.price - predictions.current_price) / predictions.current_price) * 100)}
                    </div>
                    <div className="pred-metrics">
                      <div>Confidence (R²): {(pred.confidence * 100).toFixed(1)}%</div>
                      <div>Direction Acc: {pred.direction_accuracy.toFixed(1)}%</div>
                    </div>
                  </div>
                ))}
              </div>
            </div>
          </div>
        )}

        {/* Backtest Tab */}
        {activeTab === 'backtest' && (
          <div className="backtest-tab">
            <h2>🔬 Run Backtest</h2>
            
            <div className="backtest-form">
              <div className="form-grid">
                <div className="form-group">
                  <label>Model Type</label>
                  <select id="modelType" className="form-control">
                    <option value="lstm">LSTM</option>
                    <option value="rf">Random Forest</option>
                    <option value="ensemble">Ensemble</option>
                  </select>
                </div>
                
                <div className="form-group">
                  <label>Strategy</label>
                  <select id="strategy" className="form-control">
                    <option value="directional">Directional</option>
                    <option value="threshold">Threshold</option>
                  </select>
                </div>
                
                <div className="form-group">
                  <label>Initial Capital</label>
                  <input 
                    type="number" 
                    id="capital" 
                    className="form-control" 
                    defaultValue="10000" 
                    step="1000"
                  />
                </div>
              </div>
              
              <button 
                className="action-btn primary large" 
                onClick={() => handleBacktest({
                  modelType: document.getElementById('modelType').value,
                  strategy: document.getElementById('strategy').value,
                  capital: parseFloat(document.getElementById('capital').value)
                })}
                disabled={backtesting}
              >
                {backtesting ? '⏳ Running...' : '🚀 Run Backtest'}
              </button>
              
              <div className="backtest-info">
                <h4>📝 Backtest Information</h4>
                <ul>
                  <li><strong>Directional Strategy:</strong> Buy if predicted return &gt; 0.5%, Sell if &lt; -0.5%</li>
                  <li><strong>Threshold Strategy:</strong> Only trade with high confidence (top 30%)</li>
                  <li><strong>Commission:</strong> 0.1% per trade</li>
                  <li><strong>Risk:</strong> 2% of portfolio per trade</li>
                </ul>
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  );
};

export default PortfolioDashboard;


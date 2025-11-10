import React, { useState, useEffect } from 'react';
import axios from 'axios';
import CandlestickChart from './CandlestickChart';
import TradingInterface from './TradingInterface';
import './Dashboard.css';

const API_BASE_URL = 'http://127.0.0.1:5000';

const BasicDashboard = () => {
  const [models, setModels] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const [activeTab, setActiveTab] = useState('overview');

  useEffect(() => {
    fetchAllData();
  }, []);

  const fetchAllData = async () => {
    try {
      setLoading(true);
      setError(null);

      // Fetch models info with symbol parameter
      const modelsRes = await axios.get(`${API_BASE_URL}/api/models?symbol=BTC_USD`);
      setModels(modelsRes.data.data);
      
    } catch (err) {
      setError('Failed to fetch data from API. Please ensure the backend is running.');
      console.error('API Error:', err);
    } finally {
      setLoading(false);
    }
  };

  if (loading) {
    return (
      <div className="dashboard">
        <div className="loading">
          <div className="spinner"></div>
          <p>Loading financial prediction dashboard...</p>
        </div>
      </div>
    );
  }

  if (error) {
    return (
      <div className="dashboard">
        <div className="error">
          <h2>Connection Error</h2>
          <p>{error}</p>
          <button onClick={fetchAllData} className="retry-button">
            Retry Connection
          </button>
        </div>
      </div>
    );
  }

  return (
    <div className="dashboard">
      <header className="dashboard-header">
        <h1>Financial Prediction Dashboard</h1>
        <p>LSTM vs Random Forest Model Comparison - Bitcoin Price Forecasting</p>
        <div className="status-indicators">
          <div className="status-item">
            <span className="status-dot success"></span>
            <span>Backend Connected</span>
          </div>
          <div className="status-item">
            <span className="status-dot success"></span>
            <span>Models Loaded ({models?.total_models || 0})</span>
          </div>
        </div>
      </header>

      <nav style={{ 
        display: 'flex', 
        justifyContent: 'center', 
        gap: '1rem', 
        padding: '0 2rem', 
        marginBottom: '2rem' 
      }}>
        <button 
          onClick={() => setActiveTab('overview')}
          style={{
            padding: '1rem 2rem',
            border: 'none',
            background: activeTab === 'overview' ? '#3498db' : 'rgba(255, 255, 255, 0.9)',
            color: activeTab === 'overview' ? 'white' : '#2c3e50',
            borderRadius: '25px',
            cursor: 'pointer',
            fontWeight: '600',
            transition: 'all 0.3s ease'
          }}
        >
          📊 Overview
        </button>
        <button 
          onClick={() => setActiveTab('charts')}
          style={{
            padding: '1rem 2rem',
            border: 'none',
            background: activeTab === 'charts' ? '#3498db' : 'rgba(255, 255, 255, 0.9)',
            color: activeTab === 'charts' ? 'white' : '#2c3e50',
            borderRadius: '25px',
            cursor: 'pointer',
            fontWeight: '600',
            transition: 'all 0.3s ease'
          }}
        >
          📈 Price Charts & Forecasts
        </button>
        <button 
          onClick={() => setActiveTab('trading')}
          style={{
            padding: '1rem 2rem',
            border: 'none',
            background: activeTab === 'trading' ? '#3498db' : 'rgba(255, 255, 255, 0.9)',
            color: activeTab === 'trading' ? 'white' : '#2c3e50',
            borderRadius: '25px',
            cursor: 'pointer',
            fontWeight: '600',
            transition: 'all 0.3s ease'
          }}
        >
          🏪 Trading Interface
        </button>
      </nav>

      <main className="dashboard-content">
        {activeTab === 'overview' && (
          <div className="overview-section">
            <div className="summary-cards">
              <div className="summary-card">
                <h3>Model Status</h3>
                <div className="card-content">
                  {models?.models?.map(model => (
                    <p key={model.id}>
                      <strong>{model.name}:</strong> 
                      <span className="status success">{model.status}</span>
                    </p>
                  ))}
                </div>
              </div>

              <div className="summary-card">
                <h3>Performance Summary</h3>
                <div className="card-content">
                  {models?.models?.filter(m => m.performance).slice(0, 6).map(model => (
                    <p key={model.id}>
                      <strong>{model.name}:</strong> R² = {model.performance?.r2?.toFixed(3) || 'N/A'} | Dir Acc = {model.performance?.direction_accuracy?.toFixed(1) || 'N/A'}%
                    </p>
                  ))}
                </div>
              </div>
            </div>

            {models && (
              <div className="api-test">
                <h3>API Connection Test - Success!</h3>
                <pre style={{ background: '#f5f5f5', padding: '15px', borderRadius: '5px', overflow: 'auto' }}>
                  {JSON.stringify(models, null, 2)}
                </pre>
              </div>
            )}
          </div>
        )}

        {activeTab === 'charts' && (
          <CandlestickChart />
        )}

        {activeTab === 'trading' && (
          <TradingInterface />
        )}
      </main>

      <footer className="dashboard-footer">
        <p>Financial Prediction System | Connected Successfully | {new Date().toLocaleString()}</p>
      </footer>
    </div>
  );
};

export default BasicDashboard;
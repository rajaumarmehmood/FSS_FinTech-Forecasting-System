import React, { useState, useEffect } from 'react';
import axios from 'axios';
import ModelComparison from './ModelComparison';
import DataVisualization from './DataVisualization';
import FeatureImportance from './FeatureImportance';
import PredictionForm from './PredictionForm';
import ConnectionTest from './ConnectionTest';
import './Dashboard.css';

const API_BASE_URL = 'http://127.0.0.1:5000';

const Dashboard = () => {
  const [data, setData] = useState(null);
  const [models, setModels] = useState(null);
  const [comparison, setComparison] = useState(null);
  const [featureImportance, setFeatureImportance] = useState(null);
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

      // Fetch all data concurrently
      const [dataRes, modelsRes, comparisonRes, featureRes] = await Promise.all([
        axios.get(`${API_BASE_URL}/api/data/overview`),
        axios.get(`${API_BASE_URL}/api/models`),
        axios.get(`${API_BASE_URL}/api/compare`),
        axios.get(`${API_BASE_URL}/api/features`)
      ]);

      setData(dataRes.data);
      setModels(modelsRes.data);
      setComparison(comparisonRes.data);
      setFeatureImportance(featureRes.data);
    } catch (err) {
      setError('Failed to fetch data from API. Please ensure the backend is running.');
      console.error('API Error:', err);
    } finally {
      setLoading(false);
    }
  };

  const TabButton = ({ id, label, isActive, onClick }) => (
    <button
      className={`tab-button ${isActive ? 'active' : ''}`}
      onClick={() => onClick(id)}
    >
      {label}
    </button>
  );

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
            <span>Models Loaded</span>
          </div>
          <div className="status-item">
            <span className="status-dot success"></span>
            <span>Data Ready ({data?.records_count || 0} records)</span>
          </div>
        </div>
      </header>

      <nav className="dashboard-nav">
        <TabButton
          id="overview"
          label="Overview"
          isActive={activeTab === 'overview'}
          onClick={setActiveTab}
        />
        <TabButton
          id="comparison"
          label="Model Comparison"
          isActive={activeTab === 'comparison'}
          onClick={setActiveTab}
        />
        <TabButton
          id="data"
          label="Data Visualization"
          isActive={activeTab === 'data'}
          onClick={setActiveTab}
        />
        <TabButton
          id="features"
          label="Feature Importance"
          isActive={activeTab === 'features'}
          onClick={setActiveTab}
        />
        <TabButton
          id="test"
          label="Connection Test"
          isActive={activeTab === 'test'}
          onClick={setActiveTab}
        />
        <TabButton
          id="predict"
          label="Make Prediction"
          isActive={activeTab === 'predict'}
          onClick={setActiveTab}
        />
      </nav>

      <main className="dashboard-content">
        {activeTab === 'overview' && (
          <div className="overview-section">
            <div className="summary-cards">
              <div className="summary-card">
                <h3>Dataset Summary</h3>
                <div className="card-content">
                  <p><strong>Records:</strong> {data?.records_count || 0}</p>
                  <p><strong>Features:</strong> {data?.features_count || 0}</p>
                  <p><strong>Date Range:</strong> {data?.date_range || 'N/A'}</p>
                  <p><strong>Asset:</strong> {data?.asset || 'BTC_USD'}</p>
                </div>
              </div>

              <div className="summary-card">
                <h3>Model Status</h3>
                <div className="card-content">
                  <p><strong>Random Forest:</strong> 
                    <span className={`status ${models?.random_forest?.status === 'loaded' ? 'success' : 'error'}`}>
                      {models?.random_forest?.status || 'Unknown'}
                    </span>
                  </p>
                  <p><strong>LSTM:</strong> 
                    <span className={`status ${models?.lstm?.status === 'loaded' ? 'success' : 'error'}`}>
                      {models?.lstm?.status || 'Unknown'}
                    </span>
                  </p>
                </div>
              </div>

              {comparison && (
                <div className="summary-card">
                  <h3>Best Performance</h3>
                  <div className="card-content">
                    <p><strong>1-Day Forecast:</strong> {comparison.best_models?.['1_day'] || 'N/A'}</p>
                    <p><strong>3-Day Forecast:</strong> {comparison.best_models?.['3_day'] || 'N/A'}</p>
                    <p><strong>7-Day Forecast:</strong> {comparison.best_models?.['7_day'] || 'N/A'}</p>
                  </div>
                </div>
              )}
            </div>

            {comparison && (
              <div className="quick-comparison">
                <h3>Quick Model Comparison</h3>
                <ModelComparison data={comparison} compact={true} />
              </div>
            )}
          </div>
        )}

        {activeTab === 'comparison' && comparison && (
          <ModelComparison data={comparison} />
        )}

        {activeTab === 'data' && data && (
          <DataVisualization data={data} />
        )}

        {activeTab === 'features' && featureImportance && (
          <FeatureImportance data={featureImportance} />
        )}

        {activeTab === 'predict' && (
          <PredictionForm 
            apiBaseUrl={API_BASE_URL}
            features={data?.feature_names || []}
          />
        )}

        {activeTab === 'test' && (
          <ConnectionTest />
        )}
      </main>

      <footer className="dashboard-footer">
        <p>Financial Prediction System | LSTM vs Random Forest | Last Updated: {new Date().toLocaleString()}</p>
      </footer>
    </div>
  );
};

export default Dashboard;
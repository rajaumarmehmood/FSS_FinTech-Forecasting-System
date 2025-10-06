import React, { useState } from 'react';
import axios from 'axios';

const PredictionForm = ({ apiBaseUrl, features }) => {
  const [formData, setFormData] = useState({});
  const [prediction, setPrediction] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [usePreset, setUsePreset] = useState(true);

  // Preset values for quick testing
  const presetValues = {
    'Close': 45000,
    'High': 45500,
    'Low': 44500,
    'Open': 44800,
    'Volume': 1000000,
    'SMA_5': 44900,
    'SMA_10': 44700,
    'SMA_20': 44200,
    'EMA_12': 44850,
    'EMA_26': 44400,
    'RSI': 55,
    'MACD': 100,
    'sentiment_score': 0.1
  };

  const handleInputChange = (feature, value) => {
    setFormData(prev => ({
      ...prev,
      [feature]: parseFloat(value) || 0
    }));
  };

  const handlePresetToggle = () => {
    setUsePreset(!usePreset);
    if (!usePreset) {
      // Apply preset values
      const newFormData = {};
      features.forEach(feature => {
        // Try to match feature with preset, otherwise use 0
        const matchedPreset = Object.keys(presetValues).find(preset => 
          feature.toLowerCase().includes(preset.toLowerCase())
        );
        newFormData[feature] = matchedPreset ? presetValues[matchedPreset] : 0;
      });
      setFormData(newFormData);
    } else {
      // Clear form
      setFormData({});
    }
  };

  const handleSubmit = async (e) => {
    e.preventDefault();
    setLoading(true);
    setError(null);
    setPrediction(null);

    try {
      // Ensure all features have values
      const completeFormData = {};
      features.forEach(feature => {
        completeFormData[feature] = formData[feature] || 0;
      });

      const response = await axios.post(`${apiBaseUrl}/api/predict`, {
        features: completeFormData
      });

      setPrediction(response.data);
    } catch (err) {
      setError(err.response?.data?.error || 'Failed to make prediction. Please check your input values.');
      console.error('Prediction Error:', err);
    } finally {
      setLoading(false);
    }
  };

  const handleQuickPredict = async () => {
    setLoading(true);
    setError(null);
    setPrediction(null);

    try {
      // Use latest data point for prediction
      const response = await axios.post(`${apiBaseUrl}/api/predict`, {
        use_latest: true
      });

      setPrediction(response.data);
    } catch (err) {
      setError(err.response?.data?.error || 'Failed to make quick prediction.');
      console.error('Quick Prediction Error:', err);
    } finally {
      setLoading(false);
    }
  };

  const renderFeatureInput = (feature) => {
    const value = formData[feature] || '';
    const isImportant = feature.toLowerCase().includes('close') || 
                       feature.toLowerCase().includes('sma') || 
                       feature.toLowerCase().includes('ema');

    return (
      <div key={feature} className={`feature-input ${isImportant ? 'important' : ''}`}>
        <label htmlFor={feature}>
          {feature}
          {isImportant && <span className="important-indicator">★</span>}
        </label>
        <input
          type="number"
          id={feature}
          value={value}
          onChange={(e) => handleInputChange(feature, e.target.value)}
          step="any"
          placeholder="0.0"
        />
      </div>
    );
  };

  return (
    <div className="prediction-form">
      <div className="form-header">
        <h2>Make Predictions</h2>
        <p>Input feature values to generate price forecasts for 1-day, 3-day, and 7-day horizons</p>
      </div>

      <div className="form-controls">
        <button 
          type="button" 
          className="quick-predict-btn"
          onClick={handleQuickPredict}
          disabled={loading}
        >
          {loading ? 'Predicting...' : 'Quick Predict (Use Latest Data)'}
        </button>

        <div className="preset-toggle">
          <label>
            <input
              type="checkbox"
              checked={usePreset}
              onChange={handlePresetToggle}
            />
            Use Preset Values
          </label>
        </div>
      </div>

      <form onSubmit={handleSubmit} className="prediction-inputs">
        <div className="inputs-grid">
          {features.map(renderFeatureInput)}
        </div>

        <div className="form-actions">
          <button 
            type="submit" 
            className="predict-btn"
            disabled={loading || features.length === 0}
          >
            {loading ? 'Making Prediction...' : 'Predict'}
          </button>
          
          <button 
            type="button" 
            className="clear-btn"
            onClick={() => setFormData({})}
          >
            Clear All
          </button>
        </div>
      </form>

      {error && (
        <div className="prediction-error">
          <h3>Prediction Error</h3>
          <p>{error}</p>
          <div className="error-details">
            <p><strong>Note:</strong> The prediction endpoint may have feature mismatches. This is a known issue and doesn't affect the model comparison functionality.</p>
          </div>
        </div>
      )}

      {prediction && (
        <div className="prediction-results">
          <h3>Prediction Results</h3>
          
          {prediction.random_forest && (
            <div className="model-predictions">
              <h4>Random Forest Predictions</h4>
              <div className="predictions-grid">
                {Object.entries(prediction.random_forest).map(([horizon, value]) => (
                  <div key={horizon} className="prediction-card rf">
                    <h5>{horizon.replace('_', '-')} Forecast</h5>
                    <p className="prediction-value">${value.toFixed(2)}</p>
                  </div>
                ))}
              </div>
            </div>
          )}

          {prediction.lstm && (
            <div className="model-predictions">
              <h4>LSTM Predictions</h4>
              <div className="predictions-grid">
                {Object.entries(prediction.lstm).map(([horizon, value]) => (
                  <div key={horizon} className="prediction-card lstm">
                    <h5>{horizon.replace('_', '-')} Forecast</h5>
                    <p className="prediction-value">${value.toFixed(2)}</p>
                  </div>
                ))}
              </div>
            </div>
          )}

          {prediction.input_summary && (
            <div className="input-summary">
              <h4>Input Summary</h4>
              <p>Used {prediction.input_summary.features_count} features for prediction</p>
              {prediction.input_summary.key_values && (
                <div className="key-values">
                  <strong>Key Input Values:</strong>
                  <ul>
                    {Object.entries(prediction.input_summary.key_values).map(([key, value]) => (
                      <li key={key}>{key}: {value}</li>
                    ))}
                  </ul>
                </div>
              )}
            </div>
          )}
        </div>
      )}

      <div className="prediction-help">
        <h3>How to Use</h3>
        <ul>
          <li><strong>Quick Predict:</strong> Uses the latest data point from the dataset for instant predictions</li>
          <li><strong>Custom Input:</strong> Enter your own feature values for customized predictions</li>
          <li><strong>Preset Values:</strong> Toggle to fill in realistic example values</li>
          <li><strong>Important Features:</strong> Features marked with ★ have higher impact on predictions</li>
        </ul>
        
        <div className="feature-tips">
          <h4>Feature Tips:</h4>
          <ul>
            <li><strong>Close/High/Low/Open:</strong> Price values in USD (e.g., 45000)</li>
            <li><strong>Volume:</strong> Trading volume (e.g., 1000000)</li>
            <li><strong>SMA/EMA:</strong> Moving averages, usually close to current price</li>
            <li><strong>RSI:</strong> Range 0-100, typically 30-70</li>
            <li><strong>Sentiment:</strong> Range -1 to 1, where positive is bullish</li>
          </ul>
        </div>
      </div>
    </div>
  );
};

export default PredictionForm;
import React, { useState } from 'react';
import { LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer, ScatterChart, Scatter } from 'recharts';

const DataVisualization = ({ data }) => {
  const [selectedFeature, setSelectedFeature] = useState('Close');
  
  if (!data || !data.sample_data) {
    return <div className="no-data">No data available for visualization</div>;
  }

  // Transform sample data for visualization
  const chartData = data.sample_data.map((row, index) => ({
    index: index + 1,
    date: row.Date || `Day ${index + 1}`,
    ...row
  }));

  const features = data.feature_names || Object.keys(data.sample_data[0] || {}).filter(key => key !== 'Date');
  const priceFeatures = features.filter(f => f.includes('Close') || f.includes('High') || f.includes('Low') || f.includes('Open'));
  const technicalFeatures = features.filter(f => f.includes('SMA') || f.includes('EMA') || f.includes('RSI') || f.includes('MACD'));

  return (
    <div className="data-visualization">
      <div className="viz-header">
        <h2>Data Visualization</h2>
        <p>Explore the financial dataset and feature patterns</p>
      </div>

      <div className="viz-controls">
        <div className="feature-selector">
          <label htmlFor="feature-select">Select Feature to Highlight:</label>
          <select 
            id="feature-select"
            value={selectedFeature} 
            onChange={(e) => setSelectedFeature(e.target.value)}
          >
            <optgroup label="Price Features">
              {priceFeatures.map(feature => (
                <option key={feature} value={feature}>{feature}</option>
              ))}
            </optgroup>
            <optgroup label="Technical Indicators">
              {technicalFeatures.map(feature => (
                <option key={feature} value={feature}>{feature}</option>
              ))}
            </optgroup>
            <optgroup label="All Features">
              {features.map(feature => (
                <option key={feature} value={feature}>{feature}</option>
              ))}
            </optgroup>
          </select>
        </div>
      </div>

      <div className="viz-grid">
        <div className="viz-card">
          <h3>Price Evolution</h3>
          <ResponsiveContainer width="100%" height={300}>
            <LineChart data={chartData}>
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis 
                dataKey="index" 
                label={{ value: 'Time Index', position: 'insideBottom', offset: -5 }}
              />
              <YAxis />
              <Tooltip 
                labelFormatter={(value) => `Data Point: ${value}`}
                formatter={(value, name) => [
                  typeof value === 'number' ? value.toFixed(2) : value, 
                  name
                ]}
              />
              <Legend />
              {priceFeatures.slice(0, 4).map((feature, index) => (
                <Line 
                  key={feature}
                  type="monotone" 
                  dataKey={feature} 
                  stroke={['#2196F3', '#FF9800', '#4CAF50', '#F44336'][index]}
                  strokeWidth={feature === selectedFeature ? 3 : 1}
                  dot={false}
                />
              ))}
            </LineChart>
          </ResponsiveContainer>
        </div>

        <div className="viz-card">
          <h3>Selected Feature: {selectedFeature}</h3>
          <ResponsiveContainer width="100%" height={300}>
            <LineChart data={chartData}>
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis 
                dataKey="index"
                label={{ value: 'Time Index', position: 'insideBottom', offset: -5 }}
              />
              <YAxis />
              <Tooltip 
                formatter={(value) => [
                  typeof value === 'number' ? value.toFixed(4) : value, 
                  selectedFeature
                ]}
              />
              <Line 
                type="monotone" 
                dataKey={selectedFeature} 
                stroke="#2196F3" 
                strokeWidth={2}
                dot={false}
              />
            </LineChart>
          </ResponsiveContainer>
        </div>

        <div className="viz-card">
          <h3>Technical Indicators</h3>
          <ResponsiveContainer width="100%" height={300}>
            <LineChart data={chartData}>
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis dataKey="index" />
              <YAxis />
              <Tooltip />
              <Legend />
              {technicalFeatures.slice(0, 3).map((feature, index) => (
                <Line 
                  key={feature}
                  type="monotone" 
                  dataKey={feature} 
                  stroke={['#9C27B0', '#00BCD4', '#FF5722'][index]}
                  strokeWidth={1}
                  dot={false}
                />
              ))}
            </LineChart>
          </ResponsiveContainer>
        </div>

        <div className="viz-card">
          <h3>Feature Correlation Example</h3>
          <ResponsiveContainer width="100%" height={300}>
            <ScatterChart data={chartData}>
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis 
                dataKey="Close" 
                name="Close Price"
                label={{ value: 'Close Price', position: 'insideBottom', offset: -5 }}
              />
              <YAxis 
                dataKey={selectedFeature} 
                name={selectedFeature}
                label={{ value: selectedFeature, angle: -90, position: 'insideLeft' }}
              />
              <Tooltip 
                cursor={{ strokeDasharray: '3 3' }}
                formatter={(value, name) => [
                  typeof value === 'number' ? value.toFixed(4) : value,
                  name
                ]}
              />
              <Scatter name={`Close vs ${selectedFeature}`} dataKey={selectedFeature} fill="#2196F3" />
            </ScatterChart>
          </ResponsiveContainer>
        </div>
      </div>

      <div className="data-summary">
        <h3>Dataset Summary</h3>
        <div className="summary-grid">
          <div className="summary-item">
            <label>Total Records:</label>
            <span>{data.records_count}</span>
          </div>
          <div className="summary-item">
            <label>Total Features:</label>
            <span>{data.features_count}</span>
          </div>
          <div className="summary-item">
            <label>Date Range:</label>
            <span>{data.date_range}</span>
          </div>
          <div className="summary-item">
            <label>Asset:</label>
            <span>{data.asset}</span>
          </div>
        </div>

        <div className="feature-list">
          <h4>Available Features ({features.length}):</h4>
          <div className="feature-tags">
            {features.map(feature => (
              <span 
                key={feature} 
                className={`feature-tag ${feature === selectedFeature ? 'selected' : ''}`}
                onClick={() => setSelectedFeature(feature)}
              >
                {feature}
              </span>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
};

export default DataVisualization;
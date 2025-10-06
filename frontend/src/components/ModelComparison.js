import React from 'react';
import { LineChart, Line, BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer } from 'recharts';

const ModelComparison = ({ data, compact = false }) => {
  if (!data || !data.metrics) {
    return <div className="no-data">No comparison data available</div>;
  }

  // Transform metrics data for visualization
  const metricsData = Object.entries(data.metrics).map(([horizon, models]) => ({
    horizon: horizon.replace('_', '-'),
    RF_R2: models.random_forest?.r2_score || 0,
    RF_MAE: models.random_forest?.mae || 0,
    RF_RMSE: models.random_forest?.rmse || 0,
    LSTM_R2: models.lstm?.r2_score || 0,
    LSTM_MAE: models.lstm?.mae || 0,
    LSTM_RMSE: models.lstm?.rmse || 0,
  }));

  const r2Data = metricsData.map(item => ({
    horizon: item.horizon,
    'Random Forest': item.RF_R2,
    'LSTM': item.LSTM_R2,
  }));

  const errorData = metricsData.map(item => ({
    horizon: item.horizon,
    'RF MAE': item.RF_MAE,
    'RF RMSE': item.RF_RMSE,
    'LSTM MAE': item.LSTM_MAE,
    'LSTM RMSE': item.LSTM_RMSE,
  }));

  if (compact) {
    return (
      <div className="model-comparison compact">
        <ResponsiveContainer width="100%" height={200}>
          <BarChart data={r2Data}>
            <CartesianGrid strokeDasharray="3 3" />
            <XAxis dataKey="horizon" />
            <YAxis />
            <Tooltip />
            <Legend />
            <Bar dataKey="Random Forest" fill="#2196F3" />
            <Bar dataKey="LSTM" fill="#FF9800" />
          </BarChart>
        </ResponsiveContainer>
      </div>
    );
  }

  return (
    <div className="model-comparison">
      <div className="comparison-header">
        <h2>Model Performance Comparison</h2>
        <p>Comparing Random Forest and LSTM models across different forecast horizons</p>
      </div>

      <div className="metrics-grid">
        <div className="metric-card">
          <h3>R² Score (Higher is Better)</h3>
          <ResponsiveContainer width="100%" height={300}>
            <BarChart data={r2Data}>
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis dataKey="horizon" />
              <YAxis domain={[-1, 1]} />
              <Tooltip 
                formatter={(value, name) => [value.toFixed(4), name]}
              />
              <Legend />
              <Bar dataKey="Random Forest" fill="#2196F3" />
              <Bar dataKey="LSTM" fill="#FF9800" />
            </BarChart>
          </ResponsiveContainer>
        </div>

        <div className="metric-card">
          <h3>Error Metrics (Lower is Better)</h3>
          <ResponsiveContainer width="100%" height={300}>
            <LineChart data={errorData}>
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis dataKey="horizon" />
              <YAxis />
              <Tooltip 
                formatter={(value, name) => [value.toFixed(2), name]}
              />
              <Legend />
              <Line type="monotone" dataKey="RF MAE" stroke="#2196F3" strokeDasharray="5 5" />
              <Line type="monotone" dataKey="RF RMSE" stroke="#2196F3" />
              <Line type="monotone" dataKey="LSTM MAE" stroke="#FF9800" strokeDasharray="5 5" />
              <Line type="monotone" dataKey="LSTM RMSE" stroke="#FF9800" />
            </LineChart>
          </ResponsiveContainer>
        </div>
      </div>

      <div className="detailed-metrics">
        <h3>Detailed Performance Metrics</h3>
        <div className="metrics-table">
          <table>
            <thead>
              <tr>
                <th>Horizon</th>
                <th>Model</th>
                <th>R² Score</th>
                <th>MAE</th>
                <th>RMSE</th>
                <th>Training Time</th>
              </tr>
            </thead>
            <tbody>
              {Object.entries(data.metrics).map(([horizon, models]) => (
                <>
                  <tr key={`${horizon}-rf`} className="rf-row">
                    <td rowSpan={2}>{horizon.replace('_', '-')}</td>
                    <td><strong>Random Forest</strong></td>
                    <td className={models.random_forest?.r2_score > 0.3 ? 'good' : 'poor'}>
                      {models.random_forest?.r2_score?.toFixed(4) || 'N/A'}
                    </td>
                    <td>{models.random_forest?.mae?.toFixed(2) || 'N/A'}</td>
                    <td>{models.random_forest?.rmse?.toFixed(2) || 'N/A'}</td>
                    <td>{models.random_forest?.training_time?.toFixed(2) || 'N/A'}s</td>
                  </tr>
                  <tr key={`${horizon}-lstm`} className="lstm-row">
                    <td><strong>LSTM</strong></td>
                    <td className={models.lstm?.r2_score > 0.3 ? 'good' : 'poor'}>
                      {models.lstm?.r2_score?.toFixed(4) || 'N/A'}
                    </td>
                    <td>{models.lstm?.mae?.toFixed(2) || 'N/A'}</td>
                    <td>{models.lstm?.rmse?.toFixed(2) || 'N/A'}</td>
                    <td>{models.lstm?.training_time?.toFixed(2) || 'N/A'}s</td>
                  </tr>
                </>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {data.best_models && (
        <div className="winners-summary">
          <h3>Best Performing Models</h3>
          <div className="winners-grid">
            {Object.entries(data.best_models).map(([horizon, winner]) => (
              <div key={horizon} className={`winner-card ${winner.toLowerCase().replace(' ', '-')}`}>
                <h4>{horizon.replace('_', '-')} Forecast</h4>
                <p className="winner-name">{winner}</p>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
};

export default ModelComparison;
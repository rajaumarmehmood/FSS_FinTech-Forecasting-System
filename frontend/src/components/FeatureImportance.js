import React from 'react';
import { BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer } from 'recharts';

const FeatureImportance = ({ data }) => {
  if (!data || !data.random_forest) {
    return <div className="no-data">No feature importance data available</div>;
  }

  // Transform feature importance data for visualization
  const transformImportanceData = (importanceObj, horizon) => {
    return Object.entries(importanceObj)
      .map(([feature, importance]) => ({
        feature,
        importance: parseFloat(importance),
        horizon
      }))
      .sort((a, b) => b.importance - a.importance)
      .slice(0, 15); // Top 15 features
  };

  const horizons = Object.keys(data.random_forest);
  
  return (
    <div className="feature-importance">
      <div className="importance-header">
        <h2>Feature Importance Analysis</h2>
        <p>Understanding which features contribute most to model predictions</p>
      </div>

      <div className="importance-grid">
        {horizons.map(horizon => {
          const importanceData = transformImportanceData(data.random_forest[horizon], horizon);
          
          return (
            <div key={horizon} className="importance-card">
              <h3>{horizon.replace('_', '-')} Forecast - Top Features</h3>
              <ResponsiveContainer width="100%" height={400}>
                <BarChart 
                  data={importanceData}
                  layout="horizontal"
                  margin={{ top: 20, right: 30, left: 100, bottom: 5 }}
                >
                  <CartesianGrid strokeDasharray="3 3" />
                  <XAxis type="number" domain={[0, 'dataMax']} />
                  <YAxis 
                    type="category" 
                    dataKey="feature" 
                    width={100}
                    tick={{ fontSize: 10 }}
                  />
                  <Tooltip 
                    formatter={(value) => [value.toFixed(4), 'Importance']}
                    labelFormatter={(label) => `Feature: ${label}`}
                  />
                  <Bar dataKey="importance" fill="#2196F3" />
                </BarChart>
              </ResponsiveContainer>
            </div>
          );
        })}
      </div>

      <div className="importance-analysis">
        <h3>Feature Importance Analysis</h3>
        
        <div className="analysis-grid">
          {horizons.map(horizon => {
            const importanceData = transformImportanceData(data.random_forest[horizon], horizon);
            const topFeatures = importanceData.slice(0, 5);
            const totalImportance = importanceData.reduce((sum, item) => sum + item.importance, 0);
            
            return (
              <div key={horizon} className="analysis-card">
                <h4>{horizon.replace('_', '-')} Forecast</h4>
                
                <div className="top-features">
                  <h5>Top 5 Most Important Features:</h5>
                  <ol>
                    {topFeatures.map((item, index) => (
                      <li key={item.feature}>
                        <span className="feature-name">{item.feature}</span>
                        <span className="importance-value">
                          {(item.importance / totalImportance * 100).toFixed(2)}%
                        </span>
                      </li>
                    ))}
                  </ol>
                </div>

                <div className="importance-insights">
                  <h5>Insights:</h5>
                  <ul>
                    <li>
                      <strong>Primary Driver:</strong> {topFeatures[0]?.feature || 'N/A'} 
                      ({((topFeatures[0]?.importance / totalImportance * 100) || 0).toFixed(1)}%)
                    </li>
                    <li>
                      <strong>Top 3 Contribution:</strong> 
                      {((topFeatures.slice(0, 3).reduce((sum, item) => sum + item.importance, 0) / totalImportance * 100) || 0).toFixed(1)}%
                    </li>
                    <li>
                      <strong>Feature Diversity:</strong> 
                      {topFeatures.filter(f => f.feature.includes('Close')).length > 0 && ' Price-based, '}
                      {topFeatures.filter(f => f.feature.includes('SMA') || f.feature.includes('EMA')).length > 0 && ' Moving Averages, '}
                      {topFeatures.filter(f => f.feature.includes('sentiment')).length > 0 && ' Sentiment, '}
                      {topFeatures.filter(f => f.feature.includes('Volume')).length > 0 && ' Volume'}
                    </li>
                  </ul>
                </div>
              </div>
            );
          })}
        </div>
      </div>

      <div className="feature-categories">
        <h3>Feature Categories Analysis</h3>
        <div className="categories-grid">
          {horizons.map(horizon => {
            const importanceData = transformImportanceData(data.random_forest[horizon], horizon);
            
            // Categorize features
            const categories = {
              'Price-based': importanceData.filter(f => 
                f.feature.includes('Close') || f.feature.includes('High') || 
                f.feature.includes('Low') || f.feature.includes('Open')
              ),
              'Technical Indicators': importanceData.filter(f => 
                f.feature.includes('SMA') || f.feature.includes('EMA') || 
                f.feature.includes('RSI') || f.feature.includes('MACD') ||
                f.feature.includes('BB') || f.feature.includes('Stoch')
              ),
              'Volume-based': importanceData.filter(f => 
                f.feature.includes('Volume') || f.feature.includes('volume')
              ),
              'Sentiment': importanceData.filter(f => 
                f.feature.includes('sentiment') || f.feature.includes('Sentiment')
              ),
              'Time-based': importanceData.filter(f => 
                f.feature.includes('dayofweek') || f.feature.includes('month') ||
                f.feature.includes('quarter') || f.feature.includes('year')
              )
            };

            const categoryImportance = Object.entries(categories).map(([category, features]) => ({
              category,
              totalImportance: features.reduce((sum, f) => sum + f.importance, 0),
              featureCount: features.length
            })).sort((a, b) => b.totalImportance - a.totalImportance);

            return (
              <div key={horizon} className="category-card">
                <h4>{horizon.replace('_', '-')} - Feature Categories</h4>
                <div className="category-bars">
                  {categoryImportance.map(cat => (
                    <div key={cat.category} className="category-bar">
                      <span className="category-label">{cat.category}</span>
                      <div className="bar-container">
                        <div 
                          className="bar-fill" 
                          style={{ 
                            width: `${(cat.totalImportance / categoryImportance[0]?.totalImportance * 100) || 0}%` 
                          }}
                        ></div>
                      </div>
                      <span className="category-value">
                        {cat.totalImportance.toFixed(3)} ({cat.featureCount} features)
                      </span>
                    </div>
                  ))}
                </div>
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );
};

export default FeatureImportance;
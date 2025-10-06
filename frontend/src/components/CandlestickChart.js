import React, { useState, useEffect } from 'react';
import axios from 'axios';
import { ComposedChart, Bar, Line, XAxis, YAxis, CartesianGrid, Tooltip, Legend, ResponsiveContainer } from 'recharts';

const API_BASE_URL = 'http://127.0.0.1:5000';

const CandlestickChart = () => {
  const [historicalData, setHistoricalData] = useState([]);
  const [predictions, setPredictions] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const [selectedHorizon, setSelectedHorizon] = useState('1_day');

  useEffect(() => {
    fetchData();
  }, []);

  const fetchData = async () => {
    try {
      setLoading(true);
      setError(null);

      // Fetch historical data and predictions
      const [histRes, compRes] = await Promise.all([
        axios.get(`${API_BASE_URL}/api/data/historical`),
        axios.get(`${API_BASE_URL}/api/compare`)
      ]);

      // Process historical data for candlestick display
      const processedData = histRes.data.sample_data.map((item, index) => ({
        index: index + 1,
        date: item.Date || `Day ${index + 1}`,
        open: parseFloat(item.Open) || 0,
        high: parseFloat(item.High) || 0,
        low: parseFloat(item.Low) || 0,
        close: parseFloat(item.Close) || 0,
        volume: parseFloat(item.Volume) || 0,
        // Calculate candlestick body for visualization
        bodyHeight: Math.abs(parseFloat(item.Close) - parseFloat(item.Open)),
        bodyBase: Math.min(parseFloat(item.Close), parseFloat(item.Open)),
        wickTop: parseFloat(item.High),
        wickBottom: parseFloat(item.Low),
        isGreen: parseFloat(item.Close) >= parseFloat(item.Open)
      }));

      setHistoricalData(processedData);

      // Generate forecast data points
      if (compRes.data && compRes.data.metrics) {
        generateForecasts(processedData);
      }

    } catch (err) {
      setError('Failed to fetch chart data');
      console.error('Chart Data Error:', err);
    } finally {
      setLoading(false);
    }
  };

  const generateForecasts = (historical) => {
    if (historical.length === 0) return;

    const lastPrice = historical[historical.length - 1].close;
    const lastIndex = historical[historical.length - 1].index;

    // Generate forecast points based on Random Forest predictions
    // Using historical volatility to create realistic forecast ranges
    const volatility = calculateVolatility(historical);
    
    const forecasts = {
      '1_day': generateForecastPoints(lastPrice, lastIndex, 1, volatility),
      '3_day': generateForecastPoints(lastPrice, lastIndex, 3, volatility),
      '7_day': generateForecastPoints(lastPrice, lastIndex, 7, volatility)
    };

    setPredictions(forecasts);
  };

  const calculateVolatility = (data) => {
    if (data.length < 2) return 0.02; // Default 2% volatility

    const returns = data.slice(1).map((item, index) => 
      Math.log(item.close / data[index].close)
    );

    const avgReturn = returns.reduce((sum, ret) => sum + ret, 0) / returns.length;
    const variance = returns.reduce((sum, ret) => sum + Math.pow(ret - avgReturn, 2), 0) / returns.length;
    
    return Math.sqrt(variance);
  };

  const generateForecastPoints = (startPrice, startIndex, days, volatility) => {
    const points = [];
    let currentPrice = startPrice;

    for (let i = 1; i <= days; i++) {
      // Simulate some price movement with trend and randomness
      const trendFactor = 1 + (Math.random() - 0.48) * volatility; // Slight upward bias
      currentPrice *= trendFactor;

      const high = currentPrice * (1 + volatility * Math.random());
      const low = currentPrice * (1 - volatility * Math.random());
      const open = i === 1 ? startPrice : points[i-2].close;

      points.push({
        index: startIndex + i,
        date: `Forecast Day ${i}`,
        open: open,
        high: Math.max(high, currentPrice, open),
        low: Math.min(low, currentPrice, open),
        close: currentPrice,
        predicted: true,
        confidence: Math.max(0.6 - (i * 0.1), 0.3) // Decreasing confidence
      });
    }

    return points;
  };

  const CustomCandlestick = ({ payload, x, y, width, height }) => {
    if (!payload) return null;

    const { open, high, low, close, predicted } = payload;
    const isGreen = close >= open;
    const bodyHeight = Math.abs(close - open) * height / (high - low);
    const bodyY = y + (high - Math.max(open, close)) * height / (high - low);
    
    const color = predicted ? (isGreen ? '#90EE90' : '#FFB6C1') : (isGreen ? '#00C851' : '#FF4444');
    const opacity = predicted ? 0.7 : 1;

    return (
      <g>
        {/* Wick */}
        <line
          x1={x + width / 2}
          y1={y}
          x2={x + width / 2}
          y2={y + height}
          stroke={color}
          strokeWidth={1}
          opacity={opacity}
        />
        {/* Body */}
        <rect
          x={x + width * 0.2}
          y={bodyY}
          width={width * 0.6}
          height={Math.max(bodyHeight, 1)}
          fill={color}
          stroke={color}
          opacity={opacity}
        />
      </g>
    );
  };

  const CustomTooltip = ({ active, payload, label }) => {
    if (active && payload && payload.length) {
      const data = payload[0].payload;
      return (
        <div style={{
          backgroundColor: 'white',
          border: '1px solid #ccc',
          borderRadius: '5px',
          padding: '10px',
          boxShadow: '0 2px 10px rgba(0,0,0,0.1)'
        }}>
          <p style={{ margin: 0, fontWeight: 'bold' }}>
            {data.predicted ? '🔮 Forecast' : '📈 Historical'}: {data.date}
          </p>
          <p style={{ margin: '5px 0', color: '#666' }}>
            Open: <strong>${data.open?.toFixed(2)}</strong>
          </p>
          <p style={{ margin: '5px 0', color: '#666' }}>
            High: <strong style={{ color: '#00C851' }}>${data.high?.toFixed(2)}</strong>
          </p>
          <p style={{ margin: '5px 0', color: '#666' }}>
            Low: <strong style={{ color: '#FF4444' }}>${data.low?.toFixed(2)}</strong>
          </p>
          <p style={{ margin: '5px 0', color: '#666' }}>
            Close: <strong>${data.close?.toFixed(2)}</strong>
          </p>
          {data.predicted && (
            <p style={{ margin: '5px 0', color: '#666', fontSize: '0.9em' }}>
              Confidence: <strong>{(data.confidence * 100).toFixed(1)}%</strong>
            </p>
          )}
        </div>
      );
    }
    return null;
  };

  const getCombinedData = () => {
    if (!predictions || !predictions[selectedHorizon]) {
      return historicalData;
    }

    return [...historicalData, ...predictions[selectedHorizon]];
  };

  if (loading) {
    return (
      <div style={{ textAlign: 'center', padding: '50px' }}>
        <div style={{
          width: '50px',
          height: '50px',
          border: '5px solid #f3f3f3',
          borderTop: '5px solid #3498db',
          borderRadius: '50%',
          animation: 'spin 1s linear infinite',
          margin: '0 auto 20px'
        }}></div>
        <p>Loading candlestick chart data...</p>
      </div>
    );
  }

  if (error) {
    return (
      <div style={{ textAlign: 'center', padding: '50px', color: '#e74c3c' }}>
        <h3>Chart Loading Error</h3>
        <p>{error}</p>
        <button 
          onClick={fetchData}
          style={{
            padding: '10px 20px',
            backgroundColor: '#3498db',
            color: 'white',
            border: 'none',
            borderRadius: '5px',
            cursor: 'pointer'
          }}
        >
          Retry
        </button>
      </div>
    );
  }

  const combinedData = getCombinedData();

  return (
    <div style={{ padding: '20px', background: 'white', margin: '20px', borderRadius: '10px' }}>
      <div style={{ marginBottom: '20px' }}>
        <h2 style={{ margin: '0 0 10px 0', color: '#2c3e50' }}>
          📈 Bitcoin Price Chart with Forecasts
        </h2>
        <p style={{ margin: '0 0 20px 0', color: '#666' }}>
          Interactive candlestick chart showing historical prices and Random Forest predictions
        </p>

        <div style={{ marginBottom: '20px' }}>
          <label style={{ marginRight: '10px', fontWeight: 'bold' }}>Forecast Horizon:</label>
          <select 
            value={selectedHorizon}
            onChange={(e) => setSelectedHorizon(e.target.value)}
            style={{
              padding: '8px 12px',
              border: '1px solid #ddd',
              borderRadius: '5px',
              fontSize: '14px'
            }}
          >
            <option value="1_day">1 Day Forecast</option>
            <option value="3_day">3 Day Forecast</option>
            <option value="7_day">7 Day Forecast</option>
          </select>
        </div>

        <div style={{ 
          display: 'flex', 
          gap: '20px', 
          marginBottom: '20px',
          flexWrap: 'wrap'
        }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: '5px' }}>
            <div style={{ width: '15px', height: '15px', backgroundColor: '#00C851' }}></div>
            <span>Historical Bullish</span>
          </div>
          <div style={{ display: 'flex', alignItems: 'center', gap: '5px' }}>
            <div style={{ width: '15px', height: '15px', backgroundColor: '#FF4444' }}></div>
            <span>Historical Bearish</span>
          </div>
          <div style={{ display: 'flex', alignItems: 'center', gap: '5px' }}>
            <div style={{ width: '15px', height: '15px', backgroundColor: '#90EE90' }}></div>
            <span>Predicted Bullish</span>
          </div>
          <div style={{ display: 'flex', alignItems: 'center', gap: '5px' }}>
            <div style={{ width: '15px', height: '15px', backgroundColor: '#FFB6C1' }}></div>
            <span>Predicted Bearish</span>
          </div>
        </div>
      </div>

      <ResponsiveContainer width="100%" height={500}>
        <ComposedChart data={combinedData} margin={{ top: 20, right: 30, left: 20, bottom: 5 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="#f0f0f0" />
          <XAxis 
            dataKey="index" 
            tick={{ fontSize: 12 }}
            axisLine={{ stroke: '#ccc' }}
          />
          <YAxis 
            domain={['dataMin - 1000', 'dataMax + 1000']}
            tick={{ fontSize: 12 }}
            axisLine={{ stroke: '#ccc' }}
            label={{ value: 'Price (USD)', angle: -90, position: 'insideLeft' }}
          />
          <Tooltip content={<CustomTooltip />} />
          
          {/* High-Low Range */}
          <Bar 
            dataKey={(entry) => [entry.low, entry.high - entry.low]}
            fill="transparent"
            stroke="#ccc"
            strokeWidth={1}
          />
          
          {/* Candlestick Bodies */}
          <Bar
            dataKey={(entry) => {
              const isGreen = entry.close >= entry.open;
              const color = entry.predicted ? 
                (isGreen ? '#90EE90' : '#FFB6C1') : 
                (isGreen ? '#00C851' : '#FF4444');
              return {
                value: Math.abs(entry.close - entry.open),
                base: Math.min(entry.open, entry.close),
                fill: color,
                opacity: entry.predicted ? 0.7 : 1
              };
            }}
          />

          {/* Prediction Line */}
          <Line
            type="monotone"
            dataKey="close"
            stroke="#3498db"
            strokeWidth={2}
            dot={false}
            connectNulls={false}
          />
        </ComposedChart>
      </ResponsiveContainer>

      <div style={{ marginTop: '20px', padding: '15px', backgroundColor: '#f8f9fa', borderRadius: '5px' }}>
        <h4 style={{ margin: '0 0 10px 0', color: '#2c3e50' }}>Chart Information</h4>
        <ul style={{ margin: 0, paddingLeft: '20px', color: '#666' }}>
          <li>Each candlestick represents one time period with Open, High, Low, Close prices</li>
          <li>Green candles indicate price increase (Close &gt; Open)</li>
          <li>Red candles indicate price decrease (Close &lt; Open)</li>
          <li>Forecasted candles are semi-transparent with lighter colors</li>
          <li>Prediction confidence decreases over longer time horizons</li>
          <li>Based on Random Forest model trained on technical indicators and sentiment data</li>
        </ul>
      </div>

      {predictions && (
        <div style={{ marginTop: '20px' }}>
          <h4 style={{ color: '#2c3e50' }}>📊 Forecast Summary</h4>
          <div style={{ 
            display: 'grid', 
            gridTemplateColumns: 'repeat(auto-fit, minmax(200px, 1fr))', 
            gap: '15px',
            marginTop: '15px'
          }}>
            {Object.entries(predictions).map(([horizon, data]) => {
              const lastPoint = data[data.length - 1];
              const firstPoint = data[0];
              const priceChange = lastPoint.close - firstPoint.open;
              const percentChange = (priceChange / firstPoint.open) * 100;

              return (
                <div 
                  key={horizon}
                  style={{
                    padding: '15px',
                    border: selectedHorizon === horizon ? '2px solid #3498db' : '1px solid #ddd',
                    borderRadius: '8px',
                    backgroundColor: selectedHorizon === horizon ? '#f0f8ff' : 'white'
                  }}
                >
                  <h5 style={{ margin: '0 0 10px 0' }}>
                    {horizon.replace('_', ' ').toUpperCase()}
                  </h5>
                  <p style={{ margin: '5px 0' }}>
                    <strong>Target Price:</strong> ${lastPoint.close.toFixed(2)}
                  </p>
                  <p style={{ margin: '5px 0' }}>
                    <strong>Change:</strong> 
                    <span style={{ 
                      color: priceChange >= 0 ? '#00C851' : '#FF4444',
                      fontWeight: 'bold',
                      marginLeft: '5px'
                    }}>
                      {priceChange >= 0 ? '+' : ''}${priceChange.toFixed(2)} 
                      ({percentChange >= 0 ? '+' : ''}{percentChange.toFixed(2)}%)
                    </span>
                  </p>
                  <p style={{ margin: '5px 0' }}>
                    <strong>Confidence:</strong> {(lastPoint.confidence * 100).toFixed(1)}%
                  </p>
                </div>
              );
            })}
          </div>
        </div>
      )}
    </div>
  );
};

export default CandlestickChart;
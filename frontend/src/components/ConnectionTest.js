import React, { useState } from 'react';
import axios from 'axios';

const ConnectionTest = () => {
  const [response, setResponse] = useState(null);
  const [error, setError] = useState(null);
  const [loading, setLoading] = useState(false);

  const testConnection = async () => {
    setLoading(true);
    setError(null);
    setResponse(null);

    try {
      const result = await axios.get('http://127.0.0.1:5000/api/models');
      setResponse(result.data);
      console.log('API Response:', result.data);
    } catch (err) {
      setError(err.message);
      console.error('API Error:', err);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div style={{ padding: '20px', background: 'white', margin: '20px', borderRadius: '10px' }}>
      <h2>API Connection Test</h2>
      <button onClick={testConnection} disabled={loading}>
        {loading ? 'Testing...' : 'Test API Connection'}
      </button>
      
      {error && (
        <div style={{ color: 'red', marginTop: '10px' }}>
          <strong>Error:</strong> {error}
        </div>
      )}
      
      {response && (
        <div style={{ marginTop: '10px' }}>
          <strong>Success!</strong> Got {response.total_models} models:
          <pre style={{ background: '#f5f5f5', padding: '10px', marginTop: '10px' }}>
            {JSON.stringify(response, null, 2)}
          </pre>
        </div>
      )}
    </div>
  );
};

export default ConnectionTest;
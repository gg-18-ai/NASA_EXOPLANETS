import React, { useState, useEffect } from 'react';

const API_BASE_URL = "http://127.0.0.1:8000";

// Animated background component
const SpaceBackground = () => {
  return (
    <div className="space-background">
      <div className="stars"></div>
      <div className="stars2"></div>
      <div className="stars3"></div>
      <div className="orbital-ring"></div>
      <div className="neural-network">
        <div className="neural-node"></div>
        <div className="neural-node"></div>
        <div className="neural-node"></div>
        <div className="neural-node"></div>
        <div className="neural-node"></div>
        <div className="neural-node"></div>
      </div>
    </div>
  );
};

// Feature importance chart with space theme
const FeatureImportanceChart = ({ data }) => {
  if (!data || data.length === 0) {
    return null;
  }

  const maxImportance = Math.max(...data.map(item => item.importance));

  return (
    <div className="glass-panel">
      <div className="panel-header">
        <div className="circuit-line"></div>
        <h2>Neural Network Analysis</h2>
        <div className="circuit-line"></div>
      </div>
      <div className="importance-chart">
        {data.map((item, index) => (
          <div key={item.feature} className="importance-bar-item" style={{ animationDelay: `${index * 0.1}s` }}>
            <div className="importance-bar-label" title={item.feature}>
              {item.feature}
            </div>
            <div className="importance-bar">
              <div
                className="importance-bar-fill"
                style={{ 
                  width: `${(item.importance / maxImportance) * 100}%`,
                  background: `linear-gradient(90deg, #00d4ff, #0099cc)`
                }}
              >
                <span className="importance-value">{item.importance.toFixed(4)}</span>
              </div>
            </div>
          </div>
        ))}
      </div>
    </div>
  );
};


function App() {
  const [featureNames, setFeatureNames] = useState([]);
  const [predictValues, setPredictValues] = useState({});
  const [prediction, setPrediction] = useState(null);
  const [importanceData, setImportanceData] = useState([]); // New state
  const [isLoading, setIsLoading] = useState(true);
  const [error, setError] = useState(null);
  
  useEffect(() => {
    const fetchInitialData = async () => {
      setIsLoading(true);
      setError(null);
      try {
        // Fetch model details and feature importance concurrently
        const [detailsRes, importanceRes] = await Promise.all([
          fetch(`${API_BASE_URL}/model_details`),
          fetch(`${API_BASE_URL}/feature_importance`)
        ]);

        if (!detailsRes.ok) {
          const errorData = await detailsRes.json();
          throw new Error(errorData.detail || "Could not load model details.");
        }
        if (!importanceRes.ok) {
          const errorData = await importanceRes.json();
          throw new Error(errorData.detail || "Could not load feature importance.");
        }

        const detailsData = await detailsRes.json();
        const importanceData = await importanceRes.json();

        setFeatureNames(detailsData.feature_names);
        setPredictValues(detailsData.feature_names.reduce((acc, name) => ({ ...acc, [name]: '' }), {}));
        setImportanceData(importanceData.importances);

      } catch (err) {
        setError(err.message);
      } finally {
        setIsLoading(false);
      }
    };
    fetchInitialData();
  }, []);

  const handlePredict = async () => {
    const features = featureNames.map(name => parseFloat(predictValues[name]));
    if (features.some(isNaN)) {
        setError("Please fill in all feature fields with valid numbers.");
        return;
    }
    
    setIsLoading(true);
    setError(null);

    try {
      const response = await fetch(`${API_BASE_URL}/predict`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ features }),
      });
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || "An error occurred during prediction.");
      setPrediction(data);
    } catch (err) {
      setError(err.message);
    } finally {
      setIsLoading(false);
    }
  };

  return (
    <div className="orbit-ai-app">
      <SpaceBackground />
      
      <div className="mission-control">
        <header className="mission-header">
          <div className="logo-section">
            <div className="orbit-logo">
              <div className="satellite"></div>
              <div className="orbit-path"></div>
            </div>
            <div className="header-text">
              <h1>ORBIT AI</h1>
              <p className="mission-tagline">Space Hackathon • AI Exploration Mission</p>
              <div className="status-indicators">
                <div className="status-dot active"></div>
                <span>Mission Control Online</span>
              </div>
            </div>
          </div>
        </header>
        
        {error && (
          <div className="alert-panel error">
            <div className="alert-icon">⚠</div>
            <div className="alert-message">{error}</div>
          </div>
        )}

        <div className="glass-panel main-panel">
          <div className="panel-header">
            <div className="circuit-line"></div>
            <h2>Exoplanet Discovery Protocol</h2>
            <div className="circuit-line"></div>
          </div>
          
          <div className="panel-content">
            {isLoading && (
              <div className="loading-sequence">
                <div className="loading-spinner"></div>
                <div className="loading-text">Initializing Neural Networks...</div>
                <div className="loading-dots">
                  <span></span>
                  <span></span>
                  <span></span>
                </div>
              </div>
            )}
            
            {!isLoading && !error && (
              <>
                <div className="input-grid">
                  {featureNames.map((name, index) => (
                    <div className="input-field" key={name} style={{ animationDelay: `${index * 0.1}s` }}>
                      <label className="field-label">
                        <span className="field-icon">📡</span>
                        {name}
                      </label>
                      <input
                        type="text"
                        className="space-input"
                        value={predictValues[name] || ''}
                        onChange={(e) => setPredictValues({ ...predictValues, [name]: e.target.value })}
                        placeholder={`Enter ${name} value`}
                      />
                    </div>
                  ))}
                </div>
                
                <button 
                  className="launch-button" 
                  onClick={handlePredict} 
                  disabled={isLoading}
                >
                  <div className="button-glow"></div>
                  <span className="button-text">
                    {isLoading ? 'Processing...' : 'Launch Analysis'}
                  </span>
                  <div className="button-icon">🚀</div>
                </button>
                
                {prediction && (
                  <div className="prediction-display">
                    <div className="prediction-header">
                      <div className="circuit-line"></div>
                      <h3>Mission Results</h3>
                      <div className="circuit-line"></div>
                    </div>
                    <div className={`prediction-result ${prediction.prediction_label === 1 ? 'exoplanet-detected' : 'no-exoplanet'}`}>
                      <div className="result-icon">
                        {prediction.prediction_label === 1 ? '🪐' : '⭐'}
                      </div>
                      <div className="result-text">
                        <div className="result-label">{prediction.prediction}</div>
                        <div className="confidence-meter">
                          <div className="confidence-label">Confidence Level</div>
                          <div className="confidence-bar">
                            <div 
                              className="confidence-fill"
                              style={{ width: `${prediction.confidence * 100}%` }}
                            ></div>
                            <span className="confidence-value">{(prediction.confidence * 100).toFixed(1)}%</span>
                          </div>
                        </div>
                      </div>
                    </div>
                  </div>
                )}
              </>
            )}
          </div>
        </div>

        {!isLoading && !error && <FeatureImportanceChart data={importanceData} />}
      </div>
    </div>
  );
}

export default App;

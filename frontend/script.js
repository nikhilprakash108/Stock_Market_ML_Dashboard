const API_BASE_URL = "http://127.0.0.1:5000";

// Tab management
function showTab(tabName) {
    // Hide all tab contents
    document.querySelectorAll('.tab-content').forEach(tab => {
        tab.classList.remove('active');
    });
    
    // Remove active class from all tab buttons
    document.querySelectorAll('.tab-btn').forEach(btn => {
        btn.classList.remove('active');
    });
    
    // Show selected tab
    document.getElementById(tabName + '-tab').classList.add('active');
    
    // Add active class to clicked button
    event.target.classList.add('active');
}

// UI state management
function showLoading(show = true) {
    const loading = document.getElementById("loading");
    if (show) {
        loading.classList.remove("hidden");
    } else {
        loading.classList.add("hidden");
    }
}

function updateStatus(message, isError = false) {
    const status = document.getElementById("status");
    status.innerText = message;
    status.className = isError ? "status error" : "status success";
}

function updateChartStatus(chartType, status, isError = false) {
    const statusElement = document.getElementById(`${chartType}Status`);
    if (statusElement) {
        statusElement.innerText = status;
        statusElement.className = isError ? "chart-status error" : "chart-status success";
    }
}

function disableButtons(disabled = true) {
    const buttons = document.querySelectorAll("button");
    buttons.forEach(btn => btn.disabled = disabled);
}

// Enhanced health check function
async function checkHealth() {
    try {
        showLoading(true);
        updateStatus("Checking backend health...");
        
        const response = await fetch(`${API_BASE_URL}/health`);
        const data = await response.json();
        
        if (response.ok) {
            const datasetStatus = data.dataset_available ? "✅ Available" : "❌ Missing";
            updateStatus(`Backend healthy! Dataset: ${datasetStatus}`);
            
            // Update system stats
            if (data.dataset_info && data.dataset_info.rows) {
                const statsDiv = document.getElementById('systemStats');
                statsDiv.innerHTML = `
                    <div class="stat-item">
                        <span class="stat-label">Dataset:</span>
                        <span class="stat-value">${data.dataset_info.rows} rows, ${data.dataset_info.columns} features</span>
                    </div>
                    <div class="stat-item">
                        <span class="stat-label">Date Range:</span>
                        <span class="stat-value">${data.dataset_info.date_range.start} to ${data.dataset_info.date_range.end}</span>
                    </div>
                `;
            }
        } else {
            updateStatus(`Health check failed: ${data.error || 'Unknown error'}`, true);
        }
    } catch (error) {
        updateStatus(`Cannot connect to backend: ${error.message}`, true);
    } finally {
        showLoading(false);
    }
}

// Visualization function
async function visualize() {
    try {
        disableButtons(true);
        showLoading(true);
        updateStatus("Generating machine learning visualizations...");
        
        // Reset chart statuses
        ['regression', 'classification', 'clustering', 'ensemble'].forEach(type => {
            updateChartStatus(type, "Generating...");
        });
        
        const response = await fetch(`${API_BASE_URL}/visualize`);
        const data = await response.json();
        
        if (response.ok && data.status === "success") {
            updateStatus(data.message || "All visualizations generated successfully!");
            
            // Update images with timestamp to force reload
            const timestamp = new Date().getTime();
            const charts = [
                { id: "regressionImg", file: "regression.png", type: "regression" },
                { id: "classificationImg", file: "classification.png", type: "classification" },
                { id: "clusteringImg", file: "clustering.png", type: "clustering" },
                { id: "ensembleImg", file: "ensemble.png", type: "ensemble" }
            ];
            
            charts.forEach(chart => {
                const img = document.getElementById(chart.id);
                img.src = `${API_BASE_URL}/static/${chart.file}?${timestamp}`;
                img.onload = () => updateChartStatus(chart.type, "Generated");
                img.onerror = () => updateChartStatus(chart.type, "Failed to load", true);
            });
            
            // Update individual statuses if available
            if (data.results) {
                Object.entries(data.results).forEach(([type, status]) => {
                    const isSuccess = status === "success";
                    updateChartStatus(type, isSuccess ? "Generated" : status, !isSuccess);
                });
            }
            
        } else {
            const errorMsg = data.error || data.message || "Failed to generate visualizations";
            updateStatus(errorMsg, true);
            
            if (data.results) {
                Object.entries(data.results).forEach(([type, status]) => {
                    updateChartStatus(type, status, status !== "success");
                });
            }
        }
        
    } catch (error) {
        updateStatus(`Error: ${error.message}`, true);
        ['regression', 'classification', 'clustering', 'ensemble'].forEach(type => {
            updateChartStatus(type, "Error", true);
        });
    } finally {
        disableButtons(false);
        showLoading(false);
    }
}

// Model comparison function
async function compareModels() {
    try {
        disableButtons(true);
        showLoading(true);
        updateStatus("Running comprehensive model comparison...");
        updateChartStatus("comparison", "Generating...");
        
        const response = await fetch(`${API_BASE_URL}/compare_models`);
        const data = await response.json();
        
        if (response.ok && data.status === "success") {
            updateStatus("Model comparison completed successfully!");
            
            // Update comparison image
            const timestamp = new Date().getTime();
            const img = document.getElementById("comparisonImg");
            img.src = `${API_BASE_URL}/static/model_comparison.png?${timestamp}`;
            img.onload = () => {
                updateChartStatus("comparison", "Generated");
                // Switch to comparison tab
                showTab('comparison');
            };
            img.onerror = () => updateChartStatus("comparison", "Failed to load", true);
            
            // Update comparison stats (mock data - would come from backend in real implementation)
            updateComparisonStats();
            
        } else {
            const errorMsg = data.error || data.message || "Model comparison failed";
            updateStatus(errorMsg, true);
            updateChartStatus("comparison", "Failed", true);
        }
        
    } catch (error) {
        updateStatus(`Model comparison error: ${error.message}`, true);
        updateChartStatus("comparison", "Error", true);
    } finally {
        disableButtons(false);
        showLoading(false);
    }
}

function updateComparisonStats() {
    // This would ideally come from the backend, but for now we'll use example data
    document.getElementById('bestAccuracy').textContent = 'Random Forest (0.67)';
    document.getElementById('bestCV').textContent = 'Gradient Boosting (0.65)';
    document.getElementById('leastOverfit').textContent = 'Logistic Regression (0.02)';
    document.getElementById('recommended').textContent = 'Gradient Boosting';
}

// Basic prediction function
async function predict() {
    try {
        const openPriceInput = document.getElementById("openPrice");
        const openPrice = parseFloat(openPriceInput.value);
        
        // Validate input
        if (isNaN(openPrice) || openPrice <= 0) {
            updateStatus("Please enter a valid positive number for the open price", true);
            openPriceInput.focus();
            return;
        }
        
        disableButtons(true);
        showLoading(true);
        updateStatus("Making price prediction...");
        
        const response = await fetch(`${API_BASE_URL}/predict`, {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({ open: openPrice })
        });
        
        const data = await response.json();
        
        if (response.ok) {
            const predictionElement = document.getElementById("prediction");
            const changeIndicator = data.direction || (data.price_change >= 0 ? "📈" : "📉");
            
            predictionElement.innerHTML = `
                <div class="prediction-success">
                    <h4>🎯 Prediction Result</h4>
                    <div class="prediction-main">
                        <strong>Predicted Close Price: $${data.prediction}</strong>
                        <span class="direction ${data.price_change >= 0 ? 'up' : 'down'}">${changeIndicator}</span>
                    </div>
                    <div class="prediction-details">
                        <p><strong>Open Price:</strong> $${data.open_price}</p>
                        <p><strong>Price Change:</strong> $${data.price_change} (${data.price_change_percent}%)</p>
                        <p><strong>Model:</strong> Linear Regression</p>
                        <p><strong>Confidence:</strong> ${data.confidence}</p>
                    </div>
                </div>
            `;
            
            updateStatus("Prediction completed successfully!");
        } else {
            const errorMsg = data.error || "Prediction failed";
            document.getElementById("prediction").innerHTML = 
                `<div class="prediction-error">Error: ${errorMsg}</div>`;
            updateStatus(errorMsg, true);
        }
        
    } catch (error) {
        document.getElementById("prediction").innerHTML = 
            `<div class="prediction-error">Error: ${error.message}</div>`;
        updateStatus(`Prediction error: ${error.message}`, true);
    } finally {
        disableButtons(false);
        showLoading(false);
    }
}

// Advanced prediction function
async function advancedPredict() {
    try {
        // Gather all input values
        const inputs = {
            open: parseFloat(document.getElementById("advOpen").value),
            high: parseFloat(document.getElementById("advHigh").value),
            low: parseFloat(document.getElementById("advLow").value),
            volume: parseFloat(document.getElementById("advVolume").value)
        };
        
        // Optional technical indicators
        const optionalInputs = {
            ma_5: document.getElementById("advMA5").value,
            ma_10: document.getElementById("advMA10").value,
            rsi: document.getElementById("advRSI").value,
            macd: document.getElementById("advMACD").value,
            bb_width: document.getElementById("advBBWidth").value
        };
        
        // Add non-empty optional inputs
        Object.entries(optionalInputs).forEach(([key, value]) => {
            if (value && !isNaN(parseFloat(value))) {
                inputs[key] = parseFloat(value);
            }
        });
        
        // Validate required inputs
        const requiredFields = ['open', 'high', 'low', 'volume'];
        for (let field of requiredFields) {
            if (isNaN(inputs[field]) || inputs[field] <= 0) {
                updateStatus(`Please enter a valid ${field} value`, true);
                document.getElementById(`adv${field.charAt(0).toUpperCase() + field.slice(1)}`).focus();
                return;
            }
        }
        
        // Validate price relationships
        if (!(inputs.low <= inputs.open && inputs.open <= inputs.high)) {
            updateStatus("Invalid price relationship. Ensure: Low ≤ Open ≤ High", true);
            return;
        }
        
        disableButtons(true);
        showLoading(true);
        updateStatus("Running advanced technical analysis...");
        
        const response = await fetch(`${API_BASE_URL}/advanced_predict`, {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify(inputs)
        });
        
        const data = await response.json();
        
        if (response.ok) {
            displayAdvancedPrediction(data);
            updateStatus("Advanced analysis completed successfully!");
        } else {
            const errorMsg = data.error || "Advanced prediction failed";
            document.getElementById("advancedPrediction").innerHTML = 
                `<div class="prediction-error">Error: ${errorMsg}</div>`;
            updateStatus(errorMsg, true);
        }
        
    } catch (error) {
        document.getElementById("advancedPrediction").innerHTML = 
            `<div class="prediction-error">Error: ${error.message}</div>`;
        updateStatus(`Advanced prediction error: ${error.message}`, true);
    } finally {
        disableButtons(false);
        showLoading(false);
    }
}

function displayAdvancedPrediction(data) {
    const resultDiv = document.getElementById("advancedPrediction");
    
    let predictionsHTML = '';
    if (data.predictions) {
        Object.entries(data.predictions).forEach(([model, result]) => {
            if (model === 'direction') {
                predictionsHTML += `
                    <div class="prediction-item direction">
                        <h5>🧭 Direction Analysis</h5>
                        <p><strong>Prediction:</strong> ${result.prediction}</p>
                        <p><strong>Confidence:</strong> ${result.confidence}</p>
                        <p><strong>Volume Signal:</strong> ${result.volume_signal}</p>
                        <p><strong>Volatility Signal:</strong> ${result.volatility_signal}</p>
                    </div>
                `;
            } else {
                predictionsHTML += `
                    <div class="prediction-item">
                        <h5>💰 ${result.method}</h5>
                        <p><strong>Predicted Price:</strong> $${result.price}</p>
                        <p><strong>Confidence:</strong> ${result.confidence}</p>
                        ${result.factors_used ? `<p><strong>Factors:</strong> ${result.factors_used.join(', ')}</p>` : ''}
                    </div>
                `;
            }
        });
    }
    
    let insightsHTML = '';
    if (data.market_insights && data.market_insights.length > 0) {
        insightsHTML = `
            <div class="insights-section">
                <h4>🔍 Market Insights</h4>
                <ul class="insights-list">
                    ${data.market_insights.map(insight => `<li>${insight}</li>`).join('')}
                </ul>
            </div>
        `;
    }
    
    let technicalHTML = '';
    if (data.technical_analysis) {
        const ta = data.technical_analysis;
        technicalHTML = `
            <div class="technical-section">
                <h4>📈 Technical Analysis Summary</h4>
                <div class="technical-grid">
                    <div class="tech-item">
                        <span class="tech-label">Volatility Level:</span>
                        <span class="tech-value ${ta.volatility_level.toLowerCase()}">${ta.volatility_level}</span>
                    </div>
                    <div class="tech-item">
                        <span class="tech-label">Volume Signal:</span>
                        <span class="tech-value">${ta.volume_signal}</span>
                    </div>
                    <div class="tech-item">
                        <span class="tech-label">Price Trend:</span>
                        <span class="tech-value ${ta.price_trend.toLowerCase()}">${ta.price_trend}</span>
                    </div>
                </div>
            </div>
        `;
    }
    
    resultDiv.innerHTML = `
        <div class="advanced-prediction-success">
            <h4>🎯 Advanced Analysis Results</h4>
            
            <div class="input-summary">
                <h5>Input Analysis</h5>
                <div class="summary-grid">
                    <div>Open: $${data.input_analysis.open}</div>
                    <div>High: $${data.input_analysis.high}</div>
                    <div>Low: $${data.input_analysis.low}</div>
                    <div>Volume: ${data.input_analysis.volume.toLocaleString()}</div>
                    <div>Volatility: ${data.input_analysis.volatility_percent}%</div>
                    <div>Price Position: ${data.input_analysis.price_position}%</div>
                </div>
            </div>
            
            <div class="predictions-grid">
                ${predictionsHTML}
            </div>
            
            ${technicalHTML}
            ${insightsHTML}
            
            <div class="disclaimer">
                <p><em>${data.disclaimer}</em></p>
            </div>
        </div>
    `;
}

// Sample data function
function fillSampleData() {
    document.getElementById("advOpen").value = "150.50";
    document.getElementById("advHigh").value = "155.25";
    document.getElementById("advLow").value = "148.75";
    document.getElementById("advVolume").value = "2500000";
    document.getElementById("advMA5").value = "152.30";
    document.getElementById("advMA10").value = "151.80";
    document.getElementById("advRSI").value = "55.5";
    document.getElementById("advMACD").value = "1.25";
    document.getElementById("advBBWidth").value = "8.40";
    
    updateStatus("Sample data filled successfully! You can now run advanced prediction.");
}

// Clear inputs function
function clearAdvancedInputs() {
    const inputs = ['advOpen', 'advHigh', 'advLow', 'advVolume', 'advMA5', 'advMA10', 'advRSI', 'advMACD', 'advBBWidth'];
    inputs.forEach(id => {
        document.getElementById(id).value = '';
    });
    document.getElementById("advancedPrediction").innerHTML = '';
    updateStatus("All inputs cleared.");
}

// Initialize the application
document.addEventListener('DOMContentLoaded', function() {
    updateStatus("Ready! Click 'Check Status' to verify backend connection.");
    
    // Add Enter key support for basic prediction
    document.getElementById("openPrice").addEventListener('keypress', function(e) {
        if (e.key === 'Enter') {
            predict();
        }
    });
    
    // Add Enter key support for advanced prediction inputs
    const advInputs = ['advOpen', 'advHigh', 'advLow', 'advVolume'];
    advInputs.forEach(id => {
        document.getElementById(id).addEventListener('keypress', function(e) {
            if (e.key === 'Enter') {
                advancedPredict();
            }
        });
    });
    
    // Auto-check health on load
    setTimeout(checkHealth, 1000);
});

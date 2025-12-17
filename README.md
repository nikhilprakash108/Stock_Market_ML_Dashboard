# 📈 Stock Market Machine Learning Dashboard

A comprehensive web-based dashboard for analyzing stock market data using various machine learning algorithms. This project demonstrates regression, classification, clustering, and ensemble methods applied to financial data.

## 🌟 Features

- **📊 Linear Regression**: Predict stock closing prices based on opening prices
- **🎯 Classification**: Analyze whether stock prices will go up or down
- **🔍 Clustering**: Discover hidden patterns in stock market data
- **🚀 Ensemble Models**: Combine multiple algorithms for improved accuracy
- **🌐 Interactive Web Interface**: User-friendly dashboard with real-time predictions
- **📱 Responsive Design**: Works on desktop and mobile devices

## 🛠️ Technologies Used

### Backend
- **Flask**: Web framework for API endpoints
- **scikit-learn**: Machine learning algorithms
- **pandas**: Data manipulation and analysis
- **matplotlib**: Data visualization
- **yfinance**: Real-time stock data fetching
- **XGBoost**: Advanced ensemble learning (optional)
- **statsmodels**: Statistical modeling

### Frontend
- **HTML5/CSS3**: Modern web interface
- **JavaScript (ES6+)**: Interactive functionality
- **Responsive CSS Grid**: Mobile-friendly layout

## 📋 Prerequisites

- Python 3.8 or higher
- pip package manager
- Modern web browser
- Internet connection (for real-time data fetching)

## 🚀 Quick Start

### Method 1: Automated Setup (Recommended)

```bash
# Clone or download the project
cd Stock_Market_App

# Run the automated setup script
python setup.py
```

The setup script will:
- ✅ Check Python version compatibility
- ✅ Install required packages
- ✅ Generate sample dataset
- ✅ Test all ML modules
- ✅ Create run scripts

### Method 2: Manual Setup

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Generate dataset
cd backend
python data_fetch.py

# 3. Start the backend server
python app.py

# 4. Open frontend/index.html in your browser
```

## 📁 Project Structure

```
Stock_Market_App/
├── backend/                 # Flask API and ML modules
│   ├── app.py              # Main Flask application
│   ├── data_fetch.py       # Stock data fetching and preprocessing
│   ├── regression_sklearn.py    # Linear regression analysis
│   ├── classification_sklearn.py # Classification analysis
│   ├── clustering_sklearn.py    # Clustering analysis
│   ├── ensemble_xgboost.py     # Ensemble models
│   ├── preprocessing.py    # Data preprocessing utilities
│   ├── regression_statsmodels.py # Statistical regression
│   ├── dataset.csv        # Stock market dataset
│   └── static/            # Generated visualization images
├── frontend/               # Web interface
│   ├── index.html         # Main dashboard page
│   ├── script.js          # JavaScript functionality
│   └── style.css          # Styling and responsive design
├── requirements.txt       # Python dependencies
├── setup.py              # Automated setup script
├── run_windows.bat       # Windows run script
├── run_unix.sh          # Linux/Mac run script
└── README.md            # This file
```

## 🎯 Usage Guide

### Starting the Application

1. **Start Backend Server:**
   ```bash
   cd backend
   python app.py
   ```
   The API will be available at `http://127.0.0.1:5000`

2. **Open Frontend:**
   - Open `frontend/index.html` in your web browser
   - Or use a local server: `python -m http.server 8000`

### Using the Dashboard

1. **Health Check**: Click "Check Status" to verify backend connectivity
2. **Generate Visualizations**: Click "Generate Visualizations" to create ML analysis charts
3. **Price Prediction**: Enter an opening price to predict the closing price
4. **View Results**: Explore the generated charts and analysis results

## 🔍 API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | API status and information |
| `/health` | GET | System health check |
| `/visualize` | GET | Generate all ML visualizations |
| `/predict` | POST | Predict stock closing price |
| `/static/<filename>` | GET | Serve static files (images) |

### Example API Usage

```javascript
// Health check
fetch('http://127.0.0.1:5000/health')

// Generate visualizations
fetch('http://127.0.0.1:5000/visualize')

// Predict closing price
fetch('http://127.0.0.1:5000/predict', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ open: 150.50 })
})
```

## 🤖 Machine Learning Models

### 1. Linear Regression
- **Purpose**: Predict closing price from opening price
- **Features**: Open price
- **Metrics**: R², RMSE, residual analysis
- **Visualization**: Scatter plot, residuals, time series

### 2. Classification
- **Purpose**: Predict if price will go up or down
- **Features**: Open, High, Low, Volume, Moving Averages
- **Metrics**: Accuracy, Precision, Recall, F1-score
- **Visualization**: Confusion matrix, feature importance

### 3. Clustering
- **Purpose**: Discover market patterns and groups
- **Algorithms**: K-means, DBSCAN
- **Features**: Price data, volume, volatility
- **Visualization**: Cluster plots, silhouette analysis

### 4. Ensemble Models
- **Purpose**: Combine multiple algorithms for better performance
- **Models**: Random Forest, Gradient Boosting, XGBoost
- **Metrics**: Cross-validation scores, feature importance
- **Visualization**: Model comparison, performance metrics

## 📊 Data Features

The system automatically generates the following features:

- **Basic OHLC**: Open, High, Low, Close prices
- **Volume**: Trading volume
- **Moving Averages**: 5-day, 10-day, 20-day MA
- **Volatility**: High-Low price difference
- **Price Changes**: Absolute and percentage changes
- **Target Variables**: Binary classification targets

## 🔧 Configuration

### Customizing Stock Symbol
Edit `backend/data_fetch.py` to change the default stock symbol:

```python
# Change from AAPL to any other symbol
fetch_and_save("TSLA", "2y")  # Tesla, 2 years of data
```

### Adjusting Model Parameters
Each ML module can be customized:

```python
# In regression_sklearn.py
model = LinearRegression()  # Add parameters as needed

# In clustering_sklearn.py
kmeans = KMeans(n_clusters=5, random_state=42)  # Change cluster count
```

## 🔍 Troubleshooting

### Common Issues

1. **Backend won't start**
   - Check if dataset.csv exists in backend folder
   - Verify all packages are installed: `pip install -r requirements.txt`
   - Check if port 5000 is already in use

2. **No visualizations appear**
   - Check browser console for errors
   - Verify backend is running and accessible
   - Check if static folder has proper permissions

3. **Data fetch fails**
   - Internet connection required for real-time data
   - Falls back to sample data automatically
   - Check yfinance package installation

4. **Import errors**
   - Ensure you're in the correct directory
   - Check Python path: `sys.path.append('backend')`
   - Verify all dependencies are installed

### Debug Mode

Enable debug mode for detailed error information:

```python
# In app.py
app.run(debug=True, host="0.0.0.0", port=5000)
```

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch: `git checkout -b new-feature`
3. Make your changes and test thoroughly
4. Commit your changes: `git commit -am 'Add new feature'`
5. Push to the branch: `git push origin new-feature`
6. Submit a pull request

### Development Guidelines

- Follow PEP 8 for Python code
- Add error handling and logging
- Include docstrings for functions
- Test all ML models before committing
- Update documentation for new features

## 📝 License

This project is open source and available under the [MIT License](https://opensource.org/licenses/MIT).

## 🙏 Acknowledgments

- **scikit-learn** for comprehensive ML algorithms
- **Flask** for the excellent web framework
- **yfinance** for easy access to stock data
- **matplotlib** for powerful visualization capabilities

## 🔮 Future Enhancements

- [ ] Real-time data streaming
- [ ] More sophisticated models (LSTM, Prophet)
- [ ] Portfolio optimization features
- [ ] Technical indicators integration
- [ ] User authentication and personalization
- [ ] Historical backtesting capabilities
- [ ] Risk analysis and metrics
- [ ] Export functionality for reports

## 📞 Support

If you encounter any issues or have questions:

1. Check the troubleshooting section above
2. Review the console logs for error messages
3. Ensure all dependencies are properly installed
4. Verify the dataset is generated correctly

---

**Happy analyzing! 📈✨**

*Built with ❤️ for learning and exploring machine learning in finance*
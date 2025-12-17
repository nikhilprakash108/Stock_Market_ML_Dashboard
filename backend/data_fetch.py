import yfinance as yf
import pandas as pd
import numpy as np
import os

def calculate_technical_indicators(df):
    """Calculate comprehensive technical indicators"""
    
    # Basic Moving Averages
    df["MA_5"] = df["Close"].rolling(5).mean()
    df["MA_10"] = df["Close"].rolling(10).mean()
    df["MA_20"] = df["Close"].rolling(20).mean()
    df["MA_50"] = df["Close"].rolling(50).mean()
    
    # Exponential Moving Averages
    df["EMA_12"] = df["Close"].ewm(span=12).mean()
    df["EMA_26"] = df["Close"].ewm(span=26).mean()
    
    # MACD (Moving Average Convergence Divergence)
    df["MACD"] = df["EMA_12"] - df["EMA_26"]
    df["MACD_Signal"] = df["MACD"].ewm(span=9).mean()
    df["MACD_Histogram"] = df["MACD"] - df["MACD_Signal"]
    
    # RSI (Relative Strength Index)
    delta = df["Close"].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
    df["RSI"] = 100 - (100 / (1 + rs))
    
    # Bollinger Bands
    bb_period = 20
    bb_std = 2
    df["BB_Middle"] = df["Close"].rolling(bb_period).mean()
    bb_rolling_std = df["Close"].rolling(bb_period).std()
    df["BB_Upper"] = df["BB_Middle"] + (bb_rolling_std * bb_std)
    df["BB_Lower"] = df["BB_Middle"] - (bb_rolling_std * bb_std)
    df["BB_Width"] = df["BB_Upper"] - df["BB_Lower"]
    df["BB_Position"] = (df["Close"] - df["BB_Lower"]) / (df["BB_Upper"] - df["BB_Lower"])
    
    # Price-based features
    df["Volatility"] = df["High"] - df["Low"]
    df["Price_Change"] = df["Close"] - df["Open"]
    df["Price_Change_Pct"] = ((df["Close"] - df["Open"]) / df["Open"]) * 100
    df["High_Low_Pct"] = ((df["High"] - df["Low"]) / df["Low"]) * 100
    df["Open_Close_Pct"] = ((df["Close"] - df["Open"]) / df["Open"]) * 100
    
    # Volume-based features
    df["Volume_MA_10"] = df["Volume"].rolling(10).mean()
    df["Volume_Ratio"] = df["Volume"] / df["Volume_MA_10"]
    df["Volume_Price_Trend"] = df["Volume"] * df["Price_Change_Pct"]
    
    # Momentum indicators
    df["Momentum_5"] = df["Close"] / df["Close"].shift(5) - 1
    df["Momentum_10"] = df["Close"] / df["Close"].shift(10) - 1
    df["Rate_of_Change"] = ((df["Close"] - df["Close"].shift(10)) / df["Close"].shift(10)) * 100
    
    # Support and Resistance levels
    df["High_20"] = df["High"].rolling(20).max()
    df["Low_20"] = df["Low"].rolling(20).min()
    df["Price_Position"] = (df["Close"] - df["Low_20"]) / (df["High_20"] - df["Low_20"])
    
    # Gap analysis
    df["Gap"] = df["Open"] - df["Close"].shift(1)
    df["Gap_Pct"] = (df["Gap"] / df["Close"].shift(1)) * 100
    
    # Average True Range (ATR)
    df["TR1"] = df["High"] - df["Low"]
    df["TR2"] = abs(df["High"] - df["Close"].shift(1))
    df["TR3"] = abs(df["Low"] - df["Close"].shift(1))
    df["True_Range"] = df[["TR1", "TR2", "TR3"]].max(axis=1)
    df["ATR"] = df["True_Range"].rolling(14).mean()
    df.drop(["TR1", "TR2", "TR3"], axis=1, inplace=True)
    
    return df

def fetch_and_save(symbol="AAPL", period="2y"):
    """Fetch stock data and save to CSV with comprehensive features"""
    try:
        print(f"🔄 Fetching {symbol} data for {period}...")
        
        # Download data
        df = yf.download(symbol, period=period, interval="1d")
        df = df.dropna()
        
        # Reset index to get Date as a column
        df.reset_index(inplace=True)
        
        # Clean column names (remove any multi-level indexing)
        if hasattr(df.columns, 'levels'):
            df.columns = df.columns.droplevel(1)
        
        # Ensure we have the basic OHLCV columns
        required_columns = ['Open', 'High', 'Low', 'Close', 'Volume']
        missing_columns = [col for col in required_columns if col not in df.columns]
        
        if missing_columns:
            print(f"❌ Missing required columns: {missing_columns}")
            return None
        
        # Calculate all technical indicators
        df = calculate_technical_indicators(df)
        
        # Create multiple target variables for different prediction tasks
        df["Target_Direction"] = (df["Close"].shift(-1) > df["Close"]).astype(int)  # Next day direction
        df["Target_5day"] = (df["Close"].shift(-5) > df["Close"]).astype(int)       # 5-day direction
        df["Target_Volatility"] = (df["Volatility"].shift(-1) > df["Volatility"].rolling(20).mean()).astype(int)
        df["Target_Volume"] = (df["Volume"].shift(-1) > df["Volume"].rolling(20).mean()).astype(int)
        
        # Create regression targets
        df["Target_Close_1day"] = df["Close"].shift(-1)  # Next day close price
        df["Target_High_1day"] = df["High"].shift(-1)    # Next day high
        df["Target_Low_1day"] = df["Low"].shift(-1)      # Next day low
        
        # Drop rows with NaN values
        df.dropna(inplace=True)
        
        # Ensure the backend directory exists
        os.makedirs("backend", exist_ok=True)
        
        # Save to CSV with proper formatting
        csv_path = os.path.join("dataset.csv")  # Save in current directory (backend)
        df.to_csv(csv_path, index=False)
        
        print(f"✅ Dataset saved as {csv_path}")
        print(f"📊 Dataset shape: {df.shape}")
        print(f"📅 Date range: {df['Date'].min()} to {df['Date'].max()}")
        print(f"📋 Total features: {len(df.columns)}")
        print(f"🎯 Target variables: Target_Direction, Target_5day, Target_Volatility, Target_Volume")
        print(f"📈 Regression targets: Target_Close_1day, Target_High_1day, Target_Low_1day")
        
        # Print feature categories
        feature_categories = {
            "Price Features": ["Open", "High", "Low", "Close", "Price_Change", "Price_Change_Pct"],
            "Moving Averages": ["MA_5", "MA_10", "MA_20", "MA_50", "EMA_12", "EMA_26"],
            "Technical Indicators": ["MACD", "RSI", "BB_Width", "ATR", "Momentum_5", "Rate_of_Change"],
            "Volume Features": ["Volume", "Volume_Ratio", "Volume_Price_Trend"]
        }
        
        for category, features in feature_categories.items():
            available = [f for f in features if f in df.columns]
            print(f"  {category}: {len(available)} features")
        
        return df
        
    except Exception as e:
        print(f"❌ Error fetching data: {str(e)}")
        return None

def create_sample_data():
    """Create sample data if yfinance fails"""
    import numpy as np
    
    print("🔄 Creating sample dataset...")
    
    # Create sample data
    dates = pd.date_range(start='2022-01-01', end='2024-12-01', freq='D')
    n = len(dates)
    
    # Generate realistic stock price data
    np.random.seed(42)
    base_price = 150
    returns = np.random.normal(0.001, 0.02, n)
    prices = [base_price]
    
    for ret in returns[1:]:
        new_price = prices[-1] * (1 + ret)
        prices.append(max(new_price, 1))  # Ensure positive prices
    
    # Create OHLC data
    df = pd.DataFrame({
        'Date': dates,
        'Open': prices,
        'High': [p * (1 + abs(np.random.normal(0, 0.01))) for p in prices],
        'Low': [p * (1 - abs(np.random.normal(0, 0.01))) for p in prices],
        'Close': [p * (1 + np.random.normal(0, 0.005)) for p in prices],
        'Volume': np.random.randint(1000000, 10000000, n)
    })
    
    # Add features
    df["MA_5"] = df["Close"].rolling(5).mean()
    df["MA_10"] = df["Close"].rolling(10).mean()
    df["MA_20"] = df["Close"].rolling(20).mean()
    df["Volatility"] = df["High"] - df["Low"]
    df["Price_Change"] = df["Close"] - df["Open"]
    df["Price_Change_Pct"] = ((df["Close"] - df["Open"]) / df["Open"]) * 100
    df["Target"] = (df["Close"].shift(-1) > df["Close"]).astype(int)
    
    df.dropna(inplace=True)
    
    csv_path = "dataset.csv"
    df.to_csv(csv_path, index=False)
    
    print(f"✅ Sample dataset created: {csv_path}")
    print(f"📊 Dataset shape: {df.shape}")
    return df

if __name__ == "__main__":
    # Try to fetch real data, fallback to sample data
    df = fetch_and_save("AAPL", "2y")
    if df is None:
        print("🔄 Falling back to sample data...")
        create_sample_data()

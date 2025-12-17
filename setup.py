#!/usr/bin/env python3
"""
Stock Market ML Dashboard Setup Script
=====================================

This script helps set up the Stock Market ML Dashboard by:
1. Installing required Python packages
2. Generating sample dataset if needed
3. Testing the backend functionality
4. Providing setup guidance

Author: AI Assistant
"""

import os
import sys
import subprocess
import importlib
import json

def check_python_version():
    """Check if Python version is compatible"""
    version = sys.version_info
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print("❌ Python 3.8 or higher is required!")
        print(f"   Current version: {version.major}.{version.minor}.{version.micro}")
        return False
    print(f"✅ Python version: {version.major}.{version.minor}.{version.micro}")
    return True

def install_requirements():
    """Install required packages"""
    print("\n🔧 Installing required packages...")
    
    try:
        # Check if requirements.txt exists
        if not os.path.exists("requirements.txt"):
            print("❌ requirements.txt not found!")
            return False
        
        # Install packages
        result = subprocess.run([
            sys.executable, "-m", "pip", "install", "-r", "requirements.txt"
        ], capture_output=True, text=True)
        
        if result.returncode == 0:
            print("✅ All packages installed successfully!")
            return True
        else:
            print("❌ Package installation failed!")
            print(result.stderr)
            return False
            
    except Exception as e:
        print(f"❌ Error installing packages: {str(e)}")
        return False

def check_required_packages():
    """Check if all required packages are installed"""
    print("\n📦 Checking required packages...")
    
    required_packages = [
        "flask", "flask_cors", "pandas", "matplotlib", 
        "sklearn", "numpy", "yfinance", "statsmodels"
    ]
    
    missing_packages = []
    
    for package in required_packages:
        try:
            if package == "sklearn":
                importlib.import_module("sklearn")
            elif package == "flask_cors":
                importlib.import_module("flask_cors")
            else:
                importlib.import_module(package)
            print(f"  ✅ {package}")
        except ImportError:
            print(f"  ❌ {package}")
            missing_packages.append(package)
    
    if missing_packages:
        print(f"\n❌ Missing packages: {', '.join(missing_packages)}")
        return False
    else:
        print("\n✅ All required packages are installed!")
        return True

def setup_directories():
    """Create necessary directories"""
    print("\n📁 Setting up directories...")
    
    directories = ["backend/static"]
    
    for directory in directories:
        try:
            os.makedirs(directory, exist_ok=True)
            print(f"  ✅ {directory}")
        except Exception as e:
            print(f"  ❌ {directory}: {str(e)}")
            return False
    
    return True

def generate_dataset():
    """Generate sample dataset"""
    print("\n📊 Generating dataset...")
    
    try:
        # Change to backend directory
        original_dir = os.getcwd()
        backend_dir = os.path.join(original_dir, "backend")
        
        if not os.path.exists(backend_dir):
            print("❌ Backend directory not found!")
            return False
        
        os.chdir(backend_dir)
        
        # Import and run data fetch
        sys.path.append(backend_dir)
        import data_fetch
        
        df = data_fetch.fetch_and_save("AAPL", "2y")\n        if df is None:\n            print("🔄 Real data fetch failed, creating sample data...")\n            df = data_fetch.create_sample_data()\n        \n        if df is not None:\n            print(f"✅ Dataset created with {len(df)} records")\n            return True\n        else:\n            print("❌ Failed to create dataset")\n            return False\n            \n    except Exception as e:\n        print(f"❌ Error generating dataset: {str(e)}")\n        return False\n    finally:\n        os.chdir(original_dir)\n\ndef test_backend():\n    """Test backend functionality"""\n    print("\n🧪 Testing backend modules...")
    
    try:\n        original_dir = os.getcwd()\n        backend_dir = os.path.join(original_dir, "backend")\n        os.chdir(backend_dir)\n        sys.path.append(backend_dir)\n        \n        # Test each module\n        modules = [\n            ("regression_sklearn", "Linear Regression"),\n            ("classification_sklearn", "Classification"),\n            ("clustering_sklearn", "Clustering"),\n            ("ensemble_xgboost", "Ensemble Models")\n        ]\n        \n        success_count = 0\n        \n        for module_name, display_name in modules:\n            try:\n                module = importlib.import_module(module_name)\n                result = module.run()\n                if result is not False:\n                    print(f"  ✅ {display_name}")\n                    success_count += 1\n                else:\n                    print(f"  ❌ {display_name} (function returned False)")\n            except Exception as e:\n                print(f"  ❌ {display_name}: {str(e)}")\n        \n        print(f"\n📊 Backend test results: {success_count}/{len(modules)} modules working")\n        return success_count > 0\n        \n    except Exception as e:\n        print(f"❌ Backend testing failed: {str(e)}")\n        return False\n    finally:\n        os.chdir(original_dir)\n\ndef create_run_scripts():\n    """Create convenient run scripts"""\n    print("\n📝 Creating run scripts...")\n    \n    # Windows batch script\n    bat_content = '''@echo off\necho Starting Stock Market ML Dashboard...\necho.\necho Backend: http://127.0.0.1:5000\necho Frontend: Open frontend/index.html in browser\necho.\ncd backend\npython app.py\npause\n'''\n    \n    try:\n        with open("run_windows.bat", "w") as f:\n            f.write(bat_content)\n        print("  ✅ run_windows.bat")\n    except Exception as e:\n        print(f"  ❌ run_windows.bat: {str(e)}")\n    \n    # Unix shell script\n    sh_content = '''#!/bin/bash\necho "Starting Stock Market ML Dashboard..."\necho ""\necho "Backend: http://127.0.0.1:5000"\necho "Frontend: Open frontend/index.html in browser"\necho ""\ncd backend\npython3 app.py\n'''\n    \n    try:\n        with open("run_unix.sh", "w") as f:\n            f.write(sh_content)\n        os.chmod("run_unix.sh", 0o755)  # Make executable\n        print("  ✅ run_unix.sh")\n    except Exception as e:\n        print(f"  ❌ run_unix.sh: {str(e)}")\n\ndef print_usage_instructions():\n    """Print usage instructions"""\n    print("""\n🚀 Setup Complete! Here's how to use the dashboard:\n\n1. START THE BACKEND:\n   • Windows: Double-click 'run_windows.bat' OR\n   • Linux/Mac: Run './run_unix.sh' OR\n   • Manual: cd backend && python app.py\n\n2. OPEN THE FRONTEND:\n   • Open 'frontend/index.html' in your web browser\n   • Or use a local server: python -m http.server 8000\n\n3. USE THE DASHBOARD:\n   • Click 'Check Status' to verify backend connection\n   • Click 'Generate Visualizations' to create ML charts\n   • Enter an open price to predict the close price\n\n📁 Project Structure:\n   backend/     - Flask API and ML modules\n   frontend/    - HTML/CSS/JS web interface\n   dataset.csv  - Stock market data\n   static/      - Generated visualization images\n\n🔧 Troubleshooting:\n   • If backend fails to start, check dataset.csv exists\n   • If visualizations don't appear, check the browser console\n   • For connection errors, ensure backend is running on port 5000\n\n📊 Features:\n   • Linear Regression for price prediction\n   • Classification analysis for up/down prediction\n   • K-means clustering for market pattern discovery\n   • Ensemble models for improved accuracy\n\nEnjoy exploring stock market data with machine learning! 📈\n""")\n\ndef main():\n    """Main setup function"""\n    print("🚀 Stock Market ML Dashboard Setup")\n    print("=" * 40)\n    \n    # Check Python version\n    if not check_python_version():\n        return False\n    \n    # Setup directories\n    if not setup_directories():\n        return False\n    \n    # Check/install packages\n    packages_ok = check_required_packages()\n    if not packages_ok:\n        print("\n🔧 Attempting to install missing packages...")\n        if not install_requirements():\n            print("\n❌ Setup failed! Please install packages manually:")\n            print("   pip install -r requirements.txt")\n            return False\n        \n        # Recheck packages\n        if not check_required_packages():\n            print("❌ Package installation verification failed!")\n            return False\n    \n    # Generate dataset\n    if not generate_dataset():\n        print("❌ Dataset generation failed!")\n        return False\n    \n    # Test backend\n    if not test_backend():\n        print("❌ Backend testing failed!")\n        return False\n    \n    # Create run scripts\n    create_run_scripts()\n    \n    # Print instructions\n    print_usage_instructions()\n    \n    return True\n\nif __name__ == "__main__":\n    try:\n        success = main()\n        if success:\n            print("\\n✅ Setup completed successfully!")\n            sys.exit(0)\n        else:\n            print("\\n❌ Setup failed!")\n            sys.exit(1)\n    except KeyboardInterrupt:\n        print("\\n\\n⚠️  Setup interrupted by user")\n        sys.exit(1)\n    except Exception as e:\n        print(f"\\n❌ Unexpected error: {str(e)}")\n        sys.exit(1)
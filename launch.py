#!/usr/bin/env python3
"""
Quick launcher for the Stock Market ML Dashboard
"""

import os
import sys
import webbrowser
import threading
import time

def open_browser():
    """Open the frontend in browser after a delay"""
    time.sleep(2)  # Wait for server to start
    frontend_path = os.path.join(os.path.dirname(__file__), "frontend", "index.html")
    if os.path.exists(frontend_path):
        webbrowser.open(f"file://{os.path.abspath(frontend_path)}")
    else:
        print("Frontend file not found!")

def main():
    """Main launcher function"""
    print("🚀 Stock Market ML Dashboard Launcher")
    print("=" * 40)
    
    # Check if we're in the right directory
    if not os.path.exists("backend/app.py"):
        print("❌ Please run this script from the Stock_Market_App directory")
        sys.exit(1)
    
    # Change to backend directory
    os.chdir("backend")
    
    print("🔄 Starting backend server...")
    print("📱 Opening frontend in browser...")
    print("🌐 Backend: http://127.0.0.1:5000")
    print("🔧 Press Ctrl+C to stop")
    print("-" * 40)
    
    # Start browser opener thread
    browser_thread = threading.Thread(target=open_browser)
    browser_thread.daemon = True
    browser_thread.start()
    
    # Start Flask app
    try:
        os.system(f"{sys.executable} app.py")
    except KeyboardInterrupt:
        print("\n\n👋 Dashboard stopped. Thanks for using!")

if __name__ == "__main__":
    main()
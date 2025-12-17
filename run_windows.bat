@echo off
echo ========================================
echo    Stock Market ML Dashboard
echo ========================================
echo.
echo Starting backend server...
echo Backend will be available at: http://127.0.0.1:5000
echo Frontend: Open frontend/index.html in your browser
echo.
echo Press Ctrl+C to stop the server
echo ========================================
echo.
cd backend
python app.py
echo.
echo Server stopped.
pause
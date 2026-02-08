@echo off
echo Starting Sail AI - Three Server Architecture
echo =============================================
echo.
echo Ensure you have Python 3.10+ installed.
echo.

:: Optional: Create venv
:: python -m venv venv
:: call venv\Scripts\activate

echo Installing Dependencies...
pip install -r requirements.txt
echo.

echo Starting Servers...
echo.
echo Portal Server (UI):      http://localhost:8000
echo Chat Server (API):       http://localhost:8001
echo Training Server (API):   http://localhost:8002
echo.

start "Sail Portal Server" python -m uvicorn app.portal_server:app --reload --host 0.0.0.0 --port 8000
timeout /t 2 /nobreak >nul

start "Sail Chat Server" python -m uvicorn app.chat_server:app --reload --host 0.0.0.0 --port 8001
timeout /t 2 /nobreak >nul

start "Sail Training Server" python -m uvicorn app.train_server:app --reload --host 0.0.0.0 --port 8002
timeout /t 2 /nobreak >nul

echo.
echo All servers started in separate windows.
echo.
echo Open your browser to: http://localhost:8000
echo.
pause

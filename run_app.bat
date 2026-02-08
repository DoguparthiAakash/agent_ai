@echo off
echo Starting Sail AI (Windows)...
echo Ensure you have Python 3.10+ installed.

:: Optional: Create venv
:: python -m venv venv
:: call venv\Scripts\activate

echo Installing Dependencies...
pip install -r requirements.txt

echo Starting Servers...
echo Chat Server: http://localhost:8000
echo Training Server: http://localhost:8001

start "Sail Chat Server" python -m uvicorn app.api:app --reload --host 0.0.0.0 --port 8000
start "Sail Training Server" python -m uvicorn app.train_server:app --reload --host 0.0.0.0 --port 8001

echo Servers started in new windows.
pause

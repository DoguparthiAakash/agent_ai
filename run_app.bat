@echo off
echo Starting Sail AI (Windows)...
echo Ensure you have Python 3.10+ installed.

:: Optional: Create venv
:: python -m venv venv
:: call venv\Scripts\activate

echo Installing Dependencies...
pip install -r requirements.txt

echo Starting Server...
echo Open http://localhost:8000 in your browser.
python -m uvicorn app.api:app --reload --host 0.0.0.0 --port 8000

pause

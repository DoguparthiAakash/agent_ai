#!/bin/bash
echo "Starting Agent AI Web Interface..."
echo "Open http://localhost:8000 in your browser."

# Ensure dependencies are installed
# pip install -r requirements.txt

# Run FastAPI
python3 -m uvicorn app.api:app --reload --host 0.0.0.0 --port 8000

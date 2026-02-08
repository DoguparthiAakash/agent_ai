# Sail AI - Server Architecture

## Two-Server Setup

This application now runs on **two separate servers**:

### Chat Server (Port 8000)
- **Purpose**: Serves the web UI and handles chat requests
- **Access**: Open `http://localhost:8000` in your browser
- **Endpoints**:
  - `/` - Web UI (HTML/CSS/JS)
  - `/api/chat` - Chat with the AI
  - `/api/grammar/*` - Grammar checking

### Training Server (Port 8001)
- **Purpose**: Handles all training operations (backend only, no UI)
- **Access**: DO NOT open in browser - used automatically by the UI
- **Endpoints**:
  - `/api/train` - Custom training
  - `/api/train/auto` - Auto training
  - `/api/train/wordnet` - Grammar training
  - `/api/train/instruction` - Instruction training
  - `/api/jobs` - Job management
  - `/api/status` - Server status
  - `/api/reset` - Reset model

## How to Use

1. **Start both servers:**
   ```bash
   ./run_app.bat
   ```
   This will open TWO terminal windows (one for each server).

2. **Access the UI:**
   - Open your browser to: `http://localhost:8000`
   - **DO NOT** try to access `http://localhost:8001` - it has no UI!

3. **Use the application:**
   - Chat normally - handled by port 8000
   - Train the model - UI sends requests to port 8001 automatically
   - Monitor training jobs - UI fetches from port 8001 automatically

## Troubleshooting

### "Training Server Offline" message in UI
- Check that both terminal windows are running
- The Training Server window should show: `Uvicorn running on http://0.0.0.0:8001`

### Port 8001 shows "Not Found" in browser
- This is NORMAL! Port 8001 has no web interface
- Only access port 8000 in your browser

### Both servers not starting
- Make sure ports 8000 and 8001 are not in use
- Check the terminal windows for error messages
- Try running each server manually:
  ```bash
  python -m uvicorn app.api:app --port 8000
  python -m uvicorn app.train_server:app --port 8001
  ```

## Benefits of This Architecture

- **Independent Development**: Modify training logic without affecting chat
- **Resource Isolation**: Training won't block chat responses
- **Scalability**: Can deploy training server on more powerful hardware
- **Debugging**: Separate logs for each concern

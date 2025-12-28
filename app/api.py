from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
import os
import threading
from agent.inference import InferenceEngine
# from train.train import train as train_loopback # Removed to avoid side effects
from train.data_loader import load_from_folder
from model.config import ModelConfig
import torch
from app.job_manager import JobManager

app = FastAPI()

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global State
agent = None

class ChatRequest(BaseModel):
    message: str
    mode: str = "text" # text, code, etc.

class TrainRequest(BaseModel):
    data_path: str

def get_agent():
    global agent
    if agent is None:
        # Try to load default or latest
        if os.path.exists("sail.pt"):
            try:
                agent = InferenceEngine(model_path="sail.pt")
                print("Agent Model Loaded.")
            except Exception as e:
                print(f"Failed to load agent: {e}")
    return agent

@app.post("/api/chat")
async def chat(request: ChatRequest):
    global agent
    agent_instance = get_agent()
    
    if not agent_instance:
         # Fallback mock if no model trained yet
         return {"response": "Model not trained yet! Please go to Settings and Train on a folder first."}
    
    # Simple prompt engineering based on mode
    prompt = request.message
    if request.mode == "code":
        prompt = "CODE:\n" + prompt
    
    response = agent_instance.generate(prompt, max_new_tokens=200)
    return {"response": response}

class AutoTrainRequest(BaseModel):
    topic: str = None
    url: str = None

@app.post("/api/train")
async def trigger_training(request: TrainRequest):
    path = request.data_path
    if not os.path.exists(path):
         return {"status": "error", "message": "Path not found."}
    
    manager = JobManager()
    job = manager.create_job("custom", path)
    
    def run_train():
        try:
            print(f"Loading data from {path}...")
            print("Starting training...")
            import train.train
            import importlib
            importlib.reload(train.train)
            
            # Pass the job object
            train.train.train(dataset_path=path, job=job)
            
            # Reload agent if successful
            global agent
            agent = InferenceEngine(model_path=f"sail_{job.id}.pt")
            print("Training Complete & Agent Reloaded")
        except Exception as e:
            print(f"Training Failed: {e}")
            job.status = "failed"
            job.error = str(e)
            job.message = f"Failed: {e}"
            
    thread = threading.Thread(target=run_train)
    job.thread = thread
    thread.start()
    
    return {"status": "success", "message": "Training started.", "job_id": job.id}

@app.post("/api/train/auto")
async def trigger_auto_training(request: AutoTrainRequest):
    if not request.topic and not request.url:
        return {"status": "error", "message": "Either topic or url must be provided."}

    manager = JobManager()
    details = request.topic if request.topic else request.url
    job = manager.create_job("auto", details)

    def run_auto_train():
        try:
            from agent.data_collector import DataCollector
            collector = DataCollector()
            
            text_data = ""
            job.message = "Collecting data..."
            if request.topic:
                print(f"Collecting data for topic: {request.topic}")
                text_data = collector.collect_from_wikipedia(request.topic)
            elif request.url:
                print(f"Collecting data from URL: {request.url}")
                text_data = collector.collect_from_url(request.url)
            
            if not text_data:
                print("No data collected.")
                job.status = "failed"
                job.error = "No data collected"
                job.message = "Failed: No data collected"
                return

            print("Starting automatic training...")
            import train.train
            import importlib
            importlib.reload(train.train)
            
            # Pass the job object
            train.train.train(text_content=text_data, job=job)
            
            # Reload agent
            global agent
            agent = InferenceEngine(model_path=f"sail_{job.id}.pt")
            print("Training Complete & Agent Reloaded")
        except Exception as e:
            print(f"Auto Training Failed: {e}")
            job.status = "failed"
            job.error = str(e)
            job.message = f"Failed: {e}"

    thread = threading.Thread(target=run_auto_train)
    job.thread = thread
    thread.start()

    return {"status": "success", "message": "Automatic training started.", "job_id": job.id}

@app.get("/api/jobs")
async def get_jobs():
    manager = JobManager()
    return {"jobs": manager.get_all_jobs()}

@app.post("/api/jobs/{job_id}/{action}")
async def control_job(job_id: str, action: str):
    manager = JobManager()
    success = False
    if action == "pause":
        success = manager.pause_job(job_id)
    elif action == "resume":
        success = manager.resume_job(job_id)
    elif action == "terminate":
        success = manager.terminate_job(job_id)
    
    if success:
        return {"status": "success", "message": f"Job {action}d"}
    else:
        return {"status": "error", "message": f"Failed to {action} job"}

@app.get("/api/browse")
async def browse_folder():
    """Opens a native folder picker dialog on the server and returns the path."""
    import subprocess
    try:
        # Run a separate process to avoid Tkinter main thread issues in FastAPI
        cmd = [
            "python", "-c",
            "import tkinter.filedialog as fd; import tkinter; root = tkinter.Tk(); root.withdraw(); root.attributes('-topmost', True); print(fd.askdirectory()); root.destroy()"
        ]
        result = subprocess.run(cmd, capture_output=True, text=True)
        path = result.stdout.strip()
        return {"path": path}
    except Exception as e:
        return {"path": "", "error": str(e)}

@app.get("/api/status")
async def status():
    manager = JobManager()
    active_jobs = [j for j in manager.jobs.values() if j.status == "running"]
    return {
        "is_training": len(active_jobs) > 0,
        "model_exists": os.path.exists("sail.pt"),
        "active_jobs_count": len(active_jobs)
    }

# Mount static files (Frontend)
app.mount("/", StaticFiles(directory="app/static", html=True), name="static")

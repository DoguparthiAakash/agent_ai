from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
import os
import threading
from agent.inference import InferenceEngine
from train.train import train as train_loopback
# We need to adapt train function to accept text args or path, for now we will cheat and set a global or file
from train.data_loader import load_from_folder
from model.config import ModelConfig
# from model.tokenizer import SimpleTokenizer # Removed
import torch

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
is_training = False

class ChatRequest(BaseModel):
    message: str
    mode: str = "text" # text, code, etc.

class TrainRequest(BaseModel):
    data_path: str

def get_agent():
    global agent
    if agent is None:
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

@app.post("/api/train")
async def trigger_training(request: TrainRequest):
    global is_training
    if is_training:
        return {"status": "error", "message": "Training already in progress."}
    
    path = request.data_path
    if not os.path.exists(path):
         return {"status": "error", "message": "Path not found."}
    
    def run_train():
        global is_training, agent
        is_training = True
        try:
            print(f"Loading data from {path}...")
            text = load_from_folder(path)
            
            # Save to input.txt for the train loop to pick up
            with open("input.txt", "w") as f:
                f.write(text)
            
            print("Starting training...")
            # We import the train module dynamically or just call the function.
            # Ideally train.train should take args, but we built it simple.
            # Let's import inside thread to catch updates
            import train.train
            import importlib
            importlib.reload(train.train)
            train.train.train()
            
            # Reload agent
            agent = InferenceEngine(model_path="sail.pt")
            print("Training Complete & Agent Reloaded")
        except Exception as e:
            print(f"Training Failed: {e}")
        finally:
            is_training = False
            
    thread = threading.Thread(target=run_train)
    thread.start()
    
    return {"status": "success", "message": "Training started in background."}

@app.get("/api/status")
async def status():
    return {
        "is_training": is_training,
        "model_exists": os.path.exists("sail.pt")
    }

# Mount static files (Frontend)
app.mount("/", StaticFiles(directory="app/static", html=True), name="static")

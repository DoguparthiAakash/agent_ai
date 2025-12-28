import torch
import torch.nn as nn
from torch.nn import functional as F
from model.transformer import GPT
from model.config import ModelConfig
from model.tokenizer import AdvancedTokenizer
from train.dataset import TextDataset
from torch.utils.data import DataLoader
import os
import time
import requests
from tqdm import tqdm

def train(dataset_path=None, job=None, text_content=None):
    # 1. Load Data
    text = None
    if text_content:
        text = text_content
    elif dataset_path and os.path.exists(dataset_path):
         # If it's a file, read it. If it's a folder, assumes data_loader handled it?
         # Actually api.py handles load_from_folder and writes to input.txt OR passes text_content
         # But if we want to be safe, let's just stick to input.txt or text_content
         # The api.py writes to input.txt before calling this if using folder.
         pass

    if not text:
        data_path = 'input.txt'
        if not os.path.exists(data_path):
            print("input.txt not found. Using dummy data for test.")
            try:
                url = 'https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt'
                r = requests.get(url)
                with open(data_path, 'w') as f:
                    f.write(r.text)
                print("Downloaded TinyShakespeare.")
            except:
                text = "Hello world. This is a test of the Sail AI agent system. " * 100
                with open(data_path, 'w') as f:
                    f.write(text)
        
        if not text:
            with open(data_path, 'r', encoding='utf-8') as f:
                text = f.read()

    # 2. Train Tokenizer (Advanced)
    print("Initializing Advanced Tokenizer...")
    if job: job.message = "Training Tokenizer..."
    
    # Default to 5000, but can be adjusted
    tokenizer = AdvancedTokenizer(vocab_size=5000)
    tokenizer.train(text) # Build vocab from dataset
    
    # 3. Prepare Config
    config = ModelConfig()
    config.vocab_size = len(tokenizer.word_to_id) # Sync vocab size exactly
    print(f"Vocab Size: {config.vocab_size}")
    
    # Check device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    config.device = device
    
    if job: job.message = f"Device: {device}. Vocab: {config.vocab_size}"

    # 4. Initialize Model
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    config.device = device
    
    # RTX Optimization: Enable cudnn benchmark
    if device == 'cuda':
        torch.backends.cudnn.benchmark = True
        print("Enabled cuDNN Benchmark for RTX Optimization")
    
    if job: job.message = f"Device: {device}. Vocab: {config.vocab_size}"

    model = GPT(config)
    model.to(device)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters())/1e6:.2f}M")

    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
    
    # RTX Optimization: Mixed Precision Scaler
    scaler = torch.cuda.amp.GradScaler(enabled=(device == 'cuda'))

    # 5. Dataset & Dataloader
    print("Encoding dataset...")
    if job: job.message = "Encoding Dataset..."
    
    train_ds = TextDataset(text, tokenizer, config)
    if len(train_ds) == 0:
         print("Dataset too small for block_size. Repeating text...")
         text = text * (config.block_size // len(text) + 2)
         train_ds = TextDataset(text, tokenizer, config)
         
    # RTX Optimization: pin_memory=True, num_workers=0 (Windows safe)
    train_dl = DataLoader(train_ds, batch_size=config.batch_size, shuffle=True, pin_memory=(device=='cuda'))

    # 6. Training Loop
    max_epochs = 50 # Increased to 50 to ensure loss drops below 1.0
    print(f"Starting training for {max_epochs} epochs...")
    
    model.train()
    step = 0
    total_steps = len(train_dl) * max_epochs
    
    for epoch in range(max_epochs):
        pbar = tqdm(train_dl, desc=f"Epoch {epoch+1}/{max_epochs}")
        for x, y in pbar:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            
            # RTX Optimization: Mixed Precision Context
            # Fixed deprecation warning: use torch.amp.autocast('cuda', ...)
            with torch.amp.autocast('cuda', enabled=(device == 'cuda')):
                logits, loss = model(x, y)
            
            optimizer.zero_grad(set_to_none=True)
            
            # RTX Optimization: Scaled Backward & Step
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            
            pbar.set_description(f"Loss: {loss.item():.4f}")
            
            # Update Job UI
            if job:
                 job.message = f"Epoch {epoch+1} - Loss: {loss.item():.4f}"
            
            step += 1
            if step > 500: # Limit for demo speed
                break
        if step > 500:
            break

    print("Training Complete.")
    if job: job.message = "Saving Model..."
    
    # 7. Save Portable Checkpoint
    checkpoint = {
        'model_state_dict': model.state_dict(),
        'config': config,
        'vocab': tokenizer.word_to_id,
        'vocab_size': config.vocab_size
    }
    # Save with specific ID if job provided, else sail.pt
    save_path = f"sail_{job.id}.pt" if job else "sail.pt"
    # Also save as sail.pt as default if custom
    torch.save(checkpoint, save_path)
    if job: torch.save(checkpoint, "sail.pt") # Update default too
    
    print(f"Saved '{save_path}' (Includes Config + Vocab + Weights)")

if __name__ == '__main__':
    train()

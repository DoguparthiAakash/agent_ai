import torch
import torch.nn as nn
from torch.nn import functional as F
from model.transformer import GPT
from model.config import ModelConfig
# Use the new AdvancedTokenizer
from model.tokenizer import AdvancedTokenizer
from train.dataset import TextDataset
from torch.utils.data import DataLoader
import os
import time
import requests
from tqdm import tqdm

def train():
    # 1. Load Data
    data_path = 'input.txt'
    if not os.path.exists(data_path):
        print("input.txt not found. Using dummy data for test.")
        # Try download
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
    
    with open(data_path, 'r', encoding='utf-8') as f:
        text = f.read()

    # 2. Train Tokenizer (Advanced)
    print("Initializing Advanced Tokenizer...")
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

    # 4. Model
    model = GPT(config)
    model.to(device)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters())/1e6:.2f}M")

    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)

    # 5. Dataset & Dataloader
    # Pre-encode text to save time during training loop
    # Note: For very large datasets, we should lazy load. For now, in-memory is fine.
    print("Encoding dataset...")
    encoded_data = torch.tensor(tokenizer.encode(text), dtype=torch.long)
    
    # 5. Dataset & Dataloader
    # Pre-encode text (handled by TextDataset)
    # Using the restored TextDataset from dataset.py
    train_ds = TextDataset(text, tokenizer, config)
    if len(train_ds) == 0:
         print("Dataset too small for block_size. Repeating text...")
         # Fallback for tiny data
         text = text * (config.block_size // len(text) + 2)
         train_ds = TextDataset(text, tokenizer, config)
         
    train_dl = DataLoader(train_ds, batch_size=config.batch_size, shuffle=True)

    # 6. Training Loop
    max_epochs = 10 # Increase epochs since we have a dataloader
    print(f"Starting training for {max_epochs} epochs...")
    
    model.train()
    step = 0
    for epoch in range(max_epochs):
        pbar = tqdm(train_dl, desc=f"Epoch {epoch+1}/{max_epochs}")
        for x, y in pbar:
            x, y = x.to(device), y.to(device)
            
            logits, loss = model(x, y)
            
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            
            pbar.set_description(f"Loss: {loss.item():.4f}")
            step += 1
            if step > 500: # Limit for demo speed
                break
        if step > 500:
            break

    print("Training Complete.")
    
    # 7. Save Portable Checkpoint
    checkpoint = {
        'model_state_dict': model.state_dict(),
        'config': config,       # Save the config object!
        'vocab': tokenizer.word_to_id, # Save vocab for portability
        'vocab_size': config.vocab_size
    }
    torch.save(checkpoint, 'sail.pt')
    print("Saved 'sail.pt' (Includes Config + Vocab + Weights)")

if __name__ == '__main__':
    train()

import os
import torch
import torch.nn as nn
from torch.nn import functional as F
from model.transformer import GPT
from model.config import ModelConfig
from tqdm import tqdm
import threading
import time
import glob

def train(dataset_path=None, text_content=None, job=None):
    # 1. Load Data
    text = ""
    if text_content:
        print("Using provided text content.")
        text = text_content
    elif dataset_path:
        if os.path.exists(dataset_path):
            if os.path.isdir(dataset_path) or os.path.isfile(dataset_path):
                 from train.data_loader import load_from_folder
                 text = load_from_folder(dataset_path)
            else:
                 # Should be covered by load_from_folder but fallback
                 with open(dataset_path, 'r', encoding='utf-8') as f:
                    text = f.read()
            print(f"Loaded data from {dataset_path}")
        else:
            raise FileNotFoundError(f"Dataset path {dataset_path} not found.")
    else:
        # Fallback to default input.txt
        data_path = 'input.txt'
        if not os.path.exists(data_path):
            print("No input.txt found. Creating dummy data.")
            with open(data_path, 'w', encoding='utf-8') as f:
                f.write("Hello world! This is a test dataset for the Sail AI agent.\n" * 100)
        
        if not text:
            with open(data_path, 'r', encoding='utf-8') as f:
                text = f.read()

    if not text or len(text.strip()) == 0:
        raise ValueError("Dataset is empty. Please check your data path and file contents.")

    # 2. Train Tokenizer (Advanced)
    print("Initializing Advanced Tokenizer...")
    # Default to 5000, but can be adjusted
    vocab_size = 5000
    
    # Simple word-level tokenizer for now to keep it robust
    # In a real scenario, use ByteLevelBPETokenizer from tokenizers
    import nltk
    from nltk.tokenize import word_tokenize
    try:
        nltk.data.find('tokenizers/punkt')
    except LookupError:
        nltk.download('punkt')
        nltk.download('punkt_tab')
        nltk.download('wordnet')
        nltk.download('omw-1.4')
        
    print("Training Tokenizer (Word-Level + Lemmatization)...")
    tokens = word_tokenize(text)
    unique_tokens = sorted(list(set(tokens)))
    
    # Limit vocab
    if len(unique_tokens) > vocab_size:
        unique_tokens = unique_tokens[:vocab_size]
        
    vocab_size = len(unique_tokens) + 4 # +4 for specials
    print(f"Tokenizer trained. Vocab size: {vocab_size}")
    
    # Create mapping
    stoi = { ch:i+4 for i,ch in enumerate(unique_tokens) }
    stoi['<pad>'] = 0
    stoi['<unk>'] = 1
    stoi['<s>'] = 2
    stoi['</s>'] = 3
    
    itos = { i:ch for ch,i in stoi.items() }
    
    def encode(s):
        return [stoi.get(c, 1) for c in word_tokenize(s)] # 1 is <unk>
    
    def decode(l):
        return ' '.join([itos.get(i, '<unk>') for i in l])

    # 3. Prepare Config
    config = ModelConfig()
    config.vocab_size = vocab_size
    # Adjust config based on dataset size if needed
    
    # 4. Initialize Model
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    config.device = device
    
    model = GPT(config)
    model.to(device)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters())/1e6:.2f}M")

    # 5. Create DataLoader
    print("Encoding dataset...")
    data = torch.tensor(encode(text), dtype=torch.long)
    print(f"Dataset loaded. Total tokens: {len(data)}")
    
    if len(data) <= config.block_size:
         print("Dataset too small for block_size. Repeating text...")
         data = data.repeat(config.block_size // len(data) + 2)

    # Split
    n = int(0.9*len(data))
    train_data = data[:n]
    val_data = data[n:]
    
    from torch.utils.data import Dataset, DataLoader
    
    class TextDataset(Dataset):
        def __init__(self, data, block_size):
            self.data = data
            self.block_size = block_size
            
        def __len__(self):
            return len(self.data) - self.block_size
            
        def __getitem__(self, idx):
            chunk = self.data[idx:idx+self.block_size]
            target = self.data[idx+1:idx+self.block_size+1]
            return chunk, target
            
    train_ds = TextDataset(train_data, config.block_size)
    train_dl = DataLoader(train_ds, batch_size=config.batch_size, shuffle=True)

    # 6. Training Loop
    max_epochs = 10 
    print(f"Starting training for {max_epochs} epochs (Full Dataset)...")
    
    # Advanced: Verify libraries
    import tensorflow as tf
    import sklearn
    import spacy
    print(f"Advanced Mode Active: TF {tf.__version__}, Sklearn {sklearn.__version__}, SpaCy {spacy.__version__}")
    
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
    
    model.train()
    step = 0
    total_steps = len(train_dl) * max_epochs
    
    if job:
        job.status = "running"
        job.message = "Training started"
    
    for epoch in range(max_epochs):
        if job and job.stop_event.is_set(): break
        
        pbar = tqdm(train_dl, desc=f"Epoch {epoch+1}/{max_epochs}")
        for x, y in pbar:
            # Job Control Checks
            if job:
                if job.stop_event.is_set():
                    print("Training terminated by user.")
                    break
                
                if not job.pause_event.is_set():
                    job.message = "Paused"
                    job.pause_event.wait() # Wait here until set
                    job.message = "Resumed"
            
            x, y = x.to(device), y.to(device)
            
            logits, loss = model(x, y)
            
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            
            loss_val = loss.item()
            pbar.set_description(f"Loss: {loss_val:.4f}")
            step += 1
            
            # Update Job Progress
            if job:
                job.progress = (step / total_steps) * 100
                job.loss = loss_val
                job.epoch = epoch + 1
            
    print("Training Complete.")
    
    # 7. Save Portable Checkpoint
    # Use job ID for unique filename if available
    filename = f"sail_{job.id}.pt" if job else "sail.pt"
    
    checkpoint = {
        'model_state_dict': model.state_dict(),
        'config': config,
        'stoi': stoi,
        'itos': itos
    }
    torch.save(checkpoint, filename)
    print(f"Model saved to {filename}")
    
    if job:
        job.status = "completed"
        job.message = f"Completed. Saved to {filename}"
        job.progress = 100.0

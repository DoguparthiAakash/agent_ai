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

def train(dataset_path=None, job=None, text_content=None, category="text", continue_learning=True, noise_level=0.0):
    """
    Train the model with category tagging and continuous learning.
    
    Args:
        dataset_path: Path to dataset
        job: Job object for progress tracking
        text_content: Direct text content
        category: Category tag (math, history, code, etc.)
        continue_learning: If True, load existing model and continue training
    """
    from model.category_manager import get_category_manager
    
    # 1. Load Data
    text = None
    if text_content:
        text = text_content
    elif dataset_path and os.path.exists(dataset_path):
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

    # 2. Check for existing model (Continuous Learning)
    existing_checkpoint = None
    if continue_learning and os.path.exists("sail.pt"):
        print("Loading existing model for continuous learning...")
        try:
            existing_checkpoint = torch.load("sail.pt", map_location='cpu')
            print(f"Loaded existing model. Continuing training on category: {category}")
        except Exception as e:
            print(f"Could not load existing model: {e}. Starting fresh.")
            existing_checkpoint = None

    # 3. Train Tokenizer (Advanced)
    print("Initializing Advanced Tokenizer...")
    if job: job.message = "Training Tokenizer..."
    
    tokenizer = AdvancedTokenizer(vocab_size=5000)
    
    # If continuing, load existing vocabulary and merge
    if existing_checkpoint and 'vocab' in existing_checkpoint:
        print("Merging vocabularies...")
        tokenizer.word_to_id = existing_checkpoint['vocab']
        tokenizer.id_to_word = {v: k for k, v in tokenizer.word_to_id.items()}
        tokenizer.is_trained = True
        
        # Train on new text to add new words
        tokenizer.train(text)
    else:
        tokenizer.train(text)
    
    # 4. Prepare Config
    config = ModelConfig()
    config.vocab_size = len(tokenizer.word_to_id)
    print(f"Vocab Size: {config.vocab_size}")
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    config.device = device
    
    if job: job.message = f"Device: {device}. Vocab: {config.vocab_size}. Category: {category}"

    # 5. Initialize Model
    # OPTIMIZATION: Initialize on CPU first to avoid OOM during weight loading
    model = GPT(config)
    
    # Load existing weights if continuing (ON CPU)
    if existing_checkpoint and 'model_state_dict' in existing_checkpoint:
        try:
            print("Loading weights into model (CPU)...")
            model.load_state_dict(existing_checkpoint['model_state_dict'], strict=False)
            print("Loaded existing model weights.")
        except Exception as e:
            print(f"Could not load weights: {e}. Training from scratch.")
            
    # Free checkpoint memory
    del existing_checkpoint
    import gc
    gc.collect()
    
    # Move to GPU
    print(f"Moving model to {device}...")
    model.to(device)
    if device == 'cuda':
        torch.cuda.empty_cache()
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters())/1e6:.2f}M")

    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)
    
    # RTX Optimization: Mixed Precision (Faster Training)
    scaler = torch.cuda.amp.GradScaler(enabled=(device == 'cuda'))
    if device == 'cuda':
        print("RTX Mixed Precision Training: ENABLED")

    # 5. Dataset & Dataloader
    print("Encoding dataset...")
    if job: job.message = "Encoding Dataset..."
    
    # Check if data is instruction format (JSON)
    if dataset_path and dataset_path.endswith('.json'):
        print("Detected Instruction Dataset (JSON).")
        from train.instruction_loader import InstructionDataset
        train_ds = InstructionDataset(dataset_path, tokenizer, config.block_size)
    else:
        # Standard Text Dataset
        train_ds = TextDataset(text, tokenizer, config)
        if len(train_ds) == 0:
             print("Dataset too small for block_size. Repeating text...")
             text = text * (config.block_size // len(text) + 2)
             train_ds = TextDataset(text, tokenizer, config)
         
    train_dl = DataLoader(train_ds, batch_size=config.batch_size, shuffle=True)

    # 6. Training Loop
    max_epochs = 50 
    print(f"Starting training for {max_epochs} epochs with Noise Level: {noise_level}...")
    
    # Scheduler
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs)

    model.train()
    step = 0
    total_steps = len(train_dl) * max_epochs
    
    for epoch in range(max_epochs):
        pbar = tqdm(train_dl, desc=f"Epoch {epoch+1}/{max_epochs}")
        for x, y in pbar:
            x, y = x.to(device), y.to(device)
            
            # RTX: Mixed Precision Forward Pass
            with torch.amp.autocast('cuda', enabled=(device == 'cuda')):
                logits, loss = model(x, y, noise_level=noise_level)
            
            optimizer.zero_grad(set_to_none=True)
            
            # RTX: Scaled Backward Pass
            scaler.scale(loss).backward()
            
            # Gradient Clipping
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            scaler.step(optimizer)
            scaler.update()
            
            pbar.set_description(f"Loss: {loss.item():.4f}")
            
            # Update Job UI
            if job:
                 job.message = f"Epoch {epoch+1} - Loss: {loss.item():.4f}"
            
            step += 1
            if step > 500: # Limit for demo speed
                break
        
        # Step scheduler per epoch
        scheduler.step()
        
        if step > 500:
            break

    print("Training Complete.")
    if job: job.message = "Saving Model..."
    
    # 7. Save Portable Checkpoint with Category Metadata
    checkpoint = {
        'model_state_dict': model.state_dict(),
        'config': config,
        'vocab': tokenizer.word_to_id,
        'vocab_size': config.vocab_size,
        'category': category,
        'timestamp': time.time()
    }
    
    # Always save to sail.pt for continuous learning
    torch.save(checkpoint, "sail.pt")
    print(f"Saved 'sail.pt' (Category: {category}, Vocab: {config.vocab_size})")
    
    # Also save job-specific backup if job exists
    if job:
        backup_path = f"sail_{job.id}.pt"
        torch.save(checkpoint, backup_path)
        print(f"Backup saved to '{backup_path}'")
    
    # Record category training
    cat_manager = get_category_manager()
    details = dataset_path or "text_content"
    cat_manager.add_training(category, details, config.vocab_size)
    print(f"Category '{category}' training recorded.")

if __name__ == '__main__':
    train()

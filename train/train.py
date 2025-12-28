import os
import torch
import requests
from torch.utils.data import DataLoader
from tqdm import tqdm
from model.config import ModelConfig
from model.transformer import GPT
from model.tokenizer import SimpleTokenizer
from train.dataset import TextDataset

def train():
    # 1. Setup
    config = ModelConfig()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    config.device = device
    print(f"Using device: {device}")

    # 2. Data Preparation
    data_path = 'input.txt'
    if not os.path.exists(data_path):
        print("Downloading TinyShakespeare dataset...")
        url = 'https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt'
        with open(data_path, 'w') as f:
            f.write(requests.get(url).text)
    
    with open(data_path, 'r', encoding='utf-8') as f:
        text = f.read()

    # 3. Tokenizer
    tokenizer = SimpleTokenizer()
    tokenizer.train(text)
    config.vocab_size = tokenizer.vocab_size # Update config based on data
    
    # 4. Model
    model = GPT(config).to(device)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters())/1e6:.2f}M")

    # 5. Dataloader
    dataset = TextDataset(text, tokenizer, config)
    dataloader = DataLoader(dataset, batch_size=config.batch_size, shuffle=True, pin_memory=True if device=='cuda' else False) # Optimization

    # 6. Optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)

    # 7. Training Loop (Simple)
    # Just run for 1 epoch or partial for demo
    model.train()
    max_steps = 500 # Just a demo run
    pbar = tqdm(total=max_steps)
    
    print("Starting training...")
    for step, (x, y) in enumerate(dataloader):
        if step >= max_steps:
            break
            
        x, y = x.to(device), y.to(device)
        
        logits, loss = model(x, y)
        
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        
        pbar.set_description(f"Loss: {loss.item():.4f}")
        pbar.update(1)

    # 8. Save
    print("Saving model...")
    torch.save(model.state_dict(), 'model.pt')
    import pickle
    with open('tokenizer.pkl', 'wb') as f:
        pickle.dump(tokenizer, f)
    print("Done!")

if __name__ == "__main__":
    train()

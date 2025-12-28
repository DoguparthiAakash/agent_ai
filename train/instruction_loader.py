import json
import os
import torch
from torch.utils.data import Dataset

class InstructionDataset(Dataset):
    """
    Dataset for Instruction Tuning (Q&A).
    Format: [INSTRUCTION] Question [RESPONSE] Answer <EOS>
    """
    def __init__(self, data_path, tokenizer, block_size):
        self.tokenizer = tokenizer
        self.block_size = block_size
        self.data = []
        
        # Load JSON data
        try:
            with open(data_path, 'r', encoding='utf-8') as f:
                raw_data = json.load(f)
                
            for item in raw_data:
                if 'instruction' in item and 'response' in item:
                    # Format: [INSTRUCTION] ... [RESPONSE] ... <EOS>
                    text = f"[INSTRUCTION] {item['instruction']} [RESPONSE] {item['response']} <EOS>"
                    self.data.append(text)
                    
            print(f"Loaded {len(self.data)} instruction pairs.")
        except Exception as e:
            print(f"Error loading instruction data: {e}")
            self.data = []

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        text = self.data[idx]
        
        # Tokenize
        # Note: We need a custom encode method that handles the special tags if they aren't in vocab
        # For now, we assume the tokenizer splits them or we add them as special tokens
        
        # Simple encoding for now, assuming tokenizer handles it or splits by space
        # Ideally, we should add [INSTRUCTION] and [RESPONSE] to tokenizer specials
        
        # For simplicity in this iteration, we'll just encode the text string
        # The tokenizer.encode needs to be robust
        
        # We will use the tokenizer's encode method
        # If tokenizer doesn't have the special tokens, it might split them. 
        # We should add them to the tokenizer in train.py
        
        ids = self.tokenizer.encode(text)
        
        # Pad or Truncate
        if len(ids) > self.block_size:
            ids = ids[:self.block_size]
        else:
            ids = ids + [self.tokenizer.word_to_id.get("<PAD>", 0)] * (self.block_size - len(ids))
            
        x = torch.tensor(ids[:-1], dtype=torch.long)
        y = torch.tensor(ids[1:], dtype=torch.long)
        
        return x, y

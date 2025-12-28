import torch
from torch.utils.data import Dataset
from model.config import ModelConfig
from model.tokenizer import SimpleTokenizer

class TextDataset(Dataset):
    def __init__(self, text: str, tokenizer: SimpleTokenizer, config: ModelConfig):
        self.data = tokenizer.encode(text)
        self.block_size = config.block_size

    def __len__(self):
        return len(self.data) - self.block_size

    def __getitem__(self, idx):
        # Grab a chunk of (block_size + 1) characters
        chunk = self.data[idx : idx + self.block_size + 1]
        x = chunk[:-1]
        y = chunk[1:]
        return x, y

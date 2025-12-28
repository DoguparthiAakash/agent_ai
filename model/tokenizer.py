import torch

class SimpleTokenizer:
    def __init__(self):
        self.chars = []
        self.stoi = {}
        self.itos = {}
        self.vocab_size = 0

    def train(self, text: str):
        """Builds vocabulary from text."""
        self.chars = sorted(list(set(text)))
        self.vocab_size = len(self.chars)
        self.stoi = {ch: i for i, ch in enumerate(self.chars)}
        self.itos = {i: ch for i, ch in enumerate(self.chars)}
        print(f"Tokenizer trained. Vocab size: {self.vocab_size}")

    def encode(self, text: str) -> torch.Tensor:
        """Encodes a string into a tensor of integers."""
        if not self.stoi:
            raise ValueError("Tokenizer not trained yet!")
        encoded = [self.stoi[c] for c in text if c in self.stoi] # Gracefully skip unknown chars for now
        return torch.tensor(encoded, dtype=torch.long)

    def decode(self, indices: torch.Tensor) -> str:
        """Decodes a tensor of integers back to a string."""
        if not self.itos:
            raise ValueError("Tokenizer not trained yet!")
        if isinstance(indices, torch.Tensor):
            indices = indices.tolist()
        return ''.join([self.itos[i] for i in indices])

    def save(self, path: str):
        # Implementation for saving vocab could go here
        pass

    def load(self, path: str):
        # Implementation for loading vocab could go here
        pass

from dataclasses import dataclass

@dataclass
class ModelConfig:
    vocab_size: int = 5004  # 5000 Words + 4 Specials
    batch_size: int = 32
    block_size: int = 128   # Words carry more info, so 128 words is a lot of context
    n_embd: int = 384       # Increased embedding for word nuances
    n_head: int = 12
    n_layer: int = 12
    dropout: float = 0.1
    learning_rate: float = 3e-4 # Lower LR for larger embeddings
    device: str = 'cpu'

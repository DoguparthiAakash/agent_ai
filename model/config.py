from dataclasses import dataclass

@dataclass
class ModelConfig:
    vocab_size: int = 5004  # 5000 Words + 4 Specials
    batch_size: int = 32    # Reduced to 32 for better responsiveness on RTX 4060
    block_size: int = 512   # Doubled context (512 Words)
    n_embd: int = 768       # Doubled embedding size
    n_head: int = 16        # More attention heads
    n_layer: int = 24       # Deeper network (24 layers)
    dropout: float = 0.1
    learning_rate: float = 3e-4 # Lower LR for larger embeddings
    device: str = 'cpu'

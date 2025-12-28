from dataclasses import dataclass

@dataclass
class ModelConfig:
    vocab_size: int = 65  # Default for char-level
    batch_size: int = 32
    block_size: int = 64  # Reduced context for CPU
    n_embd: int = 128     # Reduced embedding for CPU
    n_head: int = 4       # Reduced heads
    n_layer: int = 4      # Reduced layers
    dropout: float = 0.2
    learning_rate: float = 1e-3 # Slightly higher LR for smaller model
    device: str = 'cpu'   # Default to CPU explicitly for safety, though code checks availability

from dataclasses import dataclass

@dataclass
class ModelConfig:
    vocab_size: int = 5004  # 5000 Words + 4 Specials
    batch_size: int = 16    # Reduced to prevent OOM on RTX 4060
    block_size: int = 256   # Original context
    n_embd: int = 384       # Original embedding size
    n_head: int = 12        # Original heads
    n_layer: int = 12       # Original layers
    dropout: float = 0.1
    learning_rate: float = 3e-4 # Lower LR for larger embeddings
    device: str = 'cpu'

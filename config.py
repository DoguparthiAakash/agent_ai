"""Central configuration for the agent_ai code model."""

import os

try:
    import torch
    torch_available = torch.cuda.is_available()
    DEVICE = "cuda" if torch_available else "cpu"
except ImportError:
    DEVICE = "cpu"

# --- Paths ---
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
CHECKPOINT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "checkpoints")
TOKENIZER_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tokenizer.json")

CODE_EXTENSIONS = (
    ".py", ".js", ".ts", ".jsx", ".tsx", ".go", ".rs", ".c", ".h", ".cpp",
    ".java", ".rb", ".php", ".sh", ".sql", ".swift", ".kt", ".cs",
)

# --- Tokenizer ---
VOCAB_SIZE = 2048          # BPE vocab size (byte-level fallback covers any language)

# --- Model architecture (nano scale; scale up for real training) ---
BLOCK_SIZE = 512           # context length in tokens
N_LAYER = 6
N_HEAD = 6
N_EMBD = 384
DROPOUT = 0.1
BIAS = False               # no bias in Linears/LayerNorm (like GPT-2 mods)

# --- Training ---
BATCH_SIZE = 16
MAX_ITERS = 5000
EVAL_INTERVAL = 250
EVAL_ITERS = 20
LEARNING_RATE = 3e-4
WEIGHT_DECAY = 0.1
GRAD_CLIP = 1.0
WARMUP_ITERS = 200
LR_DECAY_ITERS = MAX_ITERS  # cosine decay over the whole run
MIN_LR = LEARNING_RATE / 10
GRAD_ACCUM_STEPS = 1
SEED = 1337


def parameter_count() -> int:
    """Approximate parameter count of the configured architecture."""
    d, L = N_EMBD, N_LAYER
    per_layer = (
        4 * d * d        # attention qkvo
        + 8 * d * d      # MLP (4d expansion, both linears)
        + 2 * d          # 2 layernorms
    )
    return L * per_layer + VOCAB_SIZE * d + BLOCK_SIZE * d

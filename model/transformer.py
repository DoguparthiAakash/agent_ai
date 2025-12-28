import torch
import torch.nn as nn
from torch.nn import functional as F
from model.config import ModelConfig

class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def _norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x):
        output = self._norm(x.float()).type_as(x)
        return output * self.weight

def precompute_freqs_cis(dim: int, end: int, theta: float = 10000.0):
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2)[: (dim // 2)].float() / dim))
    t = torch.arange(end, device=freqs.device)
    freqs = torch.outer(t, freqs).float()
    freqs_cis = torch.polar(torch.ones_like(freqs), freqs)
    return freqs_cis

def reshape_for_broadcast(freqs_cis, x):
    ndim = x.ndim
    assert 0 <= 1 < ndim
    shape = [d if i == 1 or i == ndim - 1 else 1 for i, d in enumerate(x.shape)]
    return freqs_cis.view(*shape)

def apply_rotary_emb(xq, xk, freqs_cis):
    xq_ = torch.view_as_complex(xq.float().reshape(*xq.shape[:-1], -1, 2))
    xk_ = torch.view_as_complex(xk.float().reshape(*xk.shape[:-1], -1, 2))
    freqs_cis = reshape_for_broadcast(freqs_cis, xq_)
    xq_out = torch.view_as_real(xq_ * freqs_cis).flatten(3)
    xk_out = torch.view_as_real(xk_ * freqs_cis).flatten(3)
    return xq_out.type_as(xq), xk_out.type_as(xk)

class Head(nn.Module):
    """ one head of self-attention """

    def __init__(self, config: ModelConfig, head_size: int):
        super().__init__()
        self.key = nn.Linear(config.n_embd, head_size, bias=False)
        self.query = nn.Linear(config.n_embd, head_size, bias=False)
        self.value = nn.Linear(config.n_embd, head_size, bias=False)
        # Rotary embeddings handles position, so no mask registration needed like standard? 
        # Actually causal mask is still needed.
        self.register_buffer('tril', torch.tril(torch.ones(config.block_size, config.block_size)))
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x, freqs_cis=None):
        B, T, C = x.shape
        k = self.key(x)   # (B, T, head_size)
        q = self.query(x) # (B, T, head_size)

        # Apply RoPE if provided
        if freqs_cis is not None:
             # q, k need to be reshaped to apply rope? 
             # Our RoPE impl expects specific shape or we just pass them.
             # Ideally RoPE is applied inside MultiHead to allow broadcasting across heads clearly.
             # But here we are single head class.
             # Let's delegate RoPE application to MultiHeadAttention for efficiency or do it here.
             pass

        # compute attention scores ("affinities")
        wei = q @ k.transpose(-2, -1) * C**-0.5 # (B, T, head_size) @ (B, head_size, T) -> (B, T, T)
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf')) # (B, T, T)
        wei = F.softmax(wei, dim=-1) # (B, T, T)
        wei = self.dropout(wei)
        
        v = self.value(x)
        out = wei @ v 
        return out

# Re-implementing MultiHeadAttention to handle RoPE correctly across heads
class MultiHeadAttention(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.n_head = config.n_head
        self.head_dim = config.n_embd // config.n_head
        
        self.wq = nn.Linear(config.n_embd, config.n_head * self.head_dim, bias=False)
        self.wk = nn.Linear(config.n_embd, config.n_head * self.head_dim, bias=False)
        self.wv = nn.Linear(config.n_embd, config.n_head * self.head_dim, bias=False)
        self.wo = nn.Linear(config.n_head * self.head_dim, config.n_embd, bias=False)
        
        self.dropout = nn.Dropout(config.dropout)
        
        # Causal mask
        self.register_buffer('mask', torch.tril(torch.ones(config.block_size, config.block_size))
                                        .view(1, 1, config.block_size, config.block_size))

    def forward(self, x, freqs_cis=None):
        B, T, C = x.shape
        
        xq = self.wq(x).view(B, T, self.n_head, self.head_dim)
        xk = self.wk(x).view(B, T, self.n_head, self.head_dim)
        xv = self.wv(x).view(B, T, self.n_head, self.head_dim)
        
        # Apply RoPE
        if freqs_cis is not None:
            # Reshape for RoPE: (B, T, n_head, head_dim) -> (B, T, n_head, head_dim)
            # Actually our helper expects (seq_len, batch, head_dim), let's adjust or use as is?
            # Our helper `apply_rotary_emb` assumes standard broadcasting.
            # Let's match shapes.
            xq, xk = apply_rotary_emb(xq, xk, freqs_cis=freqs_cis[:T])

        # Transpose for attention: (B, n_head, T, head_dim)
        xq = xq.transpose(1, 2)
        xk = xk.transpose(1, 2)
        xv = xv.transpose(1, 2)
        
        # Attention
        scores = torch.matmul(xq, xk.transpose(2, 3)) / (self.head_dim ** 0.5)
        scores = scores.masked_fill(self.mask[:, :, :T, :T] == 0, float('-inf'))
        scores = F.softmax(scores, dim=-1)
        scores = self.dropout(scores)
        
        output = torch.matmul(scores, xv) # (B, n_head, T, head_dim)
        output = output.transpose(1, 2).contiguous().view(B, T, -1)
        
        return self.wo(output)

class FeedForward(nn.Module):
    """ SwiGLU variant """
    def __init__(self, config: ModelConfig):
        super().__init__()
        # SwiGLU typically has 3 projections: gate, val, out
        # Hidden dim is usually 4*d_model or 8/3 * d_model
        hidden_dim = int(2 * 4 * config.n_embd / 3) 
        hidden_dim = 256 * ((hidden_dim + 256 - 1) // 256) # Round to multiple of 256

        self.w1 = nn.Linear(config.n_embd, hidden_dim, bias=False) # Gate
        self.w2 = nn.Linear(hidden_dim, config.n_embd, bias=False) # Out
        self.w3 = nn.Linear(config.n_embd, hidden_dim, bias=False) # Val
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        return self.dropout(self.w2(F.silu(self.w1(x)) * self.w3(x)))

class Block(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.attention = MultiHeadAttention(config)
        self.feed_forward = FeedForward(config)
        self.attention_norm = RMSNorm(config.n_embd)
        self.ffn_norm = RMSNorm(config.n_embd)

    def forward(self, x, freqs_cis):
        h = x + self.attention(self.attention_norm(x), freqs_cis)
        out = h + self.feed_forward(self.ffn_norm(h))
        return out

class GPT(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.token_embedding_table = nn.Embedding(config.vocab_size, config.n_embd)
        # Position embedding is removed for RoPE (except usually we don't need learned ones with RoPE)
        
        self.layers = nn.ModuleList([Block(config) for _ in range(config.n_layer)])
        self.norm = RMSNorm(config.n_embd)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        # Precompute RoPE frequencies
        self.freqs_cis = precompute_freqs_cis(
            config.n_embd // config.n_head, 
            config.block_size * 2 # Standard practice to compute a bit more
        )

        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        device = idx.device

        # Update freqs_cis device if needed
        if self.freqs_cis.device != device:
             self.freqs_cis = self.freqs_cis.to(device)

        x = self.token_embedding_table(idx) # (B,T,C)
        
        # Pass RoPE freqs
        freqs_cis = self.freqs_cis[:T]

        for layer in self.layers:
            x = layer(x, freqs_cis)
            
        x = self.norm(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            B, T, C = logits.shape
            logits = logits.view(B*T, C)
            targets = targets.view(B*T)
            loss = F.cross_entropy(logits, targets)

        return logits, loss

    def generate(self, idx, max_new_tokens):
        # idx is (B, T)
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.config.block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :]
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
        return idx

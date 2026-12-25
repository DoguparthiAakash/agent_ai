"""Decoder-only transformer (pre-norm GPT) — the standard architecture used by
real code LLMs (GPT-2/3, StarCoder, CodeGen), scaled down."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

import config


class CausalSelfAttention(nn.Module):
    def __init__(self):
        super().__init__()
        assert config.N_EMBD % config.N_HEAD == 0
        self.qkv = nn.Linear(config.N_EMBD, 3 * config.N_EMBD, bias=config.BIAS)
        self.proj = nn.Linear(config.N_EMBD, config.N_EMBD, bias=config.BIAS)
        self.attn_dropout = nn.Dropout(config.DROPOUT)
        self.resid_dropout = nn.Dropout(config.DROPOUT)
        self.n_head = config.N_HEAD
        self.n_embd = config.N_EMBD

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(self.n_embd, dim=2)
        # reshape to (B, n_head, T, head_dim)
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2)

        # scaled dot-product attention with causal mask (Flash Attention when available)
        y = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=None,
            dropout_p=config.DROPOUT if self.training else 0.0,
            is_causal=True,
        )
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_dropout(self.proj(y))


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(config.N_EMBD, 4 * config.N_EMBD, bias=config.BIAS)
        self.proj = nn.Linear(4 * config.N_EMBD, config.N_EMBD, bias=config.BIAS)
        self.dropout = nn.Dropout(config.DROPOUT)

    def forward(self, x):
        return self.dropout(self.proj(F.gelu(self.fc(x))))


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln1 = nn.LayerNorm(config.N_EMBD, bias=config.BIAS)
        self.attn = CausalSelfAttention()
        self.ln2 = nn.LayerNorm(config.N_EMBD, bias=config.BIAS)
        self.mlp = MLP()

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class GPT(nn.Module):
    def __init__(self, vocab_size: int):
        super().__init__()
        self.vocab_size = vocab_size
        self.tok_emb = nn.Embedding(vocab_size, config.N_EMBD)
        self.pos_emb = nn.Embedding(config.BLOCK_SIZE, config.N_EMBD)
        self.drop = nn.Dropout(config.DROPOUT)
        self.blocks = nn.ModuleList([Block() for _ in range(config.N_LAYER)])
        self.ln_f = nn.LayerNorm(config.N_EMBD, bias=config.BIAS)
        self.head = nn.Linear(config.N_EMBD, vocab_size, bias=False)
        # weight tying
        self.head.weight = self.tok_emb.weight
        self.apply(self._init_weights)
        # scaled init on residual projections (GPT-2 recipe)
        for pn, p in self.named_parameters():
            if pn.endswith("proj.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * config.N_LAYER))

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        assert T <= config.BLOCK_SIZE, f"sequence {T} exceeds block size {config.BLOCK_SIZE}"
        pos = torch.arange(T, device=idx.device)
        x = self.drop(self.tok_emb(idx) + self.pos_emb(pos))
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)

        if targets is not None:
            logits = self.head(x)
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1
            )
            return logits, loss
        logits = self.head(x[:, -1:, :])  # only last position needed for generation
        return logits, None

    def num_params(self):
        return sum(p.numel() for p in self.parameters())

    @torch.no_grad()
    def generate(self, idx, max_new_tokens: int, temperature: float = 0.8, top_k: int = 50):
        self.eval()
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -config.BLOCK_SIZE:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / temperature
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float("inf")
            probs = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, next_id), dim=1)
        return idx

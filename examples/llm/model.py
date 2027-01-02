"""A decoder-only language model of about one billion parameters, in plain PyTorch.

The architecture is the one of Llama (RMSNorm, rotary positions, grouped-query attention, SwiGLU) and the sizes
are those of TinyLlama-1.1B. The tokens are bytes: there is no tokenizer to download, and the vocabulary of 256
takes the model from 1.10 to 0.97 billion parameters.

The same forward pass serves training (whole sequences, causal attention) and generation (a cache of keys and
values, written at positions given by a tensor). Because nothing in generation depends on numbers held by
Python, a step of decoding can be captured in a CUDA graph.
"""
import math
from dataclasses import dataclass, replace

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class Config:
    vocab: int = 256
    dim: int = 2048
    layers: int = 22
    heads: int = 32
    kv_heads: int = 4
    ffn: int = 5632
    max_len: int = 2048
    theta: float = 10000.0
    eps: float = 1e-5

    @property
    def head_dim(self):
        return self.dim // self.heads


# '1b' is the model of the example; 'tiny' has the same structure and runs on a processor, for checks.
SIZES = {'1b': Config(), 'tiny': replace(Config(), dim=128, layers=2, heads=8, kv_heads=2, ffn=352, max_len=1024)}


def rotate(x, cos, sin):
    """Rotary positions on x [batch, heads, time, head_dim]; cos and sin are [time, head_dim / 2]."""
    a, b = x.float().unflatten(-1, (-1, 2)).unbind(-1)
    return torch.stack((a * cos - b * sin, a * sin + b * cos), -1).flatten(-2).type_as(x)


class Attention(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.h, self.kvh, self.hd = c.heads, c.kv_heads, c.head_dim
        self.q = nn.Linear(c.dim, c.dim, bias=False)
        self.kv = nn.Linear(c.dim, 2 * c.kv_heads * c.head_dim, bias=False)
        self.o = nn.Linear(c.dim, c.dim, bias=False)

    def forward(self, x, cos, sin, cache=None, where=None, mask=None):
        B, T, _ = x.shape
        rep = self.h // self.kvh
        q = rotate(self.q(x).view(B, T, self.h, self.hd).transpose(1, 2), cos, sin)
        k, v = self.kv(x).view(B, T, 2, self.kvh, self.hd).permute(2, 0, 3, 1, 4)
        k = rotate(k, cos, sin)
        if cache is None:
            # Training: every head of a group reads the same keys.
            k, v = (t[:, :, None].expand(B, self.kvh, rep, T, self.hd).reshape(B, self.h, T, self.hd) for t in (k, v))
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            # Generation: write the new keys where they belong, then let the queries of a group read the cache of
            # the group as more rows, instead of copying the cache once for each head.
            kc, vc = cache
            kc.index_copy_(2, where, k)
            vc.index_copy_(2, where, v)
            q = q.reshape(B, self.kvh, rep * T, self.hd)
            y = F.scaled_dot_product_attention(q, kc, vc, attn_mask=mask.repeat(rep, 1)).reshape(B, self.h, T, self.hd)
        return self.o(y.transpose(1, 2).reshape(B, T, -1))


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.eps = c.eps
        self.n1, self.n2 = nn.Parameter(torch.ones(c.dim)), nn.Parameter(torch.ones(c.dim))
        self.attn = Attention(c)
        self.up = nn.Linear(c.dim, 2 * c.ffn, bias=False)
        self.down = nn.Linear(c.ffn, c.dim, bias=False)

    def forward(self, x, cos, sin, cache=None, where=None, mask=None):
        x = x + self.attn(F.rms_norm(x, x.shape[-1:], self.n1, self.eps), cos, sin, cache, where, mask)
        gate, up = self.up(F.rms_norm(x, x.shape[-1:], self.n2, self.eps)).chunk(2, -1)
        return x + self.down(F.silu(gate) * up)


class Model(nn.Module):
    def __init__(self, c, checkpointing=False):
        super().__init__()
        self.config, self.checkpointing = c, checkpointing
        self.embed = nn.Embedding(c.vocab, c.dim)
        self.blocks = nn.ModuleList(Block(c) for _ in range(c.layers))
        self.norm = nn.Parameter(torch.ones(c.dim))
        self.head = nn.Linear(c.dim, c.vocab, bias=False)
        self.make_buffers()
        self.reset_parameters()

    def make_buffers(self, device=None):
        """Tables of positions, in single precision whatever the type of the weights. Not saved with them, so a
        model built on the meta device and moved with to_empty must make them again."""
        c = self.config
        angles = torch.outer(torch.arange(c.max_len, dtype=torch.float32, device=device),
                             c.theta ** (-torch.arange(0, c.head_dim, 2, dtype=torch.float32, device=device) / c.head_dim))
        self.register_buffer('cos', angles.cos(), persistent=False)
        self.register_buffer('sin', angles.sin(), persistent=False)
        self.register_buffer('positions', torch.arange(c.max_len, device=device), persistent=False)

    def reset_parameters(self):
        residual = 0.02 / math.sqrt(2 * self.config.layers)
        for name, p in self.named_parameters():
            if p.dim() == 2:
                nn.init.normal_(p, 0, residual if name.endswith(('attn.o.weight', 'down.weight')) else 0.02)

    def forward(self, tokens, cache=None, where=None):
        """tokens [batch, time]. Without cache, the positions are 0, 1, ...; with it, those in where [time]."""
        x = self.embed(tokens)
        if cache is None:
            T = tokens.shape[1]
            cos, sin, mask = self.cos[:T], self.sin[:T], None
        else:
            cos, sin = self.cos[where], self.sin[where]
            length = cache[0][0].shape[2]
            mask = self.positions[None, :length] <= where[:, None]  # a query sees the keys up to its position
        for i, b in enumerate(self.blocks):
            if self.checkpointing and self.training:
                x = torch.utils.checkpoint.checkpoint(b, x, cos, sin, use_reentrant=False)
            else:
                x = b(x, cos, sin, None if cache is None else cache[i], where, mask)
        return self.head(F.rms_norm(x, x.shape[-1:], self.norm, self.config.eps))


def parameters(model):
    return sum(p.numel() for p in model.parameters())

"""Multi-head causal self-attention.

All heads are computed together. Each projection (query, key, value) is a
single matrix covering every head, and the heads are split out of its output
by a reshape. One scaled_dot_product_attention call then handles all heads at
once, with the head dimension riding along as batch.

This keeps the work in a few large matmuls instead of many small ones. A
(batch*seq, n_embd) @ (n_embd, head_size) product per head is far too small to
occupy a GPU, so computing heads separately leaves the card idle between
kernel launches.

How to safely change parameters:
- head_size (per-head width) is independent of n_embd/n_head. The projections
  map n_embd -> num_heads*head_size, and proj maps num_heads*head_size back to
  n_embd, so num_heads*head_size does NOT need to equal n_embd.
- block_size is accepted for signature compatibility but not used. Causal
  masking comes from is_causal=True, so no mask buffer is stored.
- num_heads should stay small enough that num_heads*head_size doesn't blow up
  the proj layer's parameter count (it scales linearly with that product).
"""

import torch.nn as nn
from torch.nn import functional as F


class MultiHeadAttention(nn.Module):
    def __init__(self, num_heads, head_size, n_embd, block_size=None):
        super().__init__()
        self.num_heads = num_heads
        self.head_size = head_size

        # One matrix per projection covering every head.
        inner = num_heads * head_size
        self.query = nn.Linear(n_embd, inner, bias=False)
        self.key = nn.Linear(n_embd, inner, bias=False)
        self.value = nn.Linear(n_embd, inner, bias=False)

        # concat width = num_heads * head_size, independent of n_embd
        self.proj = nn.Linear(inner, n_embd)

    def forward(self, x):
        B, T, C = x.shape

        # (B, T, inner) -> (B, T, heads, head_size) -> (B, heads, T, head_size)
        # Both view and transpose only reinterpret the tensor, so splitting
        # the heads out costs nothing.
        q = self.query(x).view(B, T, self.num_heads, self.head_size).transpose(1, 2)
        k = self.key(x).view(B, T, self.num_heads, self.head_size).transpose(1, 2)
        v = self.value(x).view(B, T, self.num_heads, self.head_size).transpose(1, 2)

        # Scales by 1/sqrt(head_size) and applies the causal mask internally.
        # Where a fused backend exists it never materialises the (B, heads, T, T)
        # attention matrix; where none does it falls back to the same maths as
        # the explicit implementation, so this is never worse.
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)

        # back to (B, T, inner) for the output projection
        out = out.transpose(1, 2).contiguous().view(B, T, self.num_heads * self.head_size)

        return self.proj(out)

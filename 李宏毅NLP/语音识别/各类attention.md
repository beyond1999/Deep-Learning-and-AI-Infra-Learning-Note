# 各类attention

下面用**一张“对齐计算图”**把三种 Attention（**Self / Cross / Masked(Self)**）一次性放在同一个框架里。你只需要盯住一件事：**Q、K、V 分别从哪里来，以及是否加 Mask**。

------

## 三种 Attention 对齐计算图（同一套算子，不同数据流）

```
                    ┌──────────────────────────────────────────────┐
                    │                 Input tensors                │
                    └──────────────────────────────────────────────┘

   (A) Self-Attention                (B) Cross-Attention              (C) Masked Self-Attention
   (Encoder SA / BERT SA)            (Decoder Cross-Attn)             (Decoder Causal SA / GPT)

   X ∈ R[B,T,D]                      Xq ∈ R[B,Tq,D]                  X ∈ R[B,T,D]
   (same sequence)                   (decoder states)                (same sequence)

        │                                   │                               │
        │ Linear projections                │ Linear projections            │ Linear projections
        ▼                                   ▼                               ▼
   Q = XWq                              Q = XqWq                        Q = XWq
   K = XWk                              K = XkvWk                       K = XWk
   V = XWv                              V = XkvWv                       V = XWv
        │                                   │                               │
        │                                   │                               │
        ├───────────────┐                   ├───────────────┐               ├───────────────┐
        │               │                   │               │               │               │
        ▼               ▼                   ▼               ▼               ▼               ▼
   S = QKᵀ / √d      (scores)          S = QKᵀ / √d      (scores)      S = QKᵀ / √d      (scores)
        │                                   │                               │
        │ softmax over last dim             │ softmax over last dim         │ add causal mask then softmax
        ▼                                   ▼                               ▼
   A = softmax(S)                       A = softmax(S)                  A = softmax(S + M)
        │                                   │                               │
        │ weighted sum                       │ weighted sum                │ weighted sum
        ▼                                   ▼                               ▼
   O = AV                              O = AV                           O = AV
        │                                   │                               │
        └────→ (optional) output proj        └────→ (optional) output proj  └────→ (optional) output proj
```

------

## 关键对齐点（你只要记这三行）

### 1) Self-Attention（自注意力）

- **Q = XWq，K = XWk，V = XWv**
- **Q/K/V 同源：都来自 X（同一序列）**
- 不一定需要 mask（BERT 通常不做 causal mask）

### 2) Cross-Attention（交叉注意力）

- **Q 来自 decoder：Xq**
- **K/V 来自 encoder：Xkv**
- 本质：decoder 用自己的 query 去“检索”encoder 的信息

### 3) Masked Self-Attention（因果自注意力）

- **Q/K/V 同 Self-Attention**
- 但在 softmax 前加 **causal mask M**，禁止看未来：
  - 位置 i 只能看 ≤ i 的 token

------

## Mask 长什么样（因果 Mask 的矩阵直观）

对长度 T=5 的序列，S 是 [T,T] 分数矩阵：

```
S(i,j) 表示第 i 个位置对第 j 个位置的注意力分数

causal mask M：未来位置设为 -∞
      j=0  1   2   3   4
i=0   0  -∞  -∞  -∞  -∞
i=1   0   0  -∞  -∞  -∞
i=2   0   0   0  -∞  -∞
i=3   0   0   0   0  -∞
i=4   0   0   0   0   0
```

softmax(S + M) 后，上三角（未来）概率就是 0。

------

## 一句工程化总结（便于你写代码时不犯错）

- **Self-Attn**：`attn(Q(X), K(X), V(X))`
- **Cross-Attn**：`attn(Q(X_dec), K(X_enc), V(X_enc))`
- **Masked Self-Attn**：`attn(Q(X), K(X), V(X), mask=causal)`

------

如果你愿意，我可以在同一个对齐框架下继续补上两件“真正落地”的东西（不问你问题，直接给）：

1. **三种 attention 的张量形状标注**（B,T,D / head 维度怎么拆）
2. **最小可运行 PyTorch 代码**：一个模块里用参数切换 Self/Cross/Masked 三种模式（含 mask 构造与 batch 兼容）。

---

下面给你一个**最小可运行的 GPT Attention Block**（单层、含 causal mask、支持 KV cache），代码尽量贴近工业写法但保持简洁。你可以直接复制到一个 `gpt_attn.py` 里跑。

> 你将得到：
>
> - Multi-Head Causal Self-Attention（GPT 核心）
> - causal mask（buffer 预注册，避免每次重建）
> - 推理用 KV cache（可选）
> - 形状严格注释，方便你对齐概念

------

```python
import math
from dataclasses import dataclass
from typing import Optional, Tuple, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class KVCache:
    # k, v: [B, n_head, T_cache, head_dim]
    k: torch.Tensor
    v: torch.Tensor


class CausalSelfAttention(nn.Module):
    """
    Minimal GPT-style Multi-Head Causal Self-Attention.

    Input:
      x: [B, T, D]
    Output:
      y: [B, T, D]
    """

    def __init__(self, d_model: int, n_head: int, max_seq_len: int, attn_dropout: float = 0.0, resid_dropout: float = 0.0):
        super().__init__()
        assert d_model % n_head == 0, "d_model must be divisible by n_head"
        self.d_model = d_model
        self.n_head = n_head
        self.head_dim = d_model // n_head
        self.max_seq_len = max_seq_len

        # One projection for QKV (common GPT optimization)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=True)
        self.proj = nn.Linear(d_model, d_model, bias=True)

        self.attn_dropout = nn.Dropout(attn_dropout)
        self.resid_dropout = nn.Dropout(resid_dropout)

        # Precompute causal mask (lower triangular)
        # shape: [1, 1, max_seq_len, max_seq_len] to broadcast over B and heads
        mask = torch.tril(torch.ones(max_seq_len, max_seq_len, dtype=torch.bool))
        self.register_buffer("causal_mask", mask.view(1, 1, max_seq_len, max_seq_len), persistent=False)

    def _shape_qkv(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, D = x.shape
        qkv = self.qkv(x)  # [B, T, 3D]
        q, k, v = qkv.split(D, dim=-1)  # each [B, T, D]

        # -> [B, n_head, T, head_dim]
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        return q, k, v

    def forward(
        self,
        x: torch.Tensor,
        kv_cache: Optional[KVCache] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[KVCache]]:
        """
        If kv_cache is provided, we append new K/V to cache for incremental decoding.
        For training (full sequence), kv_cache should be None and use_cache False.

        Returns:
          y: [B, T, D]
          new_cache: KVCache or None
        """
        B, T, D = x.shape
        assert D == self.d_model

        q, k, v = self._shape_qkv(x)  # each [B, n_head, T, head_dim]

        # ----- KV cache logic (for autoregressive inference) -----
        if kv_cache is not None:
            # append on sequence dimension
            # cached: [B, n_head, T_cache, head_dim]
            k = torch.cat([kv_cache.k, k], dim=2)
            v = torch.cat([kv_cache.v, v], dim=2)

        T_k = k.size(2)  # total key length (cache + current)

        new_cache = KVCache(k=k, v=v) if use_cache else None

        # ----- scaled dot-product attention with causal mask -----
        # att: [B, n_head, T, T_k]
        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)

        # Build causal mask slice:
        # For full training: T_k == T, and we use [T, T]
        # For cached inference: T_k >= T. We want each new position i to attend only to <= its absolute position.
        #
        # If using cache, "absolute positions" are last T positions in a longer context.
        # We can mask using a triangular mask on the (T_k x T_k) matrix, then take the last T rows.
        if T_k <= self.max_seq_len:
            base = self.causal_mask[:, :, :T_k, :T_k]  # [1,1,T_k,T_k]
        else:
            raise ValueError(f"T_k={T_k} exceeds max_seq_len={self.max_seq_len}. Increase max_seq_len.")

        # We need mask for query rows corresponding to the last T positions
        # rows: [T_k - T, ..., T_k - 1]
        row_start = T_k - T
        m = base[:, :, row_start:row_start + T, :T_k]  # [1,1,T,T_k]

        # mask out future with -inf
        att = att.masked_fill(~m, float("-inf"))

        att = F.softmax(att, dim=-1)
        att = self.attn_dropout(att)

        # y: [B, n_head, T, head_dim]
        y = att @ v

        # merge heads: [B, T, D]
        y = y.transpose(1, 2).contiguous().view(B, T, D)

        y = self.proj(y)
        y = self.resid_dropout(y)
        return y, new_cache


class GPTBlock(nn.Module):
    """
    Minimal GPT block: LN -> Attn -> residual -> LN -> MLP -> residual
    """

    def __init__(self, d_model: int, n_head: int, max_seq_len: int, mlp_ratio: int = 4, dropout: float = 0.0):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_head, max_seq_len, attn_dropout=dropout, resid_dropout=dropout)
        self.ln2 = nn.LayerNorm(d_model)

        hidden = mlp_ratio * d_model
        self.mlp = nn.Sequential(
            nn.Linear(d_model, hidden),
            nn.GELU(),
            nn.Linear(hidden, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, kv_cache: Optional[KVCache] = None, use_cache: bool = False):
        a, new_cache = self.attn(self.ln1(x), kv_cache=kv_cache, use_cache=use_cache)
        x = x + a
        x = x + self.mlp(self.ln2(x))
        return x, new_cache


# -----------------------------
# quick sanity test
# -----------------------------
def _demo():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)

    B, T, D = 2, 8, 32
    n_head = 4
    max_seq_len = 64

    block = GPTBlock(d_model=D, n_head=n_head, max_seq_len=max_seq_len, dropout=0.0).to(device)
    x = torch.randn(B, T, D, device=device)

    # training-style forward (no cache)
    y, _ = block(x)
    print("train y:", y.shape)

    # incremental decoding with cache: feed tokens one by one
    cache = None
    ys = []
    for t in range(T):
        xt = x[:, t:t+1, :]  # [B, 1, D]
        yt, cache = block(xt, kv_cache=cache, use_cache=True)
        ys.append(yt)
    y_inc = torch.cat(ys, dim=1)
    print("inc y:", y_inc.shape)

    # These won't match exactly due to dropout etc. Here dropout=0 so they should be close.
    print("max abs diff:", (y - y_inc).abs().max().item())


if __name__ == "__main__":
    _demo()
```

------

## 你应该重点盯的 5 个点（写 GPT 必会踩坑的地方）

1. **QKV 的 reshape**
   - `[B, T, D] -> [B, n_head, T, head_dim]`
2. **缩放项**
   - `/ sqrt(head_dim)` 不要漏
3. **mask 的 broadcast 形状**
   - 最稳定的形状是 `[1, 1, T, T_k]`
4. **cache 拼接维度**
   - cache 拼在 **sequence 维度**（dim=2）
5. **cached inference 的 causal mask 行切片**
   - 使用 `T_k x T_k` 下三角，再取最后 `T` 行

------

如果你下一步想把它做成“真正可训的最小 GPT”，我可以直接在这个基础上补齐：

- token embedding + positional embedding
- 多层堆叠、final LN、lm head
- 训练 loss（shifted labels）
- 以及一个最小数据集跑通 overfit（确认实现正确）
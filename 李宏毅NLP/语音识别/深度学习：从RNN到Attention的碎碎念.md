# 深度学习：从RNN到Attention的碎碎念

## 从一个例子开始，带着问题学似乎容易点

从训练一个简单的反转数字list的模型入手

完整模型代码如下：

```
import math
import random
from dataclasses import dataclass
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import time

# -----------------------------
# 1) Toy dataset: reverse a sequence
# -----------------------------
PAD = 0
SOS = 1
EOS = 2

def generate_batch(batch_size=32, min_len=3, max_len=10, vocab_size=50, device="cpu"):
    """
    Generate random sequences x (excluding special tokens),
    target y = reversed(x) with EOS.
    """
    xs, ys, x_lens, y_lens = [], [], [], []
    for _ in range(batch_size):
        L = random.randint(min_len, max_len)
        x = [random.randint(3, vocab_size - 1) for _ in range(L)]
        y = list(reversed(x)) + [EOS]
        xs.append(x)
        ys.append(y)
        x_lens.append(len(x))
        y_lens.append(len(y))

    max_x = max(x_lens)
    max_y = max(y_lens)

    x_pad = torch.full((batch_size, max_x), PAD, dtype=torch.long)
    y_pad = torch.full((batch_size, max_y), PAD, dtype=torch.long)

    for i, (x, y) in enumerate(zip(xs, ys)):
        x_pad[i, :len(x)] = torch.tensor(x, dtype=torch.long)
        y_pad[i, :len(y)] = torch.tensor(y, dtype=torch.long)

    return x_pad.to(device), torch.tensor(x_lens).to(device), y_pad.to(device), torch.tensor(y_lens).to(device)

# -----------------------------
# 2) Bahdanau Attention module
# -----------------------------
class BahdanauAttention(nn.Module):
    """
    e_t^i = v^T tanh(W_s s_t + W_h h^i)
    alpha = softmax(e)
    context = sum alpha_i * h^i
    """
    def __init__(self, enc_dim, dec_dim, attn_dim):
        super().__init__()
        self.W_h = nn.Linear(enc_dim, attn_dim, bias=False)
        self.W_s = nn.Linear(dec_dim, attn_dim, bias=False)
        self.v = nn.Linear(attn_dim, 1, bias=False)

    def forward(self, enc_out, enc_mask, dec_state):
        """
        enc_out: (B, T, enc_dim)
        enc_mask: (B, T) 1 for valid tokens, 0 for PAD
        dec_state: (B, dec_dim)
        """
        # Project
        # (B, T, attn_dim)
        Wh = self.W_h(enc_out)
        # (B, 1, attn_dim)
        Ws = self.W_s(dec_state).unsqueeze(1)

        # Energy: (B, T, 1) -> (B, T)
        e = self.v(torch.tanh(Wh + Ws)).squeeze(-1)

        # Mask PAD positions to -inf so softmax ignores them
        e = e.masked_fill(enc_mask == 0, float("-inf"))

        alpha = F.softmax(e, dim=-1)  # (B, T)
        # Context: (B, 1, T) @ (B, T, enc_dim) -> (B, 1, enc_dim) -> (B, enc_dim)
        context = torch.bmm(alpha.unsqueeze(1), enc_out).squeeze(1)

        return context, alpha

# -----------------------------
# 3) Encoder / Decoder with Attention
# -----------------------------
class Encoder(nn.Module):
    def __init__(self, vocab_size, emb_dim, hid_dim):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=PAD)
        self.gru = nn.GRU(emb_dim, hid_dim, batch_first=True, bidirectional=True)

    def forward(self, x, x_lens):
        # x: (B, T)
        emb = self.emb(x)  # (B, T, emb_dim)

        # pack for efficiency
        packed = nn.utils.rnn.pack_padded_sequence(emb, x_lens.cpu(), batch_first=True, enforce_sorted=False)
        packed_out, h = self.gru(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(packed_out, batch_first=True)  # (B, T, 2*hid_dim)

        return out  # bidirectional outputs only (we'll not use final state here)

class AttnDecoder(nn.Module):
    def __init__(self, vocab_size, emb_dim, enc_dim, dec_dim, attn_dim):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=PAD)
        self.attn = BahdanauAttention(enc_dim=enc_dim, dec_dim=dec_dim, attn_dim=attn_dim)
        self.gru = nn.GRU(emb_dim + enc_dim, dec_dim, batch_first=True)
        self.out = nn.Linear(dec_dim + enc_dim, vocab_size)

    def forward(self, enc_out, enc_mask, y_in):
        """
        Teacher forcing:
        y_in: (B, U) decoder input tokens (e.g., SOS + target[:-1])
        returns logits: (B, U, vocab)
        """
        B, U = y_in.shape
        enc_dim = enc_out.size(-1)

        emb = self.emb(y_in)  # (B, U, emb_dim)

        # initial decoder state = zeros
        dec_state = torch.zeros(1, B, self.gru.hidden_size, device=enc_out.device)  # (1,B,dec_dim)

        logits = []
        attn_weights = []

        for t in range(U):
            # Current input embedding: (B, emb_dim)
            emb_t = emb[:, t, :]

            # Current dec_state: (B, dec_dim)
            s_t = dec_state.squeeze(0)

            # Attention context: (B, enc_dim)
            c_t, alpha_t = self.attn(enc_out, enc_mask, s_t)

            # GRU input: concat(emb_t, c_t) -> (B, emb_dim+enc_dim) -> (B,1, ...)
            gru_in = torch.cat([emb_t, c_t], dim=-1).unsqueeze(1)
            out_t, dec_state = self.gru(gru_in, dec_state)  # out_t: (B,1,dec_dim)

            out_t = out_t.squeeze(1)  # (B, dec_dim)

            # output distribution uses both decoder state and context
            logit_t = self.out(torch.cat([out_t, c_t], dim=-1))  # (B, vocab)
            logits.append(logit_t.unsqueeze(1))
            attn_weights.append(alpha_t.unsqueeze(1))

        return torch.cat(logits, dim=1), torch.cat(attn_weights, dim=1)

# -----------------------------
# 4) Train
# -----------------------------
@dataclass
class Config:
    vocab_size: int = 60
    emb_dim: int = 64
    hid_dim: int = 64
    dec_dim: int = 128
    attn_dim: int = 128
    lr: float = 1e-3
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

def main():
    cfg = Config()
    device = cfg.device
    print("Device:", device)

    encoder = Encoder(cfg.vocab_size, cfg.emb_dim, cfg.hid_dim).to(device)
    # encoder is biGRU => enc_dim = 2*hid_dim
    enc_dim = 2 * cfg.hid_dim
    decoder = AttnDecoder(cfg.vocab_size, cfg.emb_dim, enc_dim, cfg.dec_dim, cfg.attn_dim).to(device)

    optim = torch.optim.Adam(list(encoder.parameters()) + list(decoder.parameters()), lr=cfg.lr)
    loss_fn = nn.CrossEntropyLoss(ignore_index=PAD)

    steps = 1000
    current_time = time.perf_counter()
    for step in range(1, steps + 1):
        x, x_lens, y, y_lens = generate_batch(batch_size=64, vocab_size=cfg.vocab_size, device=device)

        # encoder outputs
        enc_out = encoder(x, x_lens)  # (B, T, enc_dim)

        # mask: 1 for real tokens, 0 for PAD
        enc_mask = (x != PAD).long()

        # decoder input: SOS + y[:-1]
        B, U = y.shape
        y_in = torch.full((B, U), PAD, dtype=torch.long, device=device)
        y_in[:, 0] = SOS
        y_in[:, 1:] = y[:, :-1]

        logits, attn = decoder(enc_out, enc_mask, y_in)  # logits: (B, U, vocab)

        # compute loss against y
        loss = loss_fn(logits.reshape(-1, cfg.vocab_size), y.reshape(-1))

        optim.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(encoder.parameters()) + list(decoder.parameters()), 1.0)
        optim.step()

        if step % 100 == 0:
            print(f"step {step:4d} | loss {loss.item():.4f}")
            print("time usage:", time.perf_counter() - current_time)
            current_time = time.perf_counter()
            print("-------")

    # Quick demo: greedy decode one example and print attention shape
    x, x_lens, y, _ = generate_batch(batch_size=1, vocab_size=cfg.vocab_size, device=device)
    enc_out = encoder(x, x_lens)
    enc_mask = (x != PAD).long()

    # Greedy decode
    max_len = x_lens.item() + 1
    ys = [SOS]
    dec_state = torch.zeros(1, 1, decoder.gru.hidden_size, device=device)
    attn_all = []

    for _ in range(max_len):
        y_in = torch.tensor([[ys[-1]]], device=device)
        emb_t = decoder.emb(y_in).squeeze(1)
        s_t = dec_state.squeeze(0)
        c_t, alpha_t = decoder.attn(enc_out, enc_mask, s_t)
        gru_in = torch.cat([emb_t, c_t], dim=-1).unsqueeze(1)
        out_t, dec_state = decoder.gru(gru_in, dec_state)
        out_t = out_t.squeeze(1)
        logit = decoder.out(torch.cat([out_t, c_t], dim=-1))
        pred = int(logit.argmax(dim=-1).item())
        attn_all.append(alpha_t.detach().cpu())
        ys.append(pred)
        if pred == EOS:
            break

    print("Input x:", x[0].tolist())
    print("Target y:", y[0].tolist())
    print("Pred   y:", ys[1:])
    print("Attention steps:", len(attn_all), "each over T =", x_lens.item())

if __name__ == "__main__":
    print("torch version:", torch.__version__)
    print("cuda available:", torch.cuda.is_available())
    print("cuda device count:", torch.cuda.device_count())
    if torch.cuda.is_available():
        print("current device:", torch.cuda.current_device())
        print("device name:", torch.cuda.get_device_name(0))

    main()

```



generate_batch

---



## 从RNN开始

经典 RNN 的递推公式是：
$$
h_t = f(W_x x_t + W_h h_{t-1} + b)
$$
对应伪代码实现：

```python
h = h0
hs = []
for i in range(T):
    h = rnn(x[i], h)
    hs.append(h)
```

$$
(x_1, x_2, \dots, x_T)
\Rightarrow
(h_1, h_2, \dots, h_T)
$$

rnn()函数即ht = f()这个函数

相当于h1承载x1的讯息 h2承载x1、x2的讯息依次类推

h0表示：**在还没有看到任何输入之前，RNN 的“内部记忆状态”**

* **90% 教程 + 80% 工程代码** 的做法是

```
h0 = torch.zeros(batch_size, hidden_dim)
```

全设置为0，原因：不引入额外先验，所有序列从“无记忆”开始，训练稳定、可控，梯度行为清晰

* 或者设置为**可学习的参数（learnable h0）**

```
h0 = nn.Parameter(torch.zeros(hidden_dim))
```

> “让模型自己学一个‘默认初始记忆’”

适合场景：序列都有相似的起始语境，比如：对话系统、固定格式文本

优点：表达能力更强
缺点：增加参数，可能过拟合，对新分布不稳

* **来自上一个序列（stateful RNN）**

```
h0 = h_last_from_previous_sequence
```

> “当前序列是上一段序列的延续”

典型场景：1. 在线时间序列 2. 流式语音 / 传感器数据 3.强时间连续性建模

**但要非常小心：**需要 `detach()`，否则梯度会跨 batch 爆炸 ; 打乱 batch 会破坏语义



---

encoder 和 decoder



Attention





Bahdanau Attention 和 dot product attention

```python
class BahdanauAttention(nn.Module):
    """
    e_t^i = v^T tanh(W_s s_t + W_h h^i)
    alpha = softmax(e)
    context = sum alpha_i * h^i
    """
    def __init__(self, enc_dim, dec_dim, attn_dim):
        super().__init__()
        self.W_h = nn.Linear(enc_dim, attn_dim, bias=False)
        self.W_s = nn.Linear(dec_dim, attn_dim, bias=False)
        self.v = nn.Linear(attn_dim, 1, bias=False)

    def forward(self, enc_out, enc_mask, dec_state):
        """
        enc_out: (B, T, enc_dim)
        enc_mask: (B, T) 1 for valid tokens, 0 for PAD
        dec_state: (B, dec_dim)
        """
        # Project
        # (B, T, attn_dim)
        Wh = self.W_h(enc_out)
        # (B, 1, attn_dim)
        Ws = self.W_s(dec_state).unsqueeze(1)

        # Energy: (B, T, 1) -> (B, T)
        e = self.v(torch.tanh(Wh + Ws)).squeeze(-1)

        # Mask PAD positions to -inf so softmax ignores them
        e = e.masked_fill(enc_mask == 0, float("-inf"))

        alpha = F.softmax(e, dim=-1)  # (B, T)
        # Context: (B, 1, T) @ (B, T, enc_dim) -> (B, 1, enc_dim) -> (B, enc_dim)
        context = torch.bmm(alpha.unsqueeze(1), enc_out).squeeze(1)

        return context, alpha
```







下面我按“张量形状—数学含义—工程细节—常见坑”的顺序，把你这段 **Bahdanau（Additive）Attention** 逐行拆开讲清楚。你给的实现是标准写法，理解它以后你就能自然对照到 Transformer 的 dot-product attention。

------

## 1) 这段 Attention 在做什么

你可以把它理解为：**解码器在每个时间步 t，去编码器整段输出里“找重点”**。

- 编码器输出：一串向量 (h^1,\dots,h^T)（每个输入 token 一个向量）
- 解码器当前状态：(s_t)（代表“我现在准备生成下一个 token 的语义需求”）
- 注意力要做的事：
  1. 对每个 (h^i) 打分：(e_t^i)（相关性/匹配度）
  2. softmax 得权重：(\alpha_t^i)
  3. 加权求和得到上下文：(c_t=\sum_i \alpha_t^i h^i)

Bahdanau 的关键点是：**打分函数不是点积，而是一个小 MLP（加性 attention）**
[
e_t^i = v^\top \tanh(W_s s_t + W_h h^i)
]

------

## 2) `__init__`：三个线性层分别代表什么

```python
self.W_h = nn.Linear(enc_dim, attn_dim, bias=False)
self.W_s = nn.Linear(dec_dim, attn_dim, bias=False)
self.v   = nn.Linear(attn_dim, 1, bias=False)
```

- `W_h`: 把 encoder 的每个 hidden (h^i \in \mathbb{R}^{enc_dim}) 投影到共享的 attention 空间 (\mathbb{R}^{attn_dim})
- `W_s`: 把 decoder 状态 (s_t \in \mathbb{R}^{dec_dim}) 投影到同一个 (\mathbb{R}^{attn_dim})
- `v`: 把 (\tanh(\cdot)) 后的向量压成一个标量分数 (e_t^i)

为什么要有 `attn_dim`？

- 它是“对齐空间”的维度（alignment space），你可以把它理解成**匹配用的中间语义空间**。
- `attn_dim` 通常比 `enc_dim/dec_dim` 小一些，计算更轻。

`bias=False` 常见但不是必须；设为 True 也能跑，只是标准公式里通常不写 bias。

------

## 3) `forward` 输入输出的语义与形状

```python
enc_out:  (B, T, enc_dim)
enc_mask: (B, T) 1 valid, 0 PAD
dec_state:(B, dec_dim)
```

- `B` batch size
- `T` encoder 序列长度（padding 后对齐）
- `enc_out[b, i]` 就是第 b 个样本第 i 个输入 token 对应的 encoder 表示 (h^i)
- `dec_state[b]` 就是当前 decoder 时间步的状态 (s_t)

输出：

- `context`: (B, enc_dim) 也就是 (c_t)，会喂回 decoder（常见做法是与 decoder state 拼接/做门控）
- `alpha`: (B, T) 注意力权重分布

------

## 4) 逐行解释：投影、打分、mask、softmax、加权求和

### 4.1 编码器输出投影：`Wh`

```python
Wh = self.W_h(enc_out)  # (B, T, attn_dim)
```

这是在做：
[
W_h h^i \quad \text{对每个 } i=1..T
]

PyTorch 的 `nn.Linear` 会自动作用在最后一维，所以 `(B,T,enc_dim)` → `(B,T,attn_dim)`。

直觉：把每个 encoder token 的向量，映射到“注意力比较空间”。

------

### 4.2 解码器状态投影 + 扩维：`Ws`

```python
Ws = self.W_s(dec_state).unsqueeze(1)  # (B, 1, attn_dim)
```

数学上是：
[
W_s s_t
]

为什么 `unsqueeze(1)`？

- 因为你下一步要做 `Wh + Ws`
- `Wh` 是 `(B, T, attn_dim)`
- `Ws` 是 `(B, 1, attn_dim)`
- 这样加法会触发 broadcasting：把 `Ws` 复制到 T 个位置，等价于对每个 (h^i) 都加上同一个 (W_s s_t)。

------

### 4.3 计算能量/打分：`e`

```python
e = self.v(torch.tanh(Wh + Ws)).squeeze(-1)  # (B, T)
```

这一步对应公式：
[
e_t^i = v^\top \tanh(W_h h^i + W_s s_t)
]

拆开看：

- `Wh + Ws`：对每个 i 得到一个 `(attn_dim,)` 的“对齐特征”
- `tanh`：非线性，让模型学到更丰富的匹配模式（这是 additive attention 的核心之一）
- `v(...)`：线性层输出 1 维，相当于做一个点积 (v^\top)（v 被实现为线性层参数）

`e` 最终是 `(B, T)`：每个样本，对每个 encoder token 一个分数。

------

### 4.4 mask padding：让 softmax 忽略 PAD

```python
e = e.masked_fill(enc_mask == 0, float("-inf"))
```

`enc_mask` 里 PAD 是 0，这些位置不应该被关注。
把它们设成 `-inf` 后：

- softmax(-inf) ≈ 0
- 这些位置的权重就被压到 0

这是注意力实现里非常关键的一步。

**工程注意点：**

- 如果某个样本全是 PAD（不太会发生，但 toy 数据可能有 bug），那 e 全是 -inf，softmax 会变 NaN。
- 训练时注意 mask 逻辑要和 PAD token 一致。

------

### 4.5 softmax 得到注意力分布：`alpha`

```python
alpha = F.softmax(e, dim=-1)  # (B, T)
```

[
\alpha_t^i = \text{softmax}(e_t)^i
]

这是一组概率分布：每个样本的 T 个权重加起来为 1。

------

### 4.6 加权求和得到 context：`torch.bmm`

```python
context = torch.bmm(alpha.unsqueeze(1), enc_out).squeeze(1)
```

先看形状：

- `alpha.unsqueeze(1)`：`(B, 1, T)`
- `enc_out`：`(B, T, enc_dim)`
- `bmm`：批量矩阵乘法 `(B,1,T) @ (B,T,enc_dim)` → `(B,1,enc_dim)`
- `squeeze(1)` → `(B, enc_dim)`

数学上是：
[
c_t = \sum_{i=1}^T \alpha_t^i h^i
]

直觉：用 alpha 做“加权平均”，得到一个代表“输入中与当前生成最相关的信息”的向量。

------

## 5) 这段实现等价于 Transformer Attention 的哪一部分？

你可以把它类比成 Transformer 的：

- Query = decoder state (s_t)
- Key/Value = encoder outputs (h^i)

但区别是：

### Bahdanau（Additive）

- score 用 MLP：(\tanh(W_q q + W_k k))
- 适合 RNN seq2seq 时代，短序列也很强

### Transformer（Scaled Dot-Product）

- score 用点积：(\frac{q k^\top}{\sqrt{d}})
- 更适合并行化与大规模训练

------

## 6) 常见坑与改进建议（很实用）

### 坑 1：mask dtype / device 不一致

`enc_mask == 0` 需要 mask 跟 e 在同一 device。

### 坑 2：`-inf` 在 fp16 下可能出问题

有些半精度场景 `-inf` 会导致数值不稳定，可以用一个很小的负数，比如 `-1e4` 或 `-1e9`（取决于 dtype）。

### 坑 3：多头注意力

你这是一头 attention。如果要多头，需要把 `attn_dim` 拆成 `num_heads * head_dim`，并对 head 维度做 reshape，再分别算分数。

------

## 7) 你该如何验证自己真的懂了（最简单的自测）

给你一个很小的例子：

- B=1
- T=4
- enc_mask = [1,1,1,0]

你打印 `alpha`，必须满足：

- `alpha[0,3] == 0`（最后一个 PAD 权重为 0）
- 其余三个加和为 1
- dec_state 改变时，alpha 分布应该明显变化

------

如果你愿意，我可以直接在你这段代码基础上再补两块你最可能卡住的内容：

1. **把它接进一个最小 Seq2Seq Decoder**（context 如何用）
2. **解释 dec_state 具体是什么（GRU/LSTM hidden 的哪一个）以及它与 KV cache 的本质差异**（你最近刚问 KV cache，这个对照会很清晰）









**不敢言善，聊记于此，以待后来。**
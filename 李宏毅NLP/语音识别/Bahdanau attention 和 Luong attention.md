![image-20260105112119228](C:\Users\gofor\AppData\Roaming\Typora\typora-user-images\image-20260105112119228.png)



Teacher Forcing

不论c0训练出来的结果是正确的还是错误的，（正确答案是c，但是问号可能是其他字母），都把c（正确的字母）作为输出

![image-20260105112624922](C:\Users\gofor\AppData\Roaming\Typora\typora-user-images\image-20260105112624922.png)







![image-20260105115020145](C:\Users\gofor\AppData\Roaming\Typora\typora-user-images\image-20260105115020145.png)

下面我把这张图对应的 **两套结构（Bahdanau / Luong）** 都“翻译”为 **PyTorch 的 forward 逐行代码**，并且每一行都标注张量形状与语义。你可以直接复制跑（包含 mask）。

> 约定：
>
> - Encoder 输出：`enc_out` 形状 `(B, Tsrc, Henc)`
> - Decoder 隐状态：`z_t` 形状 `(B, Hdec)`
> - Context：`c_t` 形状 `(B, Henc)`
> - 目标词输入 token：`y_prev` 形状 `(B,)`（上一步已生成的 token id）
> - Encoder mask：`enc_mask` 形状 `(B, Tsrc)`，True=有效位置，False=PAD

------

## 1) Bahdanau（左图）：先算 attention 得到 (c^t)，再用 (c^t) 参与生成 (z^t)

关键结构（对应图左）：

[
c^t = Attn(z^{t-1}, {h^i});\quad z^t = RNN([Emb(y^{t-1}), c^t], z^{t-1});\quad \hat{y}^t = f([z^t, c^t])
]

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class BahdanauAttention(nn.Module):
    """
    Additive attention:
      e_i = v^T tanh(W_h h_i + W_s s)
      alpha = softmax(e)
      c = sum_i alpha_i * h_i
    """
    def __init__(self, henc: int, hdec: int, hattn: int):
        super().__init__()
        self.W_h = nn.Linear(henc, hattn, bias=False)  # (Henc -> Hattn)
        self.W_s = nn.Linear(hdec, hattn, bias=False)  # (Hdec -> Hattn)
        self.v   = nn.Linear(hattn, 1, bias=False)     # (Hattn -> 1)

    def forward(self, enc_out, enc_mask, s_prev):
        """
        enc_out:  (B, Tsrc, Henc)
        enc_mask: (B, Tsrc) bool, True=valid
        s_prev:   (B, Hdec)  # 对应图里的 z^{t-1}
        returns:
          c_t:    (B, Henc)
          alpha:  (B, Tsrc)
        """
        # 1) 预投影 encoder states：Wh(h_i)
        Wh = self.W_h(enc_out)                 # (B, Tsrc, Hattn)

        # 2) 投影 decoder state：Ws(s_prev)
        Ws = self.W_s(s_prev).unsqueeze(1)     # (B, 1, Hattn) -> broadcast 到 Tsrc

        # 3) additive energy：tanh(Wh + Ws)
        e = self.v(torch.tanh(Wh + Ws)).squeeze(-1)  # (B, Tsrc, 1)->(B, Tsrc)

        # 4) mask：PAD 位置设为 -inf，避免 softmax 分到概率
        e = e.masked_fill(~enc_mask, float("-inf"))  # (B, Tsrc)

        # 5) softmax 得到注意力权重 alpha
        alpha = F.softmax(e, dim=-1)          # (B, Tsrc)

        # 6) context：加权求和 sum_i alpha_i * h_i
        c_t = torch.bmm(alpha.unsqueeze(1), enc_out).squeeze(1)  # (B,1,Tsrc)x(B,Tsrc,Henc)->(B,1,Henc)->(B,Henc)

        return c_t, alpha


class BahdanauDecoderStep(nn.Module):
    """
    对应图左：先 attn 得到 c^t，再把 [emb(y^{t-1}), c^t] 喂给 RNN 得到 z^t，
    最后用 [z^t, c^t] 预测 y^t。
    """
    def __init__(self, vocab: int, emb_dim: int, henc: int, hdec: int, hattn: int):
        super().__init__()
        self.emb = nn.Embedding(vocab, emb_dim)

        # 注意：RNN 输入包含 token embedding + context
        self.rnn = nn.GRUCell(input_size=emb_dim + henc, hidden_size=hdec)

        self.attn = BahdanauAttention(henc, hdec, hattn)

        # 输出层：用当前 decoder state + context
        self.out = nn.Linear(hdec + henc, vocab)

    def forward(self, enc_out, enc_mask, z_prev, y_prev):
        """
        enc_out:  (B, Tsrc, Henc)
        enc_mask: (B, Tsrc) bool
        z_prev:   (B, Hdec)  # z^{t-1}
        y_prev:   (B,)       # token id of y^{t-1}
        returns:
          z_t:     (B, Hdec)
          logits:  (B, V)
          c_t:     (B, Henc)
          alpha:   (B, Tsrc)
        """

        # ---- A) Attention block：用 z^{t-1} 去对齐 encoder，得到 c^t ----
        c_t, alpha = self.attn(enc_out, enc_mask, z_prev)     # c_t:(B,Henc), alpha:(B,Tsrc)

        # ---- B) Embedding：取上一步 token 的 embedding ----
        y_emb = self.emb(y_prev)                               # (B, Emb)

        # ---- C) 拼接输入：x_t = [emb(y^{t-1}), c^t] ----
        rnn_in = torch.cat([y_emb, c_t], dim=-1)               # (B, Emb+Henc)

        # ---- D) RNN 状态更新：z^t = GRUCell(x_t, z^{t-1}) ----
        z_t = self.rnn(rnn_in, z_prev)                         # (B, Hdec)

        # ---- E) 输出预测：用 [z^t, c^t] 生成 logits ----
        out_in = torch.cat([z_t, c_t], dim=-1)                 # (B, Hdec+Henc)
        logits = self.out(out_in)                              # (B, V)

        return z_t, logits, c_t, alpha
```

**这段 forward 的每一步**就是图左的：
`Attention -> c^t -> (c^t + y^{t-1}) -> z^t -> output`

------

## 2) Luong（右图）：先用 RNN 生成 (z^t)，再用 (z^t) 做 attention 得到 (c^t)，最后用 ([z^t;c^t]) 输出

关键结构（对应图右）：

[
z^t = RNN(Emb(y^{t-1}), z^{t-1});\quad c^t = Attn(z^t, {h^i});\quad \hat{y}^t = f([z^t, c^t])
]

Luong 常用的 attention 形式是 **dot-product / general**：

- dot：(e_i = z^t \cdot h^i)（要求维度一致或做投影）
- general：(e_i = z^t W h^i)

这里给你一个 **general** 版本（工程上常用、也更稳）。

```python
class LuongAttention(nn.Module):
    """
    Luong 'general' attention:
      e_i = (h_i W) · z_t
      alpha = softmax(e)
      c_t = sum alpha_i * h_i
    """
    def __init__(self, henc: int, hdec: int):
        super().__init__()
        # 把 encoder hidden 投影到 decoder hidden 空间，便于点积
        self.W = nn.Linear(henc, hdec, bias=False)  # (Henc -> Hdec)

    def forward(self, enc_out, enc_mask, z_t):
        """
        enc_out:  (B, Tsrc, Henc)
        enc_mask: (B, Tsrc) bool
        z_t:      (B, Hdec)   # 注意：这里是当前 z^t（区别于 Bahdanau 用 z^{t-1}）
        returns:
          c_t:    (B, Henc)
          alpha:  (B, Tsrc)
        """
        # 1) encoder states 投影到 Hdec：h'_i = W h_i
        enc_proj = self.W(enc_out)                           # (B, Tsrc, Hdec)

        # 2) energy：e_i = h'_i · z_t
        #    bmm: (B,Tsrc,Hdec) x (B,Hdec,1) -> (B,Tsrc,1)->(B,Tsrc)
        e = torch.bmm(enc_proj, z_t.unsqueeze(-1)).squeeze(-1)  # (B, Tsrc)

        # 3) mask PAD
        e = e.masked_fill(~enc_mask, float("-inf"))          # (B, Tsrc)

        # 4) softmax -> alpha
        alpha = F.softmax(e, dim=-1)                         # (B, Tsrc)

        # 5) context = sum alpha_i * h_i（注意：加权的是原始 enc_out，不是 enc_proj）
        c_t = torch.bmm(alpha.unsqueeze(1), enc_out).squeeze(1)  # (B,Henc)

        return c_t, alpha


class LuongDecoderStep(nn.Module):
    """
    对应图右：先 z^t，再 c^t，再 output。
    """
    def __init__(self, vocab: int, emb_dim: int, henc: int, hdec: int):
        super().__init__()
        self.emb = nn.Embedding(vocab, emb_dim)

        # 注意：Luong 这里 RNN 输入只有 token embedding（不喂 context）
        self.rnn = nn.GRUCell(input_size=emb_dim, hidden_size=hdec)

        self.attn = LuongAttention(henc, hdec)

        self.out = nn.Linear(hdec + henc, vocab)

    def forward(self, enc_out, enc_mask, z_prev, y_prev):
        """
        enc_out:  (B, Tsrc, Henc)
        enc_mask: (B, Tsrc) bool
        z_prev:   (B, Hdec)  # z^{t-1}
        y_prev:   (B,)       # y^{t-1}
        returns:
          z_t:     (B, Hdec)
          logits:  (B, V)
          c_t:     (B, Henc)
          alpha:   (B, Tsrc)
        """

        # ---- A) Embedding：y^{t-1} ----
        y_emb = self.emb(y_prev)                           # (B, Emb)

        # ---- B) RNN：先得到当前状态 z^t ----
        z_t = self.rnn(y_emb, z_prev)                      # (B, Hdec)

        # ---- C) Attention：用 z^t 对齐 encoder 得到 c^t ----
        c_t, alpha = self.attn(enc_out, enc_mask, z_t)     # c_t:(B,Henc), alpha:(B,Tsrc)

        # ---- D) 输出预测：用 [z^t, c^t] ----
        out_in = torch.cat([z_t, c_t], dim=-1)             # (B, Hdec+Henc)
        logits = self.out(out_in)                          # (B, V)

        return z_t, logits, c_t, alpha
```

**这段 forward 的每一步**就是图右的：
`(y^{t-1} -> z^t) -> Attention(z^t -> c^t) -> output`

------

## 3) 一眼对照：两者 forward 的“关键差一行”在哪

- **Bahdanau：** `c_t` 出现在 RNN 输入里

  ```python
  c_t = Attn(z_prev)
  z_t = RNN([emb, c_t], z_prev)
  ```

- **Luong：** `c_t` 不进 RNN，只进输出层

  ```python
  z_t = RNN(emb, z_prev)
  c_t = Attn(z_t)
  ```

这就是图中“attention 结果是当前 timestep 用还是下一步用”的本质区别：

- Bahdanau：attention 影响“本步状态怎么生成”
- Luong：attention 只影响“本步输出怎么生成”

------

如果你希望更贴近你前面写过的 `enc_out, enc_mask, dec_state` 风格，我也可以把两套实现都改成同一个接口，并给你一个 `decode_loop()`（teacher forcing / greedy）把整句生成流程跑通。

reversed model

**Masked Self-Attention（GPT）**

**Cross-Attention（Transformer Decoder）**

**KV Cache（推理性能核心）**

**FlashAttention（GPU 友好实现）**

把 **Bahdanau attention 的 forward 过程逐行写成 PyTorch 代码并解释张量维度**

用 **一个具体翻译例子**（比如 “I love you” → “我爱你”）手工走一遍 h、s、α

精准对比 **Bahdanau vs Luong vs Transformer Attention** 的本质差异



**把 encoder + attention + decoder 的 forward 用 PyTorch 完整写一遍（带 shape）**

**对比 RNN encoder vs Transformer encoder，在 attention 下的本质差异**

**用“对齐问题”（机器翻译）从认知角度彻底解释 encoder 为什么必须是“序列”**





把它完整嵌到一个 GRU Encoder-Decoder 中：展示 encoder_h 怎么来、decoder_s 怎么更新、context 怎么参与生成 logits（包括 teacher forcing）。这样你会真正把“attention 插在哪里”这件事掌握住。

用一个**具体翻译例子**（比如 “I love you”）逐步画出 $h_i, s_t, \alpha, c_t$

对比 **Bahdanau / Luong / Transformer**：到底谁在“问”，谁在“答”

把 hidden state 这个概念，**从 RNN 迁移到 Transformer 的 Q/K/V**，帮你真正“打通”
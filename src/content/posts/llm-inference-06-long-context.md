---
title: 06 · 长上下文推理：Context Parallel、SWA 裁剪与线性注意力快照
published: 2026-11-24
description: 梳理 Ring / Ulysses 上下文并行、Sliding Window Attention 裁剪失配与 Bounded Replay，以及混合线性注意力的状态快照机制。
tags: [LLM 推理, 长上下文, Context Parallel, SWA]
category: 大模型推理
draft: false
---

> 配套交互图解：[Qwen3-8B → DeepSeek-V4.1-Flash 模型架构演进剖面图](/demos/model-arch-qwen3-vs-v41.html)

**前置概念**：`RoPE`、`CP`、`SWA`、`CED`、`online softmax`、`KV cache`

按“**长序列显存与算力账本 $\to$ 上下文并行切分（Context Parallelism：AllGather vs Ring Attention） $\to$ 架构级缓存压缩（滑动窗口有界重放 SWA Bounded Replay 与 YoCo） $\to$ 线性注意力/SSM 混合模型的状态快照**”整理。

---

## 一、长上下文的两大物理瓶颈与预算估算

1. **Prefill 阶段 $O(L^2)$ 算力爆炸**：当输入长度 $L$ 从 4K 涨到 128K–256K 时，注意力点积运算量按平方增长，单卡 Prefill 首字耗时达到数十秒。
2. **Decode 阶段 KV Cache 容量与带宽墙**：
   - 以 Qwen3-8B（36 层，GQA 8 个 KV 头，頭维 128，BF16）为例，单 token KV 体积为 `2 × 36 × 8 × 128 × 2B = 144 KiB`。一条 256K 上下文请求独占 **`36 GiB`** 显存，单卡连 2 条并发都装不下，且每步 Decode 都要扫描数十 GB 的历史 KV。

---

## 二、核心机制与工程灵光（合并去重）

### 1. 上下文并行（Context Parallelism，CP）：AllGather vs Ring Attention
当单条序列长到单卡显存装不下或 Prefill 太慢时，沿序列长度维 $L$ 将输入切分到 $P$ 张卡上：
- **负载均衡陷阱（因果掩码三角形）**：在 Causal Mask 下，前半段 token 只需要看很少的前文，而后半段 token 需要看几乎整条序列；若简单按连续区间切分（卡 0 拿前 $L/P$，卡 $P-1$ 拿最后 $L/P$），卡 $P-1$ 的计算量是卡 0 的近 $2P-1$ 倍！必须采用 **Head-Tail 对称交错切分（ZigZag / Striped Mapping，如第 $i$ 块与第 $2P-1-i$ 块配对放同一张卡）**，让每张卡的因果计算面积完全相等。
- **AllGather CP vs Ring Attention**：
  - **Ring Attention**：各卡持有本地 $Q_i$，将 $K_j, V_j$ 分块在环上边传边算（利用 `online softmax` 跨步合并局部 LSE），显存峰值最低，适合超长序列训练与大块 Prefill；
  - **AllGather / 镜像 CP（参考 `DeepInfer` 精读 03 `prepare_cp_mirror.py`）**：在推理 Decode 或特定混合架构下，根据 KV 体积与互联带宽（NVLink vs RoCE）权衡是交换 K/V 还是交换部分激活。

### 2. DeepInfer 架构级减负：SWA 有界重放（Bounded Replay）与跨层 KV 共享（YoCo）
在 DeepInfer 精读 04 中，DeepSeek V4.1 Flash 用两招把长上下文 KV 存储成本压降了 **80% 以上**：
1. **滑动窗口注意力（SWA）的存储困境与有界重放（Bounded Replay）**：
   - SWA 层只需要最近窗口 $W$（如 4K）个位置的 KV；只要请求持续顺序解码，滑出窗口的旧 KV 丢掉即可。
   - **但如果跨轮对话命中了更早的历史前缀（Prefix Cache 回退），SWA 层窗口里的 KV 怎么恢复？** 如果为每个可能回退的位置都存全量 SWA KV，SWA 就退化成了全注意力缓存；通过只存储全注意力层 KV + 在命中恢复时用极小固定窗口做**有界前向重放（Bounded Replay）**重建 SWA 状态，兼顾了任意前缀复用与极低存储开销。
2. **上下文编码器-解码器（CED / YoCo，You Only Cache Once）**：上半部分层（Encoder）正常维护 KV，下半部分层（Decoder）直接跨层共享并交叉读取同一份顶层 KV Cache，使需要持久化和跨机 RDMA 传输的全局 KV 层数直接砍半。

### 3. 混合架构（Linear Attention / GDN / Mamba SSM）的前缀缓存难题
结合 BBuf 推理工程选读 §3 与我们在 `Qwen3.8-27B`（48 层线性注意力 + 16 层全注意力）和 `FEMBA`（双向 Mamba SSM）上的分析：
- **核心矛盾：“文本前缀匹配到了位置 $t$” $\neq$ “模型状态能恢复到位置 $t$”**
  - 标准 Transformer Attention 的 KV Cache 是**按位置独立追加**的数组：前 1,000 个 token 算出的 KV 放在槽位 `0..999`，要回退到第 600 个 token，直接把长度游标改回 `600` 即可（零成本截断）。
  - 但线性注意力（如 GDN、KDA）和状态空间模型（SSM / Mamba）维护的是**固定维度的循环隐状态矩阵 $S_t$（及短卷积 `conv_state`）**——第 $t$ 步的状态 $S_t = A_t S_{t-1} + B_t$ 把之前所有 token 的信息原地覆写揉在了一起，**无法通过简单截断从 $S_{1000}$ 倒推出 $S_{600}$**！
- **工程解法**：
  1. **稀疏状态检查点（State Checkpointing + Replay）**：每隔固定步长（如每 256 或 512 个 token 块边界）存一份低精度状态快照 $S_{256k}$（参考 SGLang PR `#28185` 的 ReplaySSM）；当前缀匹配到位置 $600$ 时，先加载最近的块快照 $S_{512}$，再只对 `512..600` 这 88 个 token 做一次极快的前向补算（Replay）。
  2. **为什么投机解码在循环状态模型上高并发显存吃紧？** 在 `nano-vllm` M7 评估 `Qwen3.8-27B` 时我们算过一笔硬账（`收件箱 11-08 20:16`）：投机解码一次验证 8 个候选位置，一旦中间拒绝，标准 KV Cache 只需退游标，而 48 层线性注意力若要免重算回滚，就得为 `C=64` 的每个候选位置保留独立的状态副本，光循环状态就要吃掉约 **`77 GB`** 显存，单卡直接爆仓！必须改用“只存已确认锚点状态 $S_{\text{anchor}}$ + 接受 $m$ 个词后用小核重滚一步 $m$ 长度状态更新”的设计。

---

## 三、深度阅读与可视化工具

1. **交互可视化与精读笔记**：
   - vLLM Study Group 11 · 长序列上下文并行 · CP-Viz 上下文并行交互可视化
   - DeepInfer 精读 04 · KV 存储与 SWA Bounded Replay
   - BBuf 推理工程选读（§3 缓存命中了为什么还要算）
   - D005 · 智谱 GLM-5.3-Flash 的 KDA 线性注意力 CP 精度修复（`tf32x3`）

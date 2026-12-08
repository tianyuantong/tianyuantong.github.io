---
title: 02 · 注意力计算：Online Softmax、FlashAttention 演进与 GQA 切分盲区
published: 2026-11-20
description: 拆解 Online Softmax、FA1–FA4 演进、GQA 在 Decode 阶段的 SM 利用率盲区与 FlashInfer pack_gqa 提速机制。
tags: [LLM 推理, FlashAttention, GQA]
category: 大模型推理
draft: false
---

**前置概念**：`GQA`、`KV cache`、`memory-bound`、`compute-bound`、`online softmax`、`varlen attention`、`seqlenq_ngroups_swapped`

按“**基础注意力与 KV 演进 $\to$ FlashAttention 分块与 Online Softmax $\to$ 投机验证（$q\_len \gt 1$）下的 GQA 硬件盲区与破局**”的递进顺序，整理注意力计算的核心机制与我们在 M5/M6 实测中抓到的底层灵光。

---

## 一、从标准 Attention 到 FlashAttention 与 GQA 的演进逻辑

```
标准 Attention: S = QK^T (写回 HBM, O(N^2)) ──► P = Softmax(S) (读写 HBM) ──► O = PV
   │  痛点：中间矩阵 N×N 反复读写慢速 HBM，长序列显存爆炸且受限于访存带宽
   ▼
FlashAttention (Tiling + Online Softmax):
   │  将 Q 切块驻留 SRAM，流式加载 K/V 分块；用 (max, lse) 在线重缩放累加 O，全程零 N×N 显存落盘
   ▼
Decode / 投机 Verify 阶段的新矛盾 (Memory-bound):
   Q 极短 (q_len = 1 或 8)，但历史 KV 极长 (L = 1024..32768) ──► 耗时 100% 取决于要从 HBM 搬多少趟历史 KV！
```

### 1. 为什么普通 GEMM 已经做了分块（Tiling），注意力还需要 FlashAttention？
- 普通矩阵乘 `C = A @ B` 如果拆成三个独立算子（`S = Q @ K^T` $\to$ `P = Softmax(S)` $\to$ `O = P @ V`），即便前后的 GEMM 各自在片上 SRAM 做了分块，中间形状为 `[B, H, N, N]` 的分数矩阵 `S` 和概率矩阵 `P` 依然必须**完整写回高带宽显存（HBM）再重新读出**。
- **FlashAttention 的本质是跨算子融合（Kernel Fusion）**：利用 **`online softmax`**（在遍历 K/V 分块时动态维护当前行最大值 $m_i$ 与指数和 $l_i = \sum e^{x - m_i}$，每当遇到更大的新块最大值 $m_{\text{new}}$ 时，直接给已累加的分子输出乘上修正因子 $e^{m_{\text{old}} - m_{\text{new}}}$），从而在一个 Kernel 内部一口气跑完 `QK^T -> Softmax -> PV`，彻底消灭 $O(N^2)$ 的 HBM 中间读写。

### 2. MHA $\to$ GQA $\to$ MLA 的演进账本
- **MHA（多头注意力）**：每个 Query 头配独立的 K、V 头（$h_q = h_{kv}$），Decode 阶段每步读取的 KV 体积最大。
- **GQA（分组查询注意力）**：以 Qwen3-8B 为例，$h_q = 32$ 个查询头共享 $h_{kv} = 8$ 个 KV 头（每 `group_size = 4` 个 Q 头共用 1 组 K/V），KV 显存占用与读取带宽直接压降为 MHA 的 **$1/4$**（每层每 token 仅 `2 × 8 × 128 × 2B = 4 KiB`，36 层共 `144 KiB/tok`）。
- **MLA（多头潜在注意力）**：将 K、V 联合低秩压缩为潜向量 $c_t^{KV}$ 存入缓存，推理时通过吸收矩阵（Weight Absorption）直接与 Query 结合，在进一步压小 KV 体积的同时保持多头表达力。

---

## 二、核心工程灵光：投机解码 Verify Attention 为何比普通 Decode 慢 74%？

### 1. 反直觉的实测现象（G4 SOL 微基准）
在 `C=64`、上下文 `L=1300` 下，64 条序列的历史 KV Cache 总量为 `64 × 1300 × 144 KiB ≈ 11.4 GiB`。
- 按直觉：无论普通解码（每条序列 `q_len = 1`）还是投机验证（每条序列 `q_len = 8`），同一个请求的 8 个候选位置读的都是**完全相同的历史 KV Cache**，应该只从 HBM 读一次 KV、顺手在寄存器里算完 8 个位置的点积。
- **但实测打脸**：`k0` 普通解码 36 层 Attention 仅耗时 **`7.64 ms`**（有效带宽 `1,303 GB/s`，达可达带宽 `1.52 TB/s` 的 **86%**）；而 `dspark_k7` 的 36 层 Verify Attention 却暴涨到 **`13.26 ms`**（长上下文 `L=2600` 时涨到 **`30.54 ms`**，占整步 Verify 的 **55%**，有效带宽腰斩至 **61%**）！

### 2. 剥洋葱式排查与“0.368 ms/层”铁证
1. **证伪“接口差异假说”**：在 `attention.py:124-146` 中，草稿 `propose`（5 层，`q_len = 7`）调的是 `flash_attn_with_kvcache`（decode 分支），目标 `verify`（36 层，`q_len = 8`）调的是 `flash_attn_varlen_func`（prefill 分支）。起初怀疑是 `varlen` 接口慢，但一除层数：
   - `L=1300` 时：`propose` 为 $1.84\text{ ms} / 5 =$ **`0.368 ms/层`**，`verify` 为 $13.26\text{ ms} / 36 =$ **`0.368 ms/层`**！
   - `L=2600` 时：`propose` 为 $4.24\text{ ms} / 5 =$ **`0.848 ms/层`**，`verify` 为 $30.54\text{ ms} / 36 =$ **`0.848 ms/层`**！
   两边调完全不同的 C++ 入口，单层耗时却精确相等到 `0.001 ms`，当场证伪接口差异！
2. **单层 `q_len` 扫描微基准（`L=3100`）**：测得 `q_len = 1` 时单层仅 **`550 µs`**，一旦变成 `q_len = 2` 耗时立刻翻倍到 **`949 µs`**，且 **`q_len = 2, 4, 8` 的耗时一模一样（`949, 949, 950 µs`）**！

### 3. 源码定案：FlashAttention-2 的 `seqlenq_ngroups_swapped` 盲区
翻开 `flash-attn v2.8.3` 源码 `csrc/flash_attn/flash_api.cpp`（第 628 / 815 / 1080 行）：
```cpp
const bool seqlenq_ngroups_swapped =
    seqlen_q == 1 && alibi_slopes_.has_value() == false && window_size_left < 0 && ...;
```
- **当 `seqlen_q == 1`（普通解码）时**：FA2 自动开启 `seqlenq_ngroups_swapped`（GQA Head Packing），把同一个 KV 头对应的 **4 个 Query 头折叠进 `seqlen_q` 维**，放进同一个线程块（CTA）里共用一次 KV 显存读取；
- **一旦 `seqlen_q > 1`（如投机验证 `q_len = 8` 或草稿 `q_len = 7`）**：`seqlen_q == 1` 条件为假，**FA2 直接关闭 GQA 打包**！32 个 Query 头被拆成独立的线程块，导致同一组里的 4 个 Query 头各自去 HBM 重复拉取同一份历史 KV Cache！而因为 FA2 最小的行分块宏是 `kBlockM = 16`，所以 `q_len = 2, 4, 8` 在同一个 16 行 Tile 里只是填充空行数量不同，耗时完全一样。

### 4. 两大破局方案（生产替换 vs 手撕融合算子）

| 破局路线 | 核心做法 | G4 实测收益与工程边界 |
|---|---|---|
| **路线 A（生产首选）：换用支持 `pack_gqa` 的 FlashInfer 分页核** | 引入 `FlashInfer` 的 `BatchPrefillWithPagedKVCacheWrapper`（原生支持在 `q_len > 1` 时开启 `group_size = 4` 的 GQA 打包，将 `8 个位置 × 4 个 Q 头 = 32 行` 装进同一个 CTA 流式读一次 KV）。 | • `C=64` 单层从 `356 µs` 压到 **`254 µs`（快 29%，追平单步 decode 的 `242 µs`）**；<br>• `L=3100` 下从 `983 µs` 压到 **`568 µs`（快 42%）**，`C=8` 下**快 44–61%**，36 层整轮省 **`3.7–15 ms`**！<br>• **排雷**：需预分配 4 块 pinned 缓冲免除每轮申请，并在空行 `kv_len == 0` 时将 `last_page_len` 显式置 `0`。 |
| **路线 B（手撕算子标杆）：FA2 两段拆法 + Triton 在线 LSE 合并核** | 1. **第一段（读历史 KV）**：将 `[B, 8, 32, 128]` 的 Query 视图重排为 `[B, 8_kv, 32_q_packed, 128]`，调 `flash_attn_with_kvcache(..., causal=False, return_softmax_lse=True)` 让 32 行共享一次历史 KV 读取，产出 `(out1, lse1)`；<br>2. **第二段（算新 8 位置因果 + 合并）**：写一个 Grid 为 `(B, 8_kv)` 的 **Triton 融合核**，在片上 SRAM 算出新写入 8 个位置的因果注意力 `(out2, lse2)`，并按跨步直接读取 `(out1, lse1)`，用 `online softmax` 公式一步重缩放写回。 | • 消除了未融合 Python 拆法里的 3 次 `.permute().reshape()` 显存拷贝和 11 个碎合并算子（每层省 `50–70 µs`），单层同样追回 **`30%+`** 带宽效率。 |

---

## 三、深度阅读与手撕练习

1. **实测报告与复盘**：
   - M6 ② · SOL 微基准与 FlashInfer GQA 打包实测
   - nano-vllm SOL 建模与 M4–M6 深度复盘（§3.1 破局点 A）
   - nano-vllm 演进全史（阶段九 & 算子 ROI 评估表）
2. **手撕代码练习**：
   - H001 · 多头注意力（MHA / GQA）手写
   - H003 · 并行 Attention（TP / SP）手写
   - K003 · CUDA Online Softmax 手撕
   - X 书签 · AI Infra 选读（含 Raschka Ch03 与 CS336）

---
title: 03 · KV Cache 管理：PagedAttention、Prefix Cache 惰性回滚与 L2 驻留
published: 2026-11-21
description: 梳理 Paged KV Cache 块表管理、Prefix Cache 哈希复用与惰性回滚、共享 block_table 及 L2 Cache 驻留破带宽墙。
tags: [LLM 推理, KV Cache, PagedAttention, Prefix Cache]
category: 大模型推理
draft: false
---

> 配套交互图解：[HBM 与全栈推理架构图解](/demos/hbm-fullstack-inference.html)

**前置概念**：`KV cache`、`paged attention`、`prefix cache`、`KV rollback`、`SWA`、`GPUDirect RDMA`

按“**单机分页管理（PagedAttention） $\to$ 投机解码下的双池共享与惰性回滚 $\to$ Prefix Cache 与投机解码的源码级排雷及双重效应 $\to$ 集群级分层存储与有界重放**”的逻辑演进整理。

---

## 一、从连续显存到分页块表与链式前缀缓存

```
传统连续 Buffer: 按 max_model_len 静态预留 ──► 内部碎片 + 外部碎片严重，并发度被锁死
   │
   ▼
PagedAttention (分页管理，如 nano-vllm block_size=256 / vLLM block_size=16):
   │  逻辑块 ──► block_table 映射 ──► 离散物理块 (按需分配，槽位地址 = block_id * 256 + offset)
   ▼
Prefix Cache (链式内容哈希复用):
   block_hash[i] = xxhash(parent_hash[i-1], token_ids[256*i : 256*(i+1)])
   命中全局 hash_to_block_id ──► 引用计数 ref_cnt += 1，直接复用物理块跳过 Prefill！
```

---

## 二、核心机制与工程灵光（合并去重）

### 1. 投机解码的 KV 账本：零擦除惰性回滚与单块表 1:1 共享
在投机解码中，一轮 Verify 会把 `[anchor, d_1, ..., d_k]` 共 `1+k` 个位置写进 KV Cache，而拒绝采样通常只接受前 $m \in [1, k+1]$ 个词。**被拒绝位置的脏 KV 怎么处理？Target 和 Draft 两套 KV 怎么同步？**

- **灵光 ①：轮入口不变量 `num_cached_tokens == len(seq) - 1` 与“只拨指针、不擦显存”的惰性回滚**
  1. **为什么永远留最后 1 个 token 不算进 `num_cached_tokens`？** 因为每轮新提交的末尾词（无论是残差重采出的恢复词，还是全接受送的 bonus 词）只是从上一位置的 logits 抽出来的，**它本身还没作为输入进过模型前向，还没有对应的 K/V**。把它留在 `num_cached_tokens` 之外，正好作为下一轮验证输入 `[anchor, d_1..d_k]` 的第 0 位 `anchor` 补算 K/V！
  2. **零开销回滚（`scheduler.py:102-115`）**：当本轮只接受了 $m$ 个词（序列新长 $L+m$），被拒绝槽位 `L+m-1 .. L+k-1` 里虽然写进了废草稿的 K/V，但**完全不需要调任何清零 Kernel，也不释放刚分配的物理块**，只需将游标拨到 `num_cached_tokens = (L + m) - 1`。因为后续步的 Attention 靠 `cu_seqlens_k / context_lens` 严格限制可见范围，绝不会读到游标右侧的旧值；而下一轮 Verify 开头就会从新的 `L+m-1` 槽位开始执行 `store_kvcache` 将其原地覆写！
- **灵光 ②：DFlash / DSpark 与 Target 1:1 共用 `block_table`，整块覆写消灭 `catch_up`**
  1. **告别双 `BlockManager`**：在早期 `0.6B` 独立草稿模型中，草稿全接受时会比 Target 少 1 格 KV，必须在下一轮开头额外跑一步 `catch_up`（耗时 `1.8–2.3 ms`）。迁到 DFlash / DSpark 后，草稿缓存第 $t$ 格存的就是序列第 $t$ 个位置的跨层上下文 K/V（仅 5 层、无需存 Q，体积占 Target 的 **13.9%**），槽位与 Target **1:1 严格对齐**。因此草稿直接复用 Target 的 `block_tables`、`slot_mapping` 和末尾全零哑块 `pad_block_id`（`speculative.py:88-95`）。
  2. **借鉴 DeepInfer 的 Verify 后整块覆写（`speculative.py:327-338`）**：草稿在 `propose` 时往槽位 `L-1 .. L+5` 写的是含 `[MASK]` 占位符的临时自注意力 K/V；紧接着 Target 完成 8 位置 Verify（`L-1 .. L+6`）导出真实特征 `aux_out` 后，立即调用 `store_context_kv` 把这 8 个位置的真实上下文 K/V **原地覆写进草稿缓存 `L-1 .. L+6`**，一步把临时 `[MASK]` K/V 全部洗掉，哪怕 7 个草稿全接受（$m=8$）也丝毫不缺上下文 KV！

---

### 2. Prefix Cache × 投机解码：三大互斥雷区与源码级防护
当投机解码遇上 Prefix Cache（前缀缓存）时，存在三处极易踩爆的边界雷区（详见 D006 专篇）：

| 互斥雷区                             | 故障机理                                                                                                                                            | `nano-vllm` 与 vLLM V1 的源码防护契约                                                                                                                                                                                                                                                 |
| -------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **雷区 1：100% 满块命中时特征为空或脏写共享尾块**   | 若 Prompt 长度恰好是 `256` 的整数倍且 100% 命中缓存，增量 Prefill 切片变为空（`0` token），Target 无法产出首个 token 采样 logits 与 DFlash 隐状态；若直接在 `ref_cnt > 1` 的共享块上覆写则会污染其他请求。 | • **永远留尾块私有**：`block_manager.py:67` 循环写为 `for i in range(seq.num_blocks - 1):`，**最后一块永不计算哈希、不进共享池**（满块时退回最后一块重算；vLLM V1 则强制 `computed_tokens -= 1` 退 1 格重算）。 |
| **雷区 2：未确认草稿污染全局哈希表**            | 若在投机追加草稿跨过 256 边界时就对块算哈希入表，一旦草稿被拒回滚，全局 `hash_to_block_id` 里就会留下键值错配的幽灵脏块。                                                                       | • **Committed Boundary Hashing**：只对已确认的 Prefill 完整块计算哈希；投机步调 `may_append_speculative` 分配的新块一律设 `hash = -1` 绝不入表。                                                                                                                                                              |
| **雷区 3：Target 与 Draft 双 KV 池失步** | 若命中块里只有 Target 的 K/V 而没有 Draft 的 5 层上下文 K/V，首轮投机读到的前文草稿缓存全是垃圾，接受率暴跌。                                                                            | • **同块号同生共死**：因 Draft 与 Target 1:1 共用 `block_id`，第 1 条请求在 Prefill 写满物理块 `b` 时，已同步调 `prefill_draft` 把草稿上下文 K/V 写进了草稿池的同一个 `b` 号块；后续请求命中 `b` 时双池天然齐备！                                                                                                                           |

---

### 3. M6 实测大发现：Prefix Cache 的“L2 驻留加速”与相对加速比 $\rho$ 的双向对冲
在 M6 ①/②/③ 实验中（`2026-11-08-M6-①-prefix-cache结果.md`、`2026-11-09-M6-③-vLLM同机结果.md`），我们测出了一个颠覆常规认知的硬件级现象：

1. **意外红利：即使在完全不含 Prefill 的纯 Decode/Verify 稳态步里，开启 Prefix Cache 也能让单步大幅提速！**
   - 当 64 条并发请求共享前 `P = 2048` 个 token（前 8 个物理块）时：
     - **关缓存 (`off`)**：64 条序列的 `block_table[0..7]` 指向 $64 \times 8 = 512$ 个不同的物理块，每步 Attention 需要从 HBM 读取 **`18 GiB`** 数据（远超 GPU 片上 L2 Cache 容量）；
     - **开缓存 (`on`)**：64 条序列的前 8 个块**全部指向同一份物理块（仅 `288 MiB`）**，高频驻留并命中片上 **L2 Cache**！
   - **实测提速**：单层微基准下（`L=3100`，前 2048 共享），`C=32/64` 的 Decode Attention 直接变快 **`55% / 42%`**！端到端满批一步中，`k0` 的 Decode 步快了 **`25.5%–25.8%`**，`dspark_k7` 的 Verify 步在 `C=64` 快了 **`18.3%`（省 `6.84 ms`）**。
2. **为什么开缓存后，高并发下投机解码相对 `k0` 的倍数 $\rho$ 反而缩小了 `4%–12%`？（双向对冲公式）**
   - 端到端绝对吞吐上，开启缓存后四条线全部大涨（`P=2048, C=64` 下 `k0` 涨 **+69.7%**，投机线涨 **+57.4%～+67.4%**；稳态 TTFT p50 从 `140 ms` 压回 `54 ms`）。
   - 但看相对倍数 $\rho = Q_{\text{spec}} / Q_{k0}$：两边省下的 Prefill 时间比例完全一样（`P=2048` 省 `60–62%`），然而在满批步里，**纯访存受限的 `k0` 从共享物理块 L2 命中里吃到了 `+25.8%` 的满额加速，而 Verify 因为有 `23.91 ms` 算力受限的矩阵乘 + FA2 未打包 GQA，整轮只快了 `+16%–18%`（`C=32` 仅快 `1.6%`）**。分母 `k0` 在 Decode 阶段跑得更快，导致相对比值 $\rho$ 在 `C≥32, P≥1024` 时反而下调了 `4%–12%`！
   - 我们在 M6 ① 中推导并验证了分解核算式 $\hat{\rho}_1$：一旦把实测的 Prefill 节省率 $h$ 和满批步节省率 $d$ 同时代入，公式预测与 27 格实测中位数的偏差**全部小于 `3.2` 个百分点（`C=64` 小于 `0.9` 个点）**。

---

## 三、深度阅读与源码材料

1. **本项目实测与源码排查**：
   - D006 · 推理引擎 Python GC 停顿与 Prefix Cache × 投机解码源码机制
   - M6 ① · Prefix Cache 四档前缀实测结果 · M6 ③ · 与 vLLM 同机开缓存对照结果
   - 07 · DFlash 的一轮与三条不变量（含答案与行号）
2. **工业界存算分离 KV 池与混合模型缓存**：
   - DeepInfer 精读 04 · KV 存储与 SWA Bounded Replay
   - BBuf 推理工程选读（§3 缓存命中了为什么还要算 & LMCache）
   - vLLM Study Group：08 · Kimi K3 生产推理 · 16 · KV Connector
   - 基础速查卡：05 — KV Cache · 06 — Prefix Cache

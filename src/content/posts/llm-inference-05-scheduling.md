---
title: 05 · 调度与批处理：预算驱动 Chunked Prefill、死锁预防与热块路由
published: 2026-11-23
description: 拆解连续批处理调度器、预算驱动 Chunked Prefill、KV 块死锁预防（can_reserve）及多实例 Prefix 亲和路由策略。
tags: [LLM 推理, 调度器, Chunked Prefill]
category: 大模型推理
draft: false
---

**前置概念**：`continuous batching`、`chunked prefill`、`preemption`、`ITL`、`TTFT`、`prefix cache`、`GPUDirect RDMA`

按“**单实例批处理调度（Continuous Batching & 多位置块预留） $\to$ Prefill 与 Decode 的冲突治理（Chunked Prefill & 轮流调度） $\to$ 集群级 Prefix Cache 过热节点分流路由**”的层次递进整理。

---

## 一、单机调度状态机与块预留契约

### 1. Continuous Batching 与投机解码的多位置块预留（`can_reserve`）
- **为什么静态批处理（Static Batching）不可接受**：不同请求的生成长度差异巨大，等全批最长请求跑完再放新请求会导致 GPU 在排空尾巴阶段严重空转（我们在 M0 审计中测得：48 条请求排空模式下，`B=16` 有 40% 以上的步数实际并发不足，严重拉低稳态吞吐）。
- **从 `can_append` 到 `can_reserve(seq, len(seq) + k)`（`scheduler.py:58-75`）**：
  - 普通自回归每步只追加 1 个 token，只需检查 `len(seq) % 256 == 1` 时有 1 个空闲物理块；
  - 投机解码一轮验证 `1 + k` 个位置（写入槽位 `len(seq)-1 .. len(seq)+k-1`），最多可一次提交 $k+1$ 个 token，可能一步跨越物理块边界！
  - 因此在每轮调度开头，必须对 `running` 队列中的每条序列调用 `can_reserve(seq, len(seq) + k)` 预先配齐可能跨界的物理块；若空闲块不足，立即从 `running` 队尾执行 **`preempt`（抢占）** 释放后进请求的物理块放回 `waiting`，确保进入 GPU 前向后 100% 不发生显存越界或 OOM。

### 2. Chunked Prefill、混合步与轮流调度（Round-Robin）的真实收益与代价
- **`Chunked Prefill` 如何改善 Decode 尾延迟（ITL）并受限于什么**：
  - 将数千 token 的长 Prompt 切成固定预算的分块（如 `512` 或 `2048` token），与在途的 Decode 请求拼成同一个混合步（Mixed Step）执行。
  - **双重作用**：① 防止单条超长 Prefill 独占 GPU 数百毫秒造成所有在线 Decode 请求卡顿（降低 `ITL p99`）；② 让在途 Decode 的权重读取顺路搭上 Prefill 的便车（M5 实测 vLLM 的 Mixed Step 在 `C≥8` 下比纯 `prefill-first` 提升了 **`2.6–5.7%`** 吞吐）。
  - **边界条件**：切块后前向次数变多，被切长请求自身的历史 KV 需要被后续分块重复读取，因此会轻微拉长该请求自身的 `TTFT`。
- **M5 轮流调度（Round-Robin Prefill）实验的负结果启示（`2026-11-06-M5-实验结果.md`）**：
  - 在不改动底层算子拼接 Mixed Step 的前提下，我们尝试了“每跑 1 步 Chunked Prefill 就强制穿插跑 1 步 Decode”的轮流调度：
  - 在开环 `3.0–3.5 req/s` 下，确实把 `ITL p99` 从 `167–270 ms` 腰斩到了 **`81–102 ms`**；
  - 但在闭环 `C=32` 下，由于把 Prefill 切碎增加了额外步数，整体吞吐下降了 **`1.4%`**，开发集 D48 上的 `ITL p99` 比值（`0.694 / 0.722`）没全过预注册的 `<= 0.70` 门槛。11-10 复核改按效应量判断，以开关 `round_robin_prefill`（默认关）合进了 `main`（`f81f545`）；确认集上 DSpark 在 `C=32/64` 的 `ITL p99` 降到默认的 `0.58–0.73`，代价是后到请求的 `TTFT p99` 涨到 `1.0–3.8` 倍（`RESULTS.md` §9）。

---

## 二、集群级灵光：过热的 Prefix Cache 节点怎么解决？路由怎么设计？

> 出处：结合 036 · 快手 AI Infra 一面 Q8、`nano-vllm` M6 ① 实测账本与 `DeepInfer` 精读 03/04。

### 1. 矛盾本质：缓存亲和性（Cache Locality）vs 负载均衡（Load Balance）
多实例网关为了复用 `prefix cache`，常按前缀哈希或全局前缀树（Radix Tree）把拥有相同长 System Prompt 的请求全导给同一个节点 $A$。当爆款 Agent 或批量请求集中打来时，节点 $A$ 排队爆炸（Hotspot），其余节点却在空转。

- **拿 M6 ① 的单卡数字估一笔账（项目没做多节点路由实验，这是估算）**：
  - 开缓存后，稳态请求的 `TTFT p50` 从 `70–148 ms` 降到 `51–59 ms`；`P = 2048` 时省掉约 `61%` 的 Prefill 时间；
  - 单卡 `C=64` 满载时，`TTFT p99` 关缓存是 `1.6–3.2 s`，开缓存是 `1.0–1.2 s`。把过热节点 $A$ 近似成这种满载卡，新请求排队就要上秒；
  - **结论**：为省几十毫秒的 Prefill 重算，去过热节点排队上秒，亏掉的延迟是收益的十倍以上。

### 2. 三层递进架构解法

```
                    ┌────────────── 请求到达网关 Router ──────────────┐
                    │  评估预计首字延迟: Score(i) = T_queue(i) + T_prefill(L_miss(i))
                    ▼
         [持有缓存的节点 A] 排队代价 T_queue(A) > 重算/拉取代价？(或触及并发硬上限)
           ├─ 否 (未过热) ──► 路由给节点 A（直接命中本地 Prefix Cache）
           └─ 是 (已过热) ──► 触发热点溢出分流，路由给空闲节点 B：
                               ├─ 第一层（网关惰性副本分裂）：B 本地重算前缀，Router 将持有者扩为 {A, B} 最小负载轮询
                               ├─ 第二层（P2P 跨机拉取）：B 通过 RDMA (KVConnector/Mooncake) 从 A 或次新副本异步拉取 KV 块
                               └─ 第三层（存算分离终局，DeepInfer）：KV 统一存 3FS/内存池，网关纯按算力分桶拉取，DualPath 双网卸载
```

1. **第一层（网关路由层）：带负载上界的综合代价路由 + 自动副本分裂（Cache Replication on Spillover）**
   - 路由器不再死绑“最长前缀匹配”，而是对每个节点 $i$ 计算综合预期首字时间：
     $$\text{Estimated\_TTFT}(i) = T_{\text{queue}}(i) + T_{\text{prefill}}\big(L_{\text{total}} - L_{\text{cached}}(i)\big)$$
   - 一旦热点节点 $A$ 的预计排队时间超过在空闲节点 $B$ 上重算该前缀的时间（或 $A$ 达到最大并发水位），立即将请求溢出到 $B$，并在全局前缀目录中将该前缀的副本集更新为 $\{A, B\}$；若流量继续涨则自动分裂为 $\{A, B, C\}$，热度消退后随 LRU 自然回收。
2. **第二层（节点协作层）：跨节点 P2P KV 异步拉取与树状防踩踏**
   - 对于 32K–128K 超长前缀（重算需数秒），空闲节点 $B$ 通过 `RDMA`（如 vLLM `KVConnector` / Mooncake）直接从持有缓存的节点拉取物理 KV 块。为防热点节点 $A$ 的网卡出口被打爆，网关优先调度新扩容节点从次新副本 $B'$ 呈树状拉取。
3. **第三层（存储层终局）：存算分离的全局共享 KV 池（参考 `DeepInfer` 精读 03/04）**
   - 将跨请求复用的全局 KV Cache 下沉到独立的分布式存储池（3FS SSD 集群 + 分布式主机内存池），任何 Prefill 节点都能通过 `GPUDirect RDMA` 以同等带宽拉取任意前缀的 KV。
   - **路由彻底解耦**：网关完全不再做前缀亲和路由，而是按请求长度分 4 档桶（`<16K`、`16–64K`、`64–256K`、`>=256K`），由各引擎按自身剩余算力配额主动拉取（Pull-based），从根源上消灭前缀热点！当缓存命中率 $\ge 95\%$ 打满 Prefill 节点存储网卡时，进一步启用 **`DualPath`（双路径加载）** 借道空闲 Decode 节点的存储网卡中转，吞吐再提速 `1.9×`。

---

## 三、深度阅读与源码材料

1. **框架精读与项目实测**：
   - DeepInfer 精读 03 · 负载均衡、并行与伸缩（含 Pull-based 分桶与 DualPath）
   - M6 ① · Prefix Cache 四档前缀与 TTFT p50/p99 实测
   - M5 · 开环 SLO 容量与轮流调度实验结果
   - 基础速查卡：04 — Scheduler · 07 — Chunked Prefill

---
title: 09 · 并行与集群通信：TP/PP/DP/EP、双卡 1P1D 分离与 P2P 停顿修复
published: 2026-11-27
description: 梳理大模型张量/流水线/数据/专家并行通信特征，深挖单进程双线程 1P1D PD 分离中的跨 Root Complex P2P 停顿根因与异步 DMA 修复。
tags: [LLM 推理, PD 分离, 分布式通信, NCCL]
category: 大模型推理
draft: false
---

> 配套交互图解：[nano-vLLM 双卡 1P1D 分离与 P2P 停顿修复 3b1b 动画](/demos/nanovllm-pd-disagg-3b1b.html)

**前置概念**：`TP`、`DP`、`EP`、`PP`、`AllReduce`、`All-to-All`、`EPLB`、`PD disaggregation`、`RDMA`、`GPUDirect RDMA`

按“**并行切分策略与集合通信原语（TP vs EP 深度对照） $\to$ MoE 通信融合与负载均衡（Mega MoE & EPLB） $\to$ PD 分离（Prefill-Decode Disaggregation）架构演进与奥卡姆剃刀 $\to$ 物理拓扑与 NCCL 跨根桥 P2P 排障**”的逻辑层次整理。

---

## 一、并行策略与通信原语：TP vs EP 的本质分野

```
【TP（张量并行）：切矩阵内部通道，全员同形状 AllReduce】
   GPU 0: ColumnParallel (切 1/N 列) ──► RowParallel (切 1/N 行) ──┐
   GPU 1: ColumnParallel (切 1/N 列) ──► RowParallel (切 1/N 行) ──┼──► AllReduce (每层 2 次，字节数固定静态)
                                                                  │
【EP（专家并行）：每卡放完整专家，数据依赖的稀疏 All-to-All】
   GPU 0 (含 E0, E1) ──┐                          ┌──► E0, E1 计算 ──┐
                       ├──► All-to-All (Dispatch) ┤                  ├──► All-to-All (Combine) ──► 回原卡
   GPU 1 (含 E2, E3) ──┘   (按 Gating 路由发往目标卡)└──► E2, E3 计算 ──┘   (木桶效应：最慢专家卡决定整步耗时！)
```

| 对比维度 | **TP（Tensor Parallelism，张量并行）** | **EP（Expert Parallelism，专家并行）** |
|---|---|---|
| **切分对象與搭配** | 切每个线性层/Attention 头的行或列；所有卡持有相同 token 批次 | 只切 MoE 专家层（每卡存若干完整专家），常与 Attention 层的 `DP` 搭配 |
| **通信原语與频次** | **`AllReduce`**（或 `ReduceScatter` + `AllGather`），每层 2 次（Attention 后 + MLP 后） | **`All-to-All`**（进入专家前 `dispatch` 分发 token + 专家算完后 `combine` 原路发回，每层 2 次） |
| **流量确定性** | **静态确定、各卡绝对均匀**：通信字节数运行前已知，等于 $2 \frac{N-1}{N} B S H \cdot \text{dtype}$ | **动态稀疏、数据依赖（Data-dependent）**：哪张卡给哪张卡发多少 token 完全由当步 Gating Top-K 决定 |
| **核心瓶颈与硬件域** | **小 batch 延迟受限（Latency-bound）**：切碎矩阵维度降低 Tensor Core 效率，通常限单机 **NVLink** 域（TP $\le 8$；小消息需用 Custom AllReduce 绕开大消息环开销） | **木桶效应与网络 Incast（多打一拥塞）**：热门专家所在卡被全员同时猛发 token，导致网卡接收队列打满且计算最慢，全员在 `combine` 干等；可扩展到跨机 RoCE/IB（Wide-EP） |

### 1. DeepInfer 生产级解法：Mega MoE 通信计算融合与 EPLB 错峰排布
在 DeepInfer 精读 03 中，针对 EP 的两大痛点给出了工业界标杆方案：
1. **单机 NVLink 域内的 `Mega MoE`**：将 `All-to-All` 数据交换（直接读写 P2P 对称内存 `SymmBuffer`）与专家分组矩阵乘（Grouped GEMM）融合成**单次内核调用**，彻底省掉显式通信启动与同步间隙；跨节点则走 `DeepEP`。
2. **`EPLB`（专家并行负载均衡）**：通信内核在收 token 时顺手在 GPU 上累加每个本地专家的激活计数。调度器不仅给高频热门专家分配冗余副本分流，还按“最小化历史步中最大单卡负载”的目标函数，**把在时间上错峰激活的专家排布到同一张物理卡上**，将线上残余不均衡度压到 **`1.03–1.09`**。

---

## 二、PD 分离（Prefill-Decode Disaggregation）：从动机到奥卡姆剃刀实现

### 1. 为什么要做 PD 分离？什么指标能看出收益？
- **物理矛盾**：如 [01 章](/posts/llm-inference-01-request-lifecycle/) 所述，Prefill 是重度 `compute-bound`（单步耗时数十毫秒），Decode 是重度 `memory-bound`（单步几毫秒）。混部在同一张卡上时：
  - 若 `prefill-first`，新请求 Prefill 会把所有在途 Decode 卡停几十毫秒，导致 `ITL p99` 爆炸；
  - 若频繁切小块跑混合步，又会拉长 Prefill 自身的 `TTFT`，且两边无法独立配比 TP/EP 并行度与批大小。
- **收益判据（`nano-vllm` M7 1P+1D 设计）**：在同节点 2 卡（`1P + 1D`）对比“2 卡独立双副本混部”时，按卡总饱和吞吐可能不占优，**真正的胜负手是在严苛的 Interactive / 流式 SLO（如 `ITL p99 <= 30–100 ms`、`TTFT p99 <= 0.5–2.0 s`）下的按卡合格容量（Goodput）与尾延迟 `ITL p99`**！此外，P 卡因为只跑 `compute-bound` 的 Prefill，**无需录制 CUDA Graph，在 M7 实测中直接省下 `2.5 GB` 显存（从 `28.2 GB` 降到 `25.7 GB`）**。

### 2. 灵光 ①：PD 分离的奥卡姆剃刀（为什么同节点单进程双线程完胜多进程 NCCL？）
在 M7 推进过程中（`收件箱 11-09 16:32 / 17:34 / 22:36`），我们经历了一次极其深刻的架构反思：
- **反面教材（第一版 M7 v2.8 三进程架构）**：沿用早期跨节点假设，在单机 2 卡上搞了 `Router + Prefill + Decode` 三个 OS 进程、独立 NCCL 通信组、消息层和四阶段停机握手——引擎核心只改了 53 行，外围却堆了 **1,216 行胶水代码**！
- **正面教材（对标 `nanoPD` 的同节点单进程双线程 + P2P `copy_` 架构）**：
  - 在同节点 2 卡场景下，用 **1 个 Python 进程、2 个工作线程（P 线程管 `cuda:0`，D 线程管 `cuda:1`）**，卡间 KV 传输直接按物理块做异步 `dst_kv.copy_(src_kv, non_blocking=True)` + 每条交接请求 1 个 `torch.cuda.Event`（D 线程在调度前调 `event.synchronize()` 确认该请求 KV 已到齐），核心代码仅 **329 行**！
- **单进程双线程 PD 必须排掉的 5 个并发深坑（M7 审计与实测真知）**：
  1. **PyTorch `torch.cuda.graph.default_capture_stream` 类级单例串卡 Bug（集群作业 577297 抓获）**：PyTorch 的 `torch.cuda.graph` 在未显式传入 `stream` 时，会把第一次在 `cuda:0` 创建的 `default_capture_stream` 存在**类属性**上供全进程复用！当 `cuda:1`（D 线程）录图时误用了 `cuda:0` 的 stream，导致 Triton `store_kvcache` 直接报 `"Pointer argument cannot be accessed from Triton"`！**正道修法**：每个 `ModelRunner` 在自己的 device 上显式创建 `self.capture_stream = torch.cuda.Stream(device=...)` 并传给全部 4 处 `torch.cuda.graph(..., stream=self.capture_stream)`。
  2. **块管理器（`BlockManager`）线程归属隔离**：P、D 绝不能无锁并发改同一个 `BlockManager`；必须按线程划分职责（P 线程只调 `reclaim_completed`，D 线程只调 `_flush_handoffs`），且 P、D 必须各自维护独立的 `BlockManager`（物理块号各自独立，不能假设两边块号相同）。
  3. **Prompt 长度为 `block_size`（256）整数倍时的 Handoff 块边界**：当 Prompt 刚好填满整数个块时，P 产出的首个 token 会使序列长度变成 `256k + 1`，导致 D 侧需要的块数比 P 侧多 1 块，断言必须写为 `len(p_blocks) <= len(d_blocks) <= len(p_blocks) + 1`。
  4. **DSpark 采样图预录制**：必须在启动 P/D 双线程**之前**，在主线程调用 `_precapture_sampling_graphs` 预录好采样图，严禁在运行期与 P 线程并发惰性录图。
  5. **C++ 通信扩展不释放 Python GIL 的隐患（对照 D005 智谱案例）**：智谱在排查“Prefill + Mooncake KV Transfer 并发比纯 Prefill 慢 20%+”时发现，`DeepEP` 的 `intranode_dispatch/combine` 在 C++ 区间未释放 Python GIL，导致后台 KV 传输线程拿不到锁被饿死；在 C++ 耗时区间加 `py::gil_scoped_release` 释放 GIL 后，开销立降到 `<1%`。

---

### 3. 灵光 ②：同节点双卡跨 PCIe Root Complex 时，为什么 NCCL 默认不走 P2P？
在 M7 集群双卡实验（`2026-11-09-M7-CL2重交审阅.md`，节点 `gpu-pro6000-6`）中，我们发现同节点两张卡跑 NCCL 时竟然退回了主机共享内存（`SHM`）而非 `P2P`：
- **源码级根因（NCCL `v2.27.7` `src/graph/paths.cc:315-320`）**：
  - 当两张 GPU 挂在同一个 NUMA 节点的不同 PCIe 主桥（Root Complex）下时，`nvidia-smi topo -m` 显示路径类型为 **`NODE`**（远于单交换机 `PIX`/`PXB` 和单根桥 `PHB`）。
  - NCCL 默认允许走 P2P 的最大拓扑距离上限是 **`PXB`**（仅在 AMD x86 双卡特例下放宽到 `SYS`）；遇到 Intel 平台上的 `NODE` 级跨根桥路径时，NCCL 距离检查直接拦截，默认退回 `SHM`！
- **排查与开启命令**：
  1. 先跑 `nvidia-smi topo -p2p r` 和 `nvidia-smi topo -p2p w` 核对驱动层是否支持 P2P 读写；
  2. 作业中显式设置环境变量 **`export NCCL_P2P_LEVEL=SYS`**（开启 `NCCL_DEBUG=INFO` 时看到 `"NCCL_P2P_LEVEL set by environment to SYS"` 即确认生效）；
  3. **安全边界**：在 Linux 裸机开启 IOMMU 时，跨根桥 PCIe P2P 可能受限或异常，正式报告须核查计算节点 `/proc/cmdline` 的 IOMMU 状态并用逐请求 handoff SHA-256 校验数据完整性。

---

## 三、深度阅读与可视化材料

1. **本项目设计与审阅**：
   - M7 · PD 分离架构设计 · M7 CL-2 跨根桥 NCCL P2P 审阅
   - AI 集群通信笔记（Ring/Tree AllReduce、RDMA、RoCE/IB 完整教材）
2. **工业界框架与练习**：
   - DeepInfer 精读 03 · 负载均衡、并行与伸缩（Mega MoE & EPLB）
   - vLLM Study Group 22 · 并行切分交互可视化
   - BBuf 推理工程选读（§4 Custom AllReduce 与双批次通信掩盖）
   - H004 · SparseMoE 并行训练手撕设计 · D001 · MegaMoE 讨论

---
title: 10 · GPU 算子与编译执行：显存合并、torch.compile 与 CUDA Graph 边界
published: 2026-11-28
description: 梳理 Memory Coalescing / Bank Conflict、torch.compile 编译栈、FULL 与 PIECEWISE CUDA Graph 捕获边界及 pad_block_id 防污染机制。
tags: [LLM 推理, CUDA Graph, torch.compile, GPU 算子]
category: 大模型推理
draft: false
---

**前置概念**：`CUDA graph`、`piecewise CUDA graph`、`TorchDynamo / graph break`、`TorchInductor`、`operator fusion`、`launch-bound`、`epilogue fusion`

按“**编译优化执行链路（`torch.compile`：Dynamo $\to$ Inductor $\to$ Triton） $\to$ 计算图捕获策略（`FULL` vs `PIECEWISE` CUDA Graph） $\to$ 静态图分桶与哑元硬件级隔离 $\to$ 自定义算子融合 ROI 评估与实战避坑**”整理。

---

## 一、`torch.compile` 四步执行链路与自定义算子接入

```
Python 函数 (如 RMSNorm.forward)
   ├─► ① TorchDynamo (前端字节码拦截)：生成输入条件检查 (Guards: shape/dtype/device) + 捕获 FX Graph
   ├─► ② AOTAutograd + PrimTorch (拆解化简)：将 2000+ PyTorch 算子拆解为 ~250 个基础 ATen 原语
   ├─► ③ TorchInductor (图优化与算子融合)：将逐元素 (Pointwise) 与归约 (Reduction) 算子融合成单循环，消除中间 HBM 读写
   └─► ④ Triton Codegen + Autotune：生成 Triton 内核源码 → 编译为 CUBIN 并写入本地磁盘缓存
```

### 1. 触发 `graph break`（图断裂）的四大原因与消除手法
- **什么是 `graph break`**：当 `TorchDynamo` 遇到无法在编译期静态追踪的语句时，被迫把一张整图切成两段、中间退回慢速 Python 解释器执行。
- **四大触发源**：
  1. **数据依赖的动态控制流（最常见）**：`if / while` 直接依赖 GPU 张量里的运行时数值（如 `if (logits > 0).any():` 或 `.item()`）；
  2. **未注册的外部 C++/CUDA 扩展或 Python I/O**（`numpy`、`print`、文件读写）；
  3. **不支持的动态语言特性**（动态改全局变量、复杂 `try...except`）；
  4. **形状频繁变化超过重编译上限（`recompile_limit`）**：严格称为 Fallback to Eager。
- **自定义 CUDA / Triton 算子如何零断裂接入 `TorchInductor`？**
  - **方式一（黑盒注册，防 `graph break` 最常用）**：用 `@torch.library.custom_op("ns::op", mutates_args=(...))` 封装算子，并用 `@op.register_fake` 注册只返回空壳形状 `torch.empty_like(...)` 的 **FakeTensor 元函数**；
  - **方式二（白盒 Lowering，参与前后算子融合）**：用 `torch._inductor.lowering.register_lowering` 将算子表示为 Inductor IR 的 `Pointwise / Reduction` 或 `TritonTemplate`。
  - **`nano-vllm` 的分层架构巧劲**：我们只对局部无分支纯算子（`RMSNorm`、`RoPE`）挂 `@torch.compile`，把外部算子（`FlashAttention`、`store_kvcache`）留在 `@torch.compile` 之外，最后在最外层用 `torch.cuda.CUDAGraph` 整图捕获——既白拿了 Inductor 的融合收益（36 层 145 次融合归一化共 `0.26–0.59 ms`；`C=64` 时加上 RoPE 也只占整轮 `1.46%`），又省去了维护全模型 `custom_op` 胶水的负担。

---

## 二、`CUDA Graph` 捕获策略：`FULL` vs `PIECEWISE` 与分桶哑元隔离

### 1. vLLM 默认 `PIECEWISE`（分段图）vs `nano-vllm` `FULL`（整图）

```
【FULL 整图模式】（nano-vllm Decode / Verify / DFlash Draft 采用）
  input_ids ──► [ ─── 单张 CUDAGraph：Linear + RoPE + FlashAttention + MLP × 36层 ─── ] ──► hidden
  优势：整步仅 1 次 graph.replay()，CPU 发射开销最低；局限：图内含 Attention，形状锁死，不支持通用变长 Prefill。

【PIECEWISE 分段图模式】（vLLM V1 默认）
  input_ids ──► [Graph 1: QKV Proj + RoPE] ──► (图外动态 Attention) ──► [Graph 2: O Proj + MLP + Norm] ──► ...
  优势：在 Attention 处切开！图内线性层只看批总 token 行数 T = ∑ L_i，Prefill / Decode / Mixed Step 通吃！
```

- **为什么 Prefill 不用 `FULL` CUDA Graph？**
  1. **硬件层无收益**：Prefill 动辄上千 token（远超 G4 实测 **`265 行`** 的算术强度拐点），属于重度 **`compute-bound`**，一步耗时 `~52 ms`，CPU 提前发射算子的时间完全被 GPU 计算掩盖，录整图省不下时间；
  2. **框架层形状爆炸与二次方 Padding 浪费**：在 `compute-bound` 区把 `1,100` token 向上补齐到 `2,048` 桶多算 900 个假 token，浪费的几十毫秒 GPU 算力比省下的 1 毫秒 CPU 发射贵几十倍；
  3. **实测铁证（M7 PD 分离）**：在 M7 中，专门负责 Prefill 的 P 卡关闭 CUDA Graph 后，吞吐与延迟分毫不差，而**预热后显存占用直接从 `28.2 GB` 降到 `25.7 GB`（净省 `2.5 GB` 显存）**！
  - **反例（为什么投机 Verify 也是多 token 前向，却必须录 `FULL` Graph？）**：因为 Verify 每条序列查询长度有固定小上界 `k+1 = 8`，在中低并发（`C=1..16`，总行数 `8..128 < 265`）下仍处于 `memory-bound / launch-bound` 区；同节点 `C=32` 实测 Eager Verify 要 `41.03 ms`，而 Full Graph Verify 仅需 **`22.18 ms`**！
- **多切一张图在小并发下有多贵？（M5 同机消融实测）**
  - 在排查 `C=1` 下 `nano-vllm` 的 DSpark 比 vLLM 慢的原因时发现：vLLM 把草稿 5 层前向和 7 步 Markov 采样录进了 **1 张图**，而我们因主机端 `sampling_graph_key` 分支拆成了 **2 张图**，两次回放加中间衔接每轮多花 **`0.68 ms`**（占 `C=1` 整轮的 `4.2%`）。这也衍生出一条关键架构洞见：**必须先用 Triton 融合采样核把 `top_k/top_p` 变成显存张量参数消除主机分支，才能把草稿前向与采样合入唯一一张 CUDA Graph**！

---

### 2. 当 4-token 的 Graph 遇到 3-token 输入时：三道硬件级哑元隔离契约
当实际输入行数或 token 数不满录制桶大小时（例如捕捉了 `4` 的图，实际来了 `3`），必须向上匹配最小桶、在第 4 槽位填哑元数据回放、最后对输出切片 `[:3]`。**如何保证第 4 个假 token 绝不写坏 KV Cache，也绝不读出 `NaN`？**

1. **写端隔离（`slot_mapping = -1`）**：在回放前先将全缓冲 `slot_mapping.fill_(-1)`，再拷入前 3 行的真实物理槽位（`model_runner.py:213-214`）。写缓存内核 `store_kvcache_kernel` 第一行判断 **`if slot < 0: return`**，直接丢弃第 4 行的 K/V 写入。
2. **读端隔离（永久全零块 `pad_block_id = num_kvcache_blocks`）**：在 KV 池末尾专门多申请 1 个**分配器永不分配给任何真实请求的永久全零物理块 `pad_block_id`**（`model_runner.py:43-44, 161-163`），让所有 Padding 行的 `block_tables` 指向该全零块且 `context_lens = 0`（在变长验证 `batch_metadata.py:149-181` 中，多余空行直接令 `cu_seqlens_q` 重复末尾值使长度为 `0`）。
3. **变长验证的“化废为宝（Graph 补满）”**：在 M4 变长验证中，如果算法算出验证 `3` 个 token 最优、而匹配的最小 Graph 桶是 `4` 个 token，既然跑 `4` 个 token 的时间已经固定，我们**不填 `-1` 白跑，而是顺着不预见存活率 $S_{r,i}$ 排序链把排在第 4 名的真实草稿塞进第 4 槽位免费验证**！

---

## 三、编译与算子层四大实战踩坑与算子开发 ROI 裁决

### 1. 我们亲手抓到的 4 个底裤级编译/算子 Bug
1. **`torch._dynamo.config.recompile_limit = 8` 导致 Graph 与 Eager 数值分叉**：`RMSNorm` 和 `RoPE` 被 Target、Draft 及多种形状共用，超过默认 8 次重编译上限后第 9 种形状静默退回未编译 Eager 算子（浮点归约顺序改变）。显式调大 `recompile_limit = 64`（`model_runner.py:21`）后，`max_diff = 0.0` 逐位一致。
2. **上游 `RMSNorm` 在 `fp32` 下原地篡改调用方残差流（第 0 层差 135）**：上游写 `x = x.float(); x.mul_(...)`。在 `bf16` 下 `.float()` 会建新副本；但在 `fp32` 单测对拍下，**`x.float()` 直接返回原张量自身引用**，随后的 `mul_()` 和 `add_()` 当场把外面的输入张量改坏了！改为 `x.to(torch.float32, copy=True)` 后误差立消。
3. **`TORCH_LOGS=recompiles` 与冷编译缓存改变输出 token**：G4 实验证实，开启编译日志变量或新 VM 冷缓存 autotune 会改变 Inductor 生成的内核归约顺序，导致在 logit 差仅 `0.0625` 的打平位置发生翻转。正式压测严禁挂诊断变量，并强制预恢复校验 `compile-caches.tar.gz`。
4. **单进程多卡下 `torch.cuda.graph.default_capture_stream` 类级单例串卡**：见 [09 章 §二.2](/posts/llm-inference-09-parallelism-pd/)，多卡录图必须由每个 `ModelRunner` 显式传入本卡专属的 `capture_stream`。

### 2. 算子开发 ROI 铁律：什么算子绝对值得写？什么算子写了是白费力气？
基于 G4 SOL Profiler 实测账本（详见 演进全史 · 七大卡壳阶段算子评估总表）：
- **⭐⭐⭐⭐⭐ 必做高 ROI**：
  1. **Top-84 稀疏拒绝采样 + 同分溢出原地回退 Triton 核**（砍掉 `3.57 GB` 全词表读写，每轮省 `1.8–4.0 ms`）；
  2. **多查询 Verify Attention 的 GQA 打包**（换 FlashInfer `pack_gqa` 或写两段拆法 + 在线 LSE 合并 Triton 核，每轮省 `3.7–15 ms`）；
  3. **DSpark 7 步串行采样融合 Triton 核 + 合并单张 CUDA Graph**（砍掉 ~300 个小算子，每轮省 `0.8–1.5 ms`）。
- **❌ 坚决不碰的伪需求（按 Amdahl 定律直接驳回）**：
  1. **手写 `RMSNorm / RoPE / SiluAndMul`**：Inductor 已经融合到 36 层共占 `< 0.6 ms`（`< 1.5%`），手写收益 `< 0.1 ms`；
  2. **在 BF16 下用 Triton 重写线性层 GEMM**：M6 ② 在 G4 上实测了 15 个主干与草稿矩阵形状，**`torch.compile(max-autotune)` 在 12 个形状上输给 cuBLAS（仅达 `78–98%`）**，唯有升级到 **FP8 128×128 块量化** 时才有必要动 GEMM 算子。

---

## 四、深度阅读与手撕练习

1. **本项目算子评估与源码**：
   - nano-vllm 演进全史（专题深挖：七大卡壳阶段自定义算子 ROI 评估总表）
   - M6 ② · SOL 微基准（含 cuBLAS vs cuBLASLt vs Triton max-autotune 15 形状实测表）
   - 036 · 快手 AI Infra 一面 Q1–Q6 逐题解析
2. **CUDA / Triton 手撕练习**：
   - K003 · 滴滴 CUDA 基础算子（RMSNorm / Softmax / Online Softmax / SwiGLU）
   - K004 · 融合算子手写

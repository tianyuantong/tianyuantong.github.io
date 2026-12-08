---
title: 08 · 性能测量与瓶颈定位：Roofline 实测、Python GC 停顿与跨进程漂移
published: 2026-11-26
description: 从 RTX PRO 6000 实测 Roofline 拐点出发，拆解 CPython Gen2 GC 停顿归因、跨进程基准漂移与 SOL 性能账本方法论。
tags: [LLM 推理, Roofline, 性能调优, Profiler]
category: 大模型推理
draft: false
---

> 配套交互图解：[PyTorch Profiler 与 Nsight 性能调优实战看板](/demos/pytorch-profiler-nsight.html)

**前置概念**：`roofline`、`SOL`、`MBU`、`MFU`、`launch-bound`、`GC pause`、`closed-loop benchmark`、`steady-state throughput`、`run-to-run noise`、`verifier`

按“**硬件光速上限（SOL）与 Roofline 建模 $\to$ 系统级幽灵抖动排查（CPython Gen2 GC `183 ms` 停顿与 300 W 功耗墙） $\to$ 评测口径与预注册防自欺纪律（`bench-v2`、vLLM 换进程非确定性、Apple Verifier 反作弊三原则）**”整理。

---

## 一、Roofline 与 SOL（硬件光速上限）实测建模

### 1. 为什么算 MBU / MFU 必须先测硬件可达上限（SOL），且权重要剔除 `embed_tokens`？
在 Colab G4（RTX PRO 6000 Blackwell Server Edition，600 W，`sm_120`）上，我们先跑微基准锁定了真实的物理天花板（`2026-11-08-M5卡点报告.md`）：
- **BF16 矩阵乘可达峰值算力**：**`403 TFLOPS`**（标称约 `504 TFLOPS`）；
- **显存可达读带宽**：**`1.52 TB/s`**（大张量纯读 `1,520 GB/s`，读写混合 `1,488 GB/s`；标称 `1.79 TB/s`）；
- **实测算术强度拐点（Ridge Point）**：
  $$\text{Ridge Point} = \frac{403\text{ TFLOPS}}{1.52\text{ TB/s}} \approx \mathbf{265\text{ FLOP/Byte}}$$
  对 BF16 线性层（每个权重占 2 Byte、每行输入做 2 FLOP 乘加），算术强度严格等于输入 token 行数 $T$——即 **`约 265 行并发 token`** 就是从 `memory-bound` 跨入 `compute-bound` 的物理分水岭！
- **M0 审计修正 MBU 分母（剔除 `embed_tokens`）**：
  - Qwen3-8B 全参数 `8.19B × 2B = 16.4 GB`，但词嵌入表 `embed_tokens`（`151936 × 4096 × 2B = 1.24 GB`）在 Decode 阶段只按 token ID 查几行，绝不会全表扫进显存！
  - 真正每步必读的是 36 层 Transformer + `lm_head` 共 **`15.14 GB`**。按可达带宽 `1.52 TB/s` 计算，纯读权重的物理下限（SOL）为 **`9.96 ms`**；我们 `k0` 普通解码在 `C=1` 下整步实测 **`12.21 ms`**，其中矩阵乘 `10.57 ms`，跑到可达带宽的 `94%`；整步 MBU `82–84%`。

### 2. 用一张表看懂一轮投机解码的时间去哪了（G4 `C=1` vs `C=64` SOL 账本）

| 阶段 / 模块 | `C=1`（验证 8 行 $\ll 265$） | `C=64`（验证 512 行 $\gt 265$） | 硬件 SOL 效率与定位结论 |
|---|---:|---:|---|
| **`k0` 普通一步** | `12.21 ms` | `21.22 ms` | `C=1` 矩阵乘 `10.57 ms`，达可达带宽 **`94%`**；`C=64` Attention `7.64 ms`（达带宽 **`86–94%`**），基线已贴紧物理极限 |
| **1. `propose`（5 层草稿 + 7 步采样）** | `4.02 ms` | `7.73 ms` | 线性层达 **`87–91%`**；慢在：① 5 层 `q_len=7` Attention 仅达带宽 `61%`；② 7 步循环发射 ~385 个小算子（`launch-bound`）及 `272 MB` `.zero_()` |
| **2. `verify`（36 层目标模型验 8 位）** | `12.56 ms` | **`38.11 ms`** | • **GEMM `23.91 ms`**（达 `403 TFLOPS` 峰值的 **`80%`**）$\to$ 算力撞墙，逼出 **M4 变长验证** 砍行数（`512 → 284` 行，省 `8.55 ms`）！<br>• **36 层 Attention `13.26 ms`**（`L=2600` 涨至 `30.54 ms`，仅达带宽 **`61%`**）$\to$ 揪出 FA2 关闭 GQA 打包，换 **FlashInfer** 追回 `29–61%`！ |
| **3. `ctx_store`（写 5 层草稿上下文）** | `0.28 ms` | `1.68 ms` | 投影 GEMM 达峰值 **`93%`**；GPU 极快，但在图外调 10 次 `@torch.compile` 包装器，成了 **CPython Gen2 GC `183 ms` 停顿**的引爆点 |
| **4. `accept`（拒绝采样 + 残差）** | `0.35 ms` | **`2.11–4.19 ms`** | GPU 忙占 `99%`，在 `[512, 151936]` `fp32`（`311 MB`）上搬运 `3.57 GB` 显存 $\to$ 贯穿 **Top-84 稀疏契约** 缩 `1,809×` 至 `172 KB` |

---

## 二、系统级幽灵慢轮与环境陷阱破案实录

### 1. 为什么单并发跑到第 3,544 轮（57.3 秒）会突然蹦出 `183 ms` 的 `ctx_store` 尖峰？
> 详见 D006 专篇 与 `2026-10-31-ctx_store慢轮诊断.md`。

1. **剥洋葱式反证**：
   - 在 `DFlash C=1` 中，正常一轮 `15.7 ms`（其中 `ctx_store` 仅 `0.26 ms`），却在第 `3206`、`7552`、`12553` 步突然蹦出 `214–383 ms` 的巨型慢轮，且 100% 落在 `ctx_store`！
   - 挂上 `cudaEventQuery` 与 `gc.callbacks` 探针抓获真凶：**GPU 早在 `0.25 ms` 就执行完毕了**，是 CPU 主线程在 `ctx_store` 内部被 **CPython 第 2 代（Gen2）全量垃圾回收（耗时 `247, 329, 415 ms`）** 同步挂起，未能及时录下段尾的 CUDA Event！
2. **为什么相邻触发步数的老年代对象严格呈 `1.252×` 几何级数拉长？**
   - CPython 分代 GC（默认阈值 `(700, 10, 10)`）在 `Modules/gcmodule.c` 中对 Gen2 设有一条硬性防抖比例门槛：必须满足 **`long_lived_pending / long_lived_total > 25%`** 才触发全量双向链表扫描！
   - 模型加载后老年代常驻约 39–55 万个容器对象；测量循环每轮新建约 11 个 Python 记账/Event 包装对象晋升进老年代。每次触发 Gen2 扫描后，老年代基数膨胀为原来的 **$1 + 0.25 = 1.25$ 倍**，因此下一次攒够 25% 所需的轮次严格放大 **`1.252×`**！
   - **为什么偏偏炸在 `ctx_store`？** 因为 `propose` 和 `verify` 跑在 `CUDA graph` 内（几乎零 Python 对象分配），唯独 `ctx_store` 跑在 Graph 外且每轮调 10 次 `@torch.compile` 包装器，密集触发 `PyObject_GC_Alloc` 撞线！
3. **为什么单调 `gc.freeze()` 对长跑评测不够用？**
   - `gc.freeze()` 只把预热前已有的静态对象移入永久代；如果压测脚本在运行期每轮往全局列表追加结果字典/Event，这批运行期新对象依然会进 Gen2 并跨过 25% 门槛！完整治法是：**预热后 `gc.collect()` + `gc.freeze()` + 拉高 Gen2 阈值 `gc.set_threshold(700, 10, 10000)`（或测量窗内 `gc.disable()`）**。

### 2. NTU 集群 300 W 功耗墙导致的 `C=64` 性能反转
- 同为 RTX PRO 6000 Blackwell，把代码从 600 W 实例迁到 NTU 集群时，24 次运行**逐 token 100% 相同**，`C=1` 加速比（`2.07–2.20×`）完全一致，唯独 `C=64` 下 DSpark 从 `1.15×` 跌到 **`0.92×`（倒挂）**！
- **原因（推断）**：集群把 GPU 功耗上限锁在 **`300 W`**。`C=1` 也顶在 300 W，但它是 `memory-bound`，SM 频率只压到 `2130–2270 MHz`；`C=64` 一次 Verify 算 512 行，DSpark 的 **SM 频率压到约 `1610 MHz`**（同档普通解码约 `1800 MHz`），`verify` 从 `36.7 ms` 涨 47% 到 `54.0 ms`。按预注册判据，功耗是不是原因没下结论：Nebius 上运行中的频率没记过，集群上又改不了功耗上限做对照。
- **教训**：跨环境对拍性能必须先核查 `nvidia-smi -q -d POWER,CLOCK` 的功耗上限与满载频率压降。

---

## 三、防自欺的评测纪律与跨引擎对照灵光

### 1. 从 9 月翻车到 `bench-v2` 预注册评测体系
1. **闭环稳态窗口 `Q_steady` vs 全程吞吐 `Q_full`**：
   - 在 `prefill-first` 下，一次性塞入 48 条请求测出的逐请求 `TPOT`（`362 ms`）其实测的是排在后面的 Prefill 等待时间；而全程最后 40% 的步数处于并发不满的排空尾巴。
   - `bench-v2` 规定：保持在途并发恒为 $C$（完一条补一条），`Q_steady` 只截取**第一个满批非 prefill 步到最后一个满批非 prefill 步**之间的稳态窗口；但在验收切块/轮流调度（M5）或跨引擎对比（M6 ③）时，必须同时核对 `Q_full` 与全部相邻交付的 `ITL`。
2. **先量噪声地板 $N_t$，再谈有没有收益**：
   - **单卡同进程重跑噪声 $N_t$**：同配置同 seed 跑两遍（输出逐 token 相同），G4 上 `nano-vllm` 的 $N_t$ 仅 **`0.08%–0.23%`**；判快硬门槛为 **所有 seed 同号且中位数 $> 1 + 2N_t$**。
   - **M6 ③ 重大发现：vLLM 换进程非确定性带来 `5.9%` 的工作量波动（`2026-11-09-M6-③-vLLM同机结果.md`）**：
     - 在 M6 ③ 同机对比 `nano-vllm` 与 `vLLM 372477d2` 时，我们发现 `nano-vllm` 的 45 对跨进程重跑 **100% 逐 token 相同（吞吐差 $\le 0.23\%$）**；
     - 而 **vLLM 在完全相同的配置和同一个 seed 下，换一个新进程跑，45 对重跑中有 37 对生成的 token 序列发生了变化，导致吞吐最多相差 `5.93%`**（token 相同的 8 对仅差 `0.06%`）！
     - **核心方法论**：跨引擎对比时，如果只拿 `nano` 自身的 `0.2%` 计时噪声当门槛，就会把 vLLM 换进程改变输出长度/接受率带来的 `5.9%` 工作量波动误判成性能胜负！因此协议 v2.7 强制从“两边整组重跑的比值偏离”中提取跨引擎噪声门槛 $N_1, N_2$。

### 2. Apple RSI-Inference Bench 的三条 Verifier 铁律（D005 调研）
1. **接受长度守门（Acceptance Length Gate）**：投机解码优化中，若把草稿改差（接受长度明显下跌）换取单步变快，直接判 `0` 分失败（*"making the draft cheaper by making it worse is not a speedup"*）。
2. **空补丁噪声底（Null-Patch Noise Floor）**：用只加两行注释的空补丁实测加速比偏离 `1.00×` 的幅度（如 `1.03×`），任何低于噪声底的优化不计收益。
3. **源码改动与调参隔离**：只改启动参数归为 `category=config` 计 `0` 分；且必须同时守住多流 `TTFT` 不退化（$\ge 0.95\times$）。

---

## 四、深度阅读与实测报告

1. **本项目诊断与复盘**：
   - nano-vllm SOL 建模与 M4–M6 深度复盘 · SOL 交互看板（HTML）
   - D006 · CPython Gen2 GC 183ms 停顿与 1.252× 几何级数推导
   - D005 · 智谱 Infra Agent 与 Apple RSI-Inference Bench 调研
   - 2026-11-08 M5 卡点报告（G4 SOL 逐算子账本） · 2026-11-09 M6 ③ vLLM 同机结果
2. **方法论参考**：
   - 论文性能口径与我们的测法 · BBuf 推理工程选读（§1 框架同层排查 & §6 性能结论边界）
   - 基础速查卡：02 — Serving Metrics · 10 — Benchmark Playbook · 11 — Negative Results

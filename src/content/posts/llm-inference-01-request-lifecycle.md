---
title: 从按下回车到第一个字出现
published: 2026-11-19
description: 你发给模型的一句话，先在哪儿排队，又在什么时候变成了屏幕上的第一个字？
tags: [LLM 推理, Continuous Batching, Chunked Prefill]
category: 大模型推理
draft: false
---

把一个短问题和一篇长文一起交给模型。短问题先答完，程序怎么知道哪个答案该还给谁？如果第三个人这时也发来一篇长文，前两个人会跟着等吗？

我们从 `generate` 开始，跟着一次请求走过 nano-vLLM。

> 动手试试　[发给模型的第一句话，先到了哪儿？](/demos/nanovllm-source-learning.html)

## 一、从排队到拿到答案

1. **入队。** 引擎检查输入长度，给每个请求编个号。
2. **读输入。** 模型先处理提示词，这一步叫预填充（Prefill）。
3. **接着写。** 模型一次往下生成一个词元（Token），这一步叫解码（Decode）。调度器每轮决定哪些请求一起跑。
4. **交卷。** 谁先写完谁先退出。等这一批都完成，引擎按最初的编号把答案排好。

<details>
<summary>对照代码里的函数和队列</summary>

```
prompts ──► add_request (校验 prompt + max_tokens + k <= max_model_len，分配递增 seq_id)
               │
               ▼
         [ waiting 队列 ] ──► Scheduler.schedule()
                                ├─ 1. 若 waiting 非空且物理块够用：优先跑 Prefill（仅队首第 1 条允许切块 Chunked Prefill）
                                └─ 2. 若本步未排 Prefill：将 running 队列送入 Decode / Speculative Verify 步
               │
               ▼
         ModelRunner.run() ──► 采样 / 拒绝采样 ──► postprocess (逐 token 推进状态、检查 EOS / max_tokens)
               │
               ▼
         本步结束的序列放入 finished 字典 ──► 全部完成后按 seq_id 排序返回（保证输出顺序与输入一致）
```

</details>

---

## 二、排队、返回顺序和中途插进来的长请求

### 1. 请求入队、保序返回与边界陷阱
- **准入预算必须算上投机步长 $k$**：判断请求能否装进显存上下文的公式是 `len(prompt) + max_tokens + k <= max_model_len`（`llm_engine.py:90-92`），因为最后一轮投机验证最多会额外往序列末尾探出 $k$ 个候选槽位。
- **异步完成与 `seq_id` 重排保序**：在 `continuous batching` 下，短输出请求会比长输出请求提前几十步结束离开 `running` 队列。如果按完成先后追加进返回列表，调用方拿到的答案就会张冠李戴；因此引擎在 `add_request` 时分配单调递增的 `seq_id`，每步将刚结束的请求存入字典，最后按 `seq_id` 排序还原输入顺序。
- **逐条入队的异常残留隐患**：若 `generate([P0, P1])` 中 `P0` 合法入队而 `P1` 超长抛异常，未清理 `waiting` 队列会导致下次调用 `generate([P3])` 时把残留的 `P0` 一并跑完返回。生产接口要么做全批前置校验，要么在异常分支清空本次入队序列。

### 2. Prefill 与 Decode 的物理分野及 `prefill-first` 停顿税
- **为什么两阶段算子特征截然不同**：
  - **Prefill（首字计算阶段）**：一次输入整段 Prompt（数百至数千 token），所有位置共享同一份模型权重做大矩阵乘，算术强度远超硬件拐点（RTX PRO 6000 实测拐点为 **`265 FLOP/B`**），属于典型的 **`compute-bound`（算力受限）**，走 Eager 模式（`flash_attn_varlen_func`）。
  - **Decode（逐词生成阶段）**：每条请求每步只输入 `1` 个最新 token（投机验证输入 `1+k = 8` 个），算力单元绝大部分时间在等从 HBM 搬运 `15.14 GB` 权重，属于 **`memory-bound`（访存受限）** 与 **`launch-bound`（启动开销受限）**，必须靠 `CUDA graph` 消除 CPU 发射间隙。
- **`prefill-first` 对在途 Decode 的停顿税（Pause Tax）**：
  - 在不具备混合步（Mixed Step）的极简调度器中，每步要么全跑 Prefill、要么全跑 Decode。只要 `waiting` 队列有新请求进来，在途的 Decode 请求就必须暂停等待 Prefill 跑完（单条 1K Prompt 约 `52 ms`）。
  - **M5 与 vLLM 同机消融实测**：vLLM V1 支持在同一个 Step 里把新请求的 Prefill token 与在途请求的 Decode token 拼进同一个 `[T, H]` 展平张量做前向（`C=8` 下比纯 Prefill 只多花 `3 ms`，就顺手产出了 7 条在途请求的 Decode token，省掉了单独跑一轮 `19.5 ms` 的 Decode）。我们在 M5 实测确认：缺少 Mixed Step 在 `C≥8` 下会让端到端稳态吞吐少 **`2.6–5.7%`**。

### 3. 切块预填充（Chunked Prefill）的状态不变量
- **单队首切块约束**：当剩余 token 预算不足以装下一条完整长 Prompt 时，只允许对 `waiting` 队首的第一条请求切块（`scheduler.py:86`）。在整条 Prompt 的所有分块全部算完之前：
  1. 该序列一直留在 `waiting` 队头（不进 `running`），靠 `num_cached_tokens` 记录已算完的前缀进度；
  2. **中间分块产生的采样 token 必须丢弃**：只有最后一个分块算完整个 Prompt 时，抽出的首个生成 token 才能追加进序列并移入 `running`。若误把中间分块的采样结果追加进序列，不仅会在输出开头塞进“猜 Prompt 中间词”的假 token，还会在误触 EOS 时因序列尚不在 `running` 队列而触发 `ValueError`。

### 4. 模型层跨层特征导出的“融合残差漏加”大坑
- **现象与机理**：在接入 DFlash / DSpark / EAGLE-3 等需要读取 Target 模型中间层特征（如 Qwen3-8B 的第 `1, 9, 17, 25, 33` 层）的架构时，主流推理框架（vLLM / SGLang / `nano-vllm`）为了省一次显存读写，都会把残差加法 `x + residual` 融进**下一层开头**的 `RMSNorm.add_rms_forward(x, residual)` 中。
- **硬核代码契约**：这意味着当前层 `DecoderLayer.forward` 返回的 `(hidden_states, residual)` 里，`hidden_states` 仅仅是当前层 MLP 的输出，**还没有加上残差流**！导出跨层特征 `aux_out` 时，必须显式计算 **`hidden_states + residual`**（`qwen3.py:186-189`）。如果直接导出 `hidden_states`，张量形状完全合法、运行零报错，但草稿模型看到的特征分布全错，接受长度会直接塌缩到 1。

---

## 三、延伸阅读和源码材料

1. **本项目源码带学**：01 · 一次 generate 的全过程（题目） · 答案要点与行号证明
2. **项目全史复盘**：nano-vllm 投机解码演进全史（阶段零～阶段二） · 从单 Token 到智算中心交互图解
3. **工业界框架精读**：
   - DeepInfer 精读 01 · 全景：一个请求的旅程
   - vLLM Study Group：01 · 模型接入 · 03 · vLLM 请求全过程 · 24 · DeepInfer 推理架构
   - 基础速查卡：01 — LLM Inference Pipeline · 03 — vLLM Code Map

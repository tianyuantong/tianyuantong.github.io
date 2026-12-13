---
title: 人一多，投机解码怎么反而慢了？
published: 2026-12-01
description: 从一次单并发到高并发的加速比回落出发，梳理 Draft-Verify 的时序开销、算术强度变化与工程边界。
tags: [LLM 推理, Speculative Decoding, 系统笔记]
category: 技术笔记
draft: false
---

有个人在等模型写答案。我先让小模型猜几个字，再让大模型一次看完。猜得准，就能少跑几轮大模型。换成一群人同时等答案，这招还管用吗？

一条请求单独跑时，显卡经常在等权重从显存里搬出来。把很多条请求凑成一批，同一份权重就能多用几次。这时再塞进一堆等着验证的草稿，显卡就得多做不少计算。

[先走一轮投机解码](/demos/nanovllm-speculative-decoding-3b1b.html)，再看这笔账。

## 一轮 Draft-Verify 的真实时序

先看一轮标准投机解码在引擎里的控制流。小模型（Draft Model）先连续猜出 $\gamma$ 个候选 token，随后大模型（Target Model）在一次前向传播里并行验证这 $\gamma + 1$ 个位置：

```mermaid
flowchart TD
    A["输入前缀 KV"] --> B["Draft 连续前向 γ 步"]
    B --> C["Target 单次并行验证 γ+1 位置"]
    C --> D{"逐位拒绝采样"}
    D -->|"接受 k 个"| E["追加 k+1 个有效 Token"]
    D -->|"出现首个拒绝"| F["回滚多余 KV 块并重采样"]
    E --> G["进入下一轮"]
    F --> G
```

这里藏着两个固定成本：
1. **Draft 串行延迟**：小模型再轻，也要串行启动多轮 kernel。
2. **验证冗余 Token**：若候选长度为 $\gamma$，但平均只接受 $\tau$ 个有效 token，剩下未通过验证的位置在 Target 前向里消耗的算力就成了纯开销。

## 算术强度与加速比判据

设单步 Target 解码耗时为 $T_{\text{target}}(B)$，一轮投机验证（批大小 $B$、每请求验证 $\gamma+1$ 个 token）耗时为 $T_{\text{verify}}(B, \gamma+1)$，Draft 阶段总耗时为 $T_{\text{draft}}(B, \gamma)$。若每轮期望产出 $\tau$ 个新 token（含 bonus token，$\tau \ge 1$），则端到端吞吐加速比为：

$$
S(B) = \frac{\tau \cdot T_{\text{target}}(B)}{T_{\text{draft}}(B, \gamma) + T_{\text{verify}}(B, \gamma + 1)}
$$

为什么 $B=1$ 时 $S(B)$ 好看，而 $B$ 变大后迅速缩水？核心分水岭在于**算术强度（Arithmetic Intensity，每搬运 1 字节显存数据所执行的浮点运算次数）**：

| 负载状态 | 总有效 Token 数 $B \times (\gamma+1)$ | 瓶颈位置 | $T_{\text{verify}}$ 相对 $T_{\text{target}}$ 的倍率 |
| :--- | :--- | :--- | :--- |
| **低并发（$B=1\sim 4$）** | 远低于硬件 Roofline 拐点 | 显存带宽受限（Memory-bound） | 接近 $1.0\times \sim 1.15\times$（权重只读一次，多验证几个 token 几乎白送） |
| **中并发（$B=8\sim 16$）** | 逼近硬件 Roofline 拐点 | 带宽向算力过渡 | 升至 $1.4\times \sim 1.8\times$，注意力与线性层开始排队 |
| **高并发（$B \ge 32$）** | 越过硬件 Roofline 拐点 | 算力受限（Compute-bound） | 接近线性增长，未命中的候选 token 直接挤占有效吞吐 |

:::important[工程结论]
投机解码本质上是拿**原本闲置的算力**去换**显存读取次数的减少**。当高并发批处理已经把 GPU 算力喂饱时，“白送的算力”不再存在，此时应当缩短候选步长 $\gamma$ 或动态旁路回退到标准解码。
:::

## 拒绝采样与回滚最小实现

验证阶段保证输出分布与原模型严格一致的关键，是逐位置比较目标分布 $p(x)$ 与草稿分布 $q(x)$ 的比值：

```python title="rejection_sampler.py" {9-15}
import torch

def speculative_verify_step(
    draft_tokens: torch.Tensor,   # [B, gamma]
    target_probs: torch.Tensor,   # [B, gamma + 1, V]
    draft_probs: torch.Tensor,    # [B, gamma, V]
) -> tuple[list[list[int]], torch.Tensor]:
    batch_size, gamma = draft_tokens.shape
    accepted_batches: list[list[int]] = []

    for b in range(batch_size):
        accepted: list[int] = []
        for i in range(gamma):
            tok = int(draft_tokens[b, i].item())
            ratio = target_probs[b, i, tok] / (draft_probs[b, i, tok] + 1e-12)
            if torch.rand((), device=target_probs.device) < torch.clamp(ratio, max=1.0):
                accepted.append(tok)
            else:
                # 触发拒绝：从残差分布 max(0, p - q) 重采样一个修正 token 后截断
                residual = torch.clamp(target_probs[b, i] - draft_probs[b, i], min=0.0)
                residual /= residual.sum()
                accepted.append(int(torch.multinomial(residual, 1).item()))
                break
        else:
            # 全部命中：额外收下第 gamma + 1 个位置的 bonus token
            bonus = int(torch.multinomial(target_probs[b, gamma], 1).item())
            accepted.append(bonus)
        accepted_batches.append(accepted)

    return accepted_batches
```

在支持 Prefix Cache 与 Paged KV Cache 的引擎中，一旦第 $i$ 步发生拒绝，调度器还必须把预分配给后续候选位置的物理槽位状态回滚干净，避免脏键值污染下一轮解码。完整引擎实现可以翻看下面的仓库：

[在 GitHub 上看 nano-vLLM 投机解码源码](https://github.com/tianyuantong/nano-vllm-speculative-decoding)

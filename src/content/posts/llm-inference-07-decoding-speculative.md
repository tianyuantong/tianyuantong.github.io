---
title: 07 · 解码与采样：四代投机解码演进、DFlash/DSpark 与变长验证
published: 2026-11-25
description: 从采样策略讲到四代投机解码演进，深挖 DFlash/DSpark 1 步扩散、Top-84 稀疏契约、变长验证与零擦除 KV 回滚。
tags: [LLM 推理, Speculative Decoding, DFlash, DSpark]
category: 大模型推理
draft: false
---

> 配套交互图解：[nano-vLLM 投机解码 3b1b 交互动画](/demos/nanovllm-speculative-decoding-3b1b.html)

**前置概念**：`speculative decoding`、`rejection sampling`、`DFlash`、`DSpark`、`Markov head`、`non-anticipating property`、`STS`、`ECE`、`launch-bound`

按“**基础采样与无损拒绝采样数学原理 $\to$ 草稿路线演进（独立小模型 $\to$ EAGLE-3 $\to$ DFlash 并行块 $\to$ DSpark Markov 头） $\to$ 采样算子与 CUDA Graph 破局（单 Generator、外置噪声、Top-84 稀疏契约） $\to$ M4 置信度变长验证与跨负载反事实反转**”的完整脉络整理。

---

## 一、投机解码演进全景图（从 0.6B 到 DFlash $\to$ DSpark $\to$ 变长验证）

```
[第一代：0.6B 独立草稿 (k=3)]
  痛点：串行跑 3 步 × 28 层 = 84 层小算子 + 全接受需 catch_up；C=32 打平 (1.00×)，C=64 倒挂 (0.85×)
   │
   ▼
[第二代：DFlash 5 层并行块草稿 (k=7，M2)]
  突破：Target 导出 5 层 (hidden+residual) → project_context 写草稿 KV → [anchor, 6×MASK] 一次 5 层非因果前向同时提 7 个词！
  局限：块内 7 个位置独立采样，第 2、3 位不知道第 1 位抽了什么词，条件接受率从 0.65 掉到 0.59
   │
   ▼
[第三代：DSpark 低秩 Markov 头 + Top-84 入图采样 (k=7，M3)]
  突破：在 DFlash Base Logits 上逐位加 Rank-256 Markov(d_{j-1}) 偏置（条件接受率升至 0.66/0.67，每轮多产 7-12% token）；
       外置指数噪声 + Top-84 候选空间截断录进 CUDA Graph → C=1 达 2.08-2.20×，C=32 达 1.44×，C=64 达 1.14×
   │
   ▼
[第四代：STS 置信度校准 + 变长验证调度 (dspark_var，M4)]
  突破：C=64 定长验 512 行越过 265 行 Roofline 拐点（后段位置存活率仅 6.6-13.8%）；
       用 STS 温度校准置信度（ECE 0.076→0.027），严守 non-anticipating 跨请求分配验证预算 → C=64 净快 +8.91% (升至 1.25×)！
```

### 附：DFlash / DSpark 的底层设计灵光（1 步掩码扩散 + 首尾锁死坐标系特征蒸馏）
为什么 `DFlash / DSpark` 仅凭 **5 层**草稿网络、单次前向 `[a, mask, mask, mask, mask, mask, mask]` 就能一次猜准后续 6 个位置？其核心物理直觉来自三个跨界组合（详见 D007 §五）：
1. **`[a, mask×6]` 块并行 = 1 步掩码块扩散（1-Step Masked Block Diffusion）**：
   - 将掩码扩散语言模型（LLaDA / Block Diffusion）压缩到极致（扩散步数 $T=1$）：以 Target 刚验证通过的真实词 `a` 为锚点，后续 6 个槽位填入共享的 `mask_embedding` 占位符，开启**块内双向非因果（Non-causal）Attention**，让 7 个位置在 5 层内互相交换局部语法线索、单次前向填平 6 个空位。
2. **为什么 5 层就够？首尾锁死坐标系 + 跨层特征蒸馏（Feature Distillation）**：
   - **首尾复用并冻结 Target 权重**：草稿不训练自己的词表嵌入与分类头，而是**直接共享并冻结 Target 8B 的 `embed_tokens` 和 `lm_head`**！输入与输出被严丝合缝锁死在 Target 的同一套 `4096` 维几何空间里。
   - **抽取 `[1, 9, 17, 25, 33]` 五层拼接并故意避开最后一层（Layer 35）**：Target 共 36 层（`0..35`），等间距抽取浅层词法（Layer 1）、中层句法（9/17/25）与深层语义（33）共 `20480` 维，经 `fc(20480→4096)` 压缩注入每层 KV。故意不取最后一层 Layer 35，是因为第 35 层特征已过度坍缩到“预测紧接着的第 1 个词”，而第 33 层仍保留未来几个词的完整句子级意图；草稿的 5 层网络无需从零理解语言，只需在锁死的坐标系里做**跨步长空间外推捷径（Shortcut Extrapolation）**。
3. **DSpark 的点睛一笔：用 `Rank-256 Markov Head` 补回块内模态崩溃**：
   - 1 步非因果扩散的死穴是 7 个位置独立采样导致块内词与词之间“互不通气”（如同时猜 `" look"` 与 `"Looking"`）。DSpark 不破坏 5 层 Transformer 的并行前向，只在最后一层输出后挂极轻量的 `Rank-256 Markov Head`（`0.078 GFLOPs`），根据前一步刚抽出的真实词 ID $d_{j-1}$ 修正当前步 Logits，条件接受率从 `0.59` 跃升至 `0.66–0.67`。

---

## 二、核心机制与工程灵光（合并去重）

### 1. 无损拒绝采样（Rejection Sampling）与随机数向量化铁律
1. **非 Greedy 下为什么拒绝采样能 100% 保持目标模型分布 $p(x)$？**
   - 草稿按分布 $q(x)$ 抽出候选词 $d$，目标模型算出真实分布 $p(x)$：
   - **接受分支**：以概率 $\min\big(1, \frac{p(d)}{q(d)}\big)$ 接受 $d$，此时词 $x$ 被抽中且被接受的联合概率为 $q(x) \cdot \min\big(1, \frac{p(x)}{q(x)}\big) = \min(p(x), q(x))$；
   - **拒绝与残差重采分支**：总拒绝概率为 $1 - \sum_x \min(p(x), q(x)) = \sum_x \max(0, p(x) - q(x))$。一旦拒绝，从归一化残差分布 $p_{\text{res}}(x) = \frac{\max(0, p(x) - q(x))}{\sum_{x'} \max(0, p(x') - q(x'))}$ 中重采一个保底词（Bonus/Recovery Token）；
   - **两者相加**：$\min(p(x), q(x)) + \max(0, p(x) - q(x)) \equiv p(x)$，在任意温度、top-k、top-p 下与纯 Target 采样**数学上 100% 严格同分布**！
   - **工程防 `NaN` 细节（`spec_sampler.py:114`）**：判定接受时，代码绝不写除法 `u < p / q`，而是写成乘法 **`u * q < p`**，从根源上规避 $q=0$ 时除零产生 `NaN`。
2. **灵光 ①：为什么绝不能给每条请求配独立的 `torch.Generator`？（PR #6 负结果破案）**
   - 我们在第一版引擎中为了追求“单条请求跨不同 batch 绝对复现”，给每条请求配了独立 `RequestRNG`。因为 PyTorch 的 `exponential_` 不支持跨多个 `Generator` 批处理，采样退化为 Python `for` 循环，每条请求每轮向 GPU 发射 ~225 个微型算子（**典型 `launch-bound`**）。
   - 最小二乘回归证实：每多 1 条请求，CPU 发射采样小算子就要多花 **`2.80 ms/req`**，`B=4` 时光采样就花了 `11.2 ms`（跟 8B 模型完整前向 `11.0 ms` 一样贵！），直接导致 48 请求测试倒挂变慢 `3.5%`。
   - **铁律**：全引擎必须**共享唯一一个 GPU `torch.Generator`**，一次生成整个 `[B, k, V]` 的噪声矩阵，配合单次 `.tolist()` 同步。

---

### 2. DSpark 串行采样入图与“Top-84 稀疏张量契约”
DSpark 的 7 个草稿位置具有串行 Markov 依赖：$d_j \sim q_j(\cdot \mid \text{base\_logits}_j + \text{Markov}(d_{j-1}))$。
1. **灵光 ②：外置指数噪声，把带随机数的 7 步串行采样录进 CUDA Graph（`speculative.py:190-266`）**
   - 在指数竞赛（Gumbel-Max 等价形式）$\arg\max_i (q_i / E_i)$ 中，**标准指数分布噪声 $E_i \sim \text{Exp}(1)$ 与概率分布 $q_i$ 完全独立**！
   - 因此在 `sampling_graph.replay()` **之前**，先在图外用主 `Generator` 一次性抽好 7 步所需的指数噪声拷入静态显存缓冲 `sampling_noise`，图内只跑纯确定性的矩阵加、截断归一化和 `argmax`。既消除了 360 个小算子的 CPU 发射开销，又做到 Graph 与 Eager **100% 逐位一致**！
2. **灵光 ③：Top-84 候选空间裁剪与 `311 MB → 172 KB`（缩小 1,809 倍）稀疏契约**
   - **Propose 侧破局（M3 T6）**：开启 `top_k=20` 时，排名 20 以外的词截断后概率恒为 `0`。为防 `bf16` 下第 20 名边界出现并列同分（ties），先取前 **`84` 个候选（`max_top_k 20 + TIE_MARGIN 64`，M5 在 187,383 行实测 0 溢出）**，只在 `[B, 84]` 极小张量上算 softmax 与指数竞赛，单轮立省 `0.54–0.94 ms`，一举让 DSpark 在全并发段反超 DFlash！
   - **Accept 侧深水区破局（M5/M6 SOL 诊断）**：M3 留下了架构债——为了迎合下游 `accept_random` 的全词表接口，每轮在 `propose` 先对 `272.3 MB` 的 `_g_draft_probs` 做 `.zero_()` 再 `scatter_`；而 `accept` 在 `[512, 151936]` `fp32`（**`311 MB`**）全词表上读写 ~20 遍（总流量 **`3.57 GB`**，`C=64` 耗时 `4.19 ms`），另外 `topk` 前先转 `fp32` 还导致 `radixFindKthValues` 多扫一倍字节！
   - **数学等价终局**：残差分布 $\max(p(v)-q(v), 0) > 0$ **只在 $p(v) > 0$ 处才可能非零**（即残差非零支撑集 100% 是 Target Top-84 的子集）！直接在原生 `bf16` 上取 Target Top-84，让 Draft 与 Target 全程只传 `(ids [*, 84], probs [*, 84])` 并在单 Triton 核内完成对齐与残差采样（内置 `cand_val[83] == threshold` 极端同分原地回退），工作集从 `311 MB` 骤降至 **`172 KB`（缩小 `1,809 倍`，完全驻留片上 L2 Cache）**，每轮净省 `1.8–4.0 ms`！

---

### 3. M4 置信度变长验证（`dspark_var`）：三大数学护栏与“反事实二次反转”

```
7B 个候选位置 ──► STS 温度校准 c_{r,i} (ECE 0.076→0.027)
                     │
                     ▼ 构造前缀存活率 S_{r,i} = ∏_{m=1}^{i-1} c_{r,m+1} (只看 <i，严守 non-anticipating!)
              全批按 S_{r,i} 降序排列
                     │
                     ▼ 遍历 n = B..7B，用【线性插值成本 t_interp】找最大化预期吞吐的 n*
                     │
                     ▼ 匹配最小 Verify CUDA Graph 桶 G = ceil(B + n*)，顺着排序链【免费补满】到 G！
```

1. **护栏 ①：为什么偷看当步置信度会破坏无损分布？（`non-anticipating property` 不预见条件）**
   - 在 DSpark 中，第 $i$ 步抽出的草稿词 $d_{r,i}$ 会通过 Markov 头决定下一步的置信度 $c_{r,i+1}$。如果调度器看了一眼 $c_{r,i+1}$ 再回头决定“要不要把 $d_{r,i}$ 送去验证”，就会导致容易让下一步高置信度的常见词被优先送检、生僻词被截断不验，从而扭曲草稿有效分布（论文附录 A 反例证实词频会从 `0.70` 被扭曲到 `0.85`）！
   - **解法**：第 1 个草稿必验（$S_{r,1}=1$）；第 $i \ge 2$ 个草稿的存活率定义为 $S_{r,i} = \prod_{m=1}^{i-1} c_{r,m+1}$——它**只依赖 $d_{r,1} \dots d_{r,i-1}$，完全独立于 $d_{r,i}$ 本身的抽样结果**！
2. **护栏 ②：线性插值停步 + Graph 桶免费补满（`verify_schedule.py:32-49`）**
   - Verify CUDA Graph 按离散桶（如 `256, 272, 288`）捕获，真实耗时是阶梯函数。若在阶梯函数上贪心寻优，桶内耗时不变永不停步、桶边界耗时跳变永不敢跨桶！
   - 因此**停步决策用线性插值平滑成本 $\hat{t}_{\text{interp}}$** 找最优 $n^*$；找到后，既然向上取整的 Graph 档位 $G = \lceil B+n^* \rceil_{\text{graph}}$ 的耗时钱已经付了，就顺着同一条 $S_{r,i}$ 排序链**免费把排名靠前的剩余真实草稿补满到 $G$**（把原本要填 `-1` 白跑的 Padding 槽位变成白送的额外接受率！）。
3. **护栏 ③：11-08 跨负载反事实回放与“二次反转”洞见（面试王牌故事，`2026-11-08-固定总数回放结果.md`）**
   - **第一幕（单负载回放质疑论文）**：在 D48 面板上做反事实拆解发现，把每轮总预算锁死在固定值 $T=48/96/128/256$、仅按存活概率在请求间分配名额（`C=64` `+17.39%`），与论文算法 1 动态选总数（`+17.38%`）**完全打平（差距 $\le 0.06\%$）**！说明在单一固定负载下，100% 的收益都来自“**把名额从难猜请求挪给好猜请求**”。
   - **第二幕（跨负载实验自我证伪与反转）**：当我们把 D48 调出的静态表（`C=32` 固定 $T=128$，每行平均 4 个）搬到 1.5 倍高接受率的 DeepSpec 评测集（平均接受 `4.52` vs D48 `2.88`）时，**固定表比老老实实验满 8 个反而慢了 `12.29%`**（大量好猜的草稿被 `T=128` 强行腰斩）！而论文的**算法 1 感知到整体置信度变高，自动把 `C=32/64` 的平均总预算从 `148 / 285` 推高到 `195 / 384`，依然稳拿 `+2.59% / +8.53%` 正收益**！
   - **最终定论**：“按存活概率分名额”挣的是单负载瞬时效率，“算法 1 动态选总数”买的是**跨负载免调参的自适应性**。

---

## 三、深度阅读与源码材料

1. **本项目全景复盘与问答**：
   - nano-vllm 投机解码演进全史（阶段一～阶段九）
   - nano-vllm SOL 建模与 M4–M6 深度复盘 · SOL 与架构演进交互看板（HTML）
   - nano-vllm speculative decoding 33 题项目问答总表
   - 2026-11-08 固定总数与跨负载回放结果
2. **论文与工业界框架精读**：
   - 投机解码编年史 · DSSD 带学笔记 · EAGLE-3 生产适配方案 · 四家开源模型路线
   - DeepInfer 精读 02 · DSpark 变长验证与零开销调度
   - vLLM Study Group 15 · DSpark 投机解码
   - D007 · 对话盛颖访谈精读：SGLang、RL Rollout 采样引擎、RSI 飞轮与 DFlash/DSpark 底层设计灵光

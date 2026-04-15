# Generative World Models × Knowledge/Policy Distillation 文献调研报告

> **调研时间：** 2026-04-15  
> **调研范围：** 2024.01 – 2026.04 | arXiv, CVPR, NeurIPS, TMLR, ICLR  
> **基准论文：** WorldMAP (arXiv 2604.07957)  
> **聚焦领域：** 具身智能导航、自动驾驶轨迹规划、世界模型策略蒸馏

---

## 1. Executive Summary

该交叉领域当前的主流范式是 **"世界模型作为教师（Teacher）→ 轻量策略/预测模型作为学生（Student）"**：先用生成式世界模型（视频扩散、自回归 Transformer、VLM）学习环境的时空动力学与物理规律，再通过知识蒸馏、奖励蒸馏或规划伪标签等技术，将世界模型习得的"环境理解能力"迁移到可实时部署的紧凑学生网络中。核心挑战在于如何弥合**像素级未来预测**与**结构化决策信号**之间的鸿沟——当前最前沿的方案包括语义-空间记忆蒸馏 (WorldMAP)、多教师分层蒸馏 (Drive-KD)、世界奖励蒸馏 (WPT)、以及像素级世界模型内在线策略优化 (WMPO)。

---

## 2. 核心论文矩阵

| # | 论文标题 | 年份/会议 | 核心思想 | 教师模型 | 学生模型 | 开源 |
|---|---------|----------|---------|---------|---------|------|
| 1 | **WorldMAP: Bootstrapping VLN Trajectory Prediction with Generative World Models** | 2026 arXiv | 世界模型驱动的教师将生成未来视频转为语义-空间记忆 + 规划伪标签，训练轻量多假设轨迹学生 | 世界模型 (视频生成) + 语义-空间记忆 + 路径规划器 | 轻量 VLM + 多假设轨迹预测头 | ❌ 未开源 |
| 2 | **WPT: World-to-Policy Transfer via Online World Model Distillation** | 2025 arXiv | 在线蒸馏范式：世界模型生成未来状态 → 训练世界奖励模型 → 策略蒸馏 + 世界奖励蒸馏 → 轻量部署学生 | 端到端世界模型 + 世界奖励模型 | 轻量 AD Policy (简化 Plan Decoder) | ❌ 未开源 |
| 3 | **WMPO: World Model-based Policy Optimization for Vision-Language-Action Models** | 2025 arXiv | 像素级世界模型替代真实环境，实现 VLA 模型的 on-policy RL 训练 (GRPO)，无需真实交互 | 像素级动作条件世界模型 | VLA 模型 (通过 GRPO 在想象轨迹上优化) | ✅ [github.com/WM-PO/WMPO](https://github.com/WM-PO/WMPO) |
| 4 | **PWM: Policy World Model for Collaborative State-Action Prediction** | 2025 NeurIPS | 统一自回归 Transformer 同时预测未来状态与动作（协同预测），action-free 预训练后显著提升规划 | — (统一模型，自蒸馏/预训练范式) | — (同一模型，预测即规划) | ✅ [github.com/6550Zhao/Policy-World-Model](https://github.com/6550Zhao/Policy-World-Model) |
| 5 | **Drive-KD: Multi-Teacher Distillation for VLMs in Autonomous Driving** | 2026 arXiv | 将驾驶分解为感知-推理-规划三元组，三个专用教师分别蒸馏各层特征与注意力到轻量 VLM | 3个专用 VLM 教师 (感知/推理/规划) | 小规模领域 VLM 学生 | ✅ [github.com/Colamentos2023/Drive-KD](https://github.com/Colamentos2023/Drive-KD) |
| 6 | **Navigation World Models (NWM)** | 2025 CVPR | 条件扩散 Transformer (CDiT) 预测未来视觉观测，利用预测进行轨迹规划与评估 | — (世界模型即规划器，无独立蒸馏) | — (世界模型直接用于规划) | ✅ [github.com/facebookresearch/nwm](https://github.com/facebookresearch/nwm) |
| 7 | **On-Policy Distillation of LMs for AV Motion Planning** | 2026 arXiv | 基于 GPT-Driver 框架，用 On-policy GKD 将 8B 教师的运动规划知识蒸馏到 1.7B 学生 | Qwen3-8B (GPT-Driver 风格) | Qwen3-1.7B (5× 压缩) | ❌ 未开源 (GPT-Driver 基座: [github.com/PointsCoder/GPT-Driver](https://github.com/PointsCoder/GPT-Driver)) |
| 8 | **PolyGRAD: World Models via Policy-Guided Trajectory Diffusion** | 2024 TMLR | 非自回归扩散模型一次性生成完整 on-policy 轨迹，用策略梯度引导去噪过程 | 策略 π(a|s) 的梯度 (引导扩散) | 扩散模型 (轨迹级世界模型) | ✅ [github.com/marc-rigter/polygrad-world-models](https://github.com/marc-rigter/polygrad-world-models) |

---

## 3. 架构与 Loss 深度拆解 (Deep Dive)

### 3.1 Deep Dive #1: WPT — World-to-Policy Transfer via Online World Model Distillation

**论文：** [WPT](https://arxiv.org/abs/2511.20095) (2025, 中科大 + 华为)

#### 核心架构

WPT 的训练框架分为四个组件，形成完整的"世界知识 → 策略能力"蒸馏流水线：

```
Observation ──→ [World Model] ──→ 预测未来世界状态
                        │
                        ▼
              [Reward Model] ← 可训练，评估候选轨迹与未来状态的一致性
                        │
                 最优轨迹选择
                   ╱         ╲
          [Teacher AD Policy]  [Student AD Policy]
                   ╲         ╱
            Policy Distillation + World Reward Distillation
```

**关键设计：**
1. **World Model（世界模型）：** 动作条件视频预测模型，捕捉环境的时空演化规律。
2. **Reward Model（世界奖励模型）：** 与世界模型解耦的可训练模块，接收候选轨迹 $\tau$ 和世界模型预测的未来状态 $\hat{S}_{t+1:t+T}$，输出奖励 $R(\tau, \hat{S})$。这本质上是将世界知识编码为一个**可微分的轨迹评分函数**。
3. **Teacher Policy（教师策略）：** 完整 AD Policy，在训练时利用世界奖励模型选择最优轨迹。
4. **Student Policy（学生策略）：** 轻量化结构（简化 Plan Decoder + Plan Head），部署时无需世界模型。

#### Loss 函数设计（关键！）

WPT 设计了两套互补的蒸馏 Loss（原文 Eq. 15-16）：

**(a) Policy Distillation Loss（策略蒸馏损失）**

对齐教师与学生在规划表示空间的输出（L2 距离）：

$$\mathcal{L}_{\text{policy}} = \left\| Q^S - Q^T \right\|_2$$

其中 $Q^T$ 为教师经过世界模型引导的 Refined Plan Queries，$Q^S$ 为学生的 Plan Queries。通过 L2 距离对齐，学生继承了教师对未来状态的推理能力。

**(b) World Reward Distillation Loss（世界奖励蒸馏损失）**

这是 WPT 最核心的创新——**不仅蒸馏"怎么做"（策略表示），还蒸馏"什么是好的"（世界奖励）**：

$$\mathcal{L}_{\text{reward}} = \left\| r_{\text{final}}(\tau_S) - r_{\text{final}}(\tau^*_T) \right\|_2$$

其中 $\tau_S$ 是学生生成的单条轨迹，$\tau^*_T$ 是教师在多条候选轨迹中由 Reward Model 选出的最优轨迹（Eq. 10），$r_{\text{final}}$ 是融合了 imitation reward 和 simulation reward 的综合奖励（Eq. 14）。学生通过缩小自身轨迹与教师最优轨迹的奖励差距，隐式学习世界感知的决策标准。

**(c) Reward Model 的训练损失**

世界奖励模型本身通过两种监督训练：
- **Imitation Reward**（Eq. 12）：$\mathcal{L}_{\text{im}} = \text{CrossEntropy}(r_{\text{im}}, r^*_{\text{im}})$，其中 $r^*_{\text{im}}$ 是 L2 距离经 softmax 归一化的专家对齐分数
- **Simulation Reward**（Eq. 13）：$\mathcal{L}_{\text{sim}} = \text{BCE}(r_{\text{sim}}, r^*_{\text{sim}})$，基于 5 个指标（碰撞、可行驶区域、碰撞时间、前进进度、舒适性）

**为什么惊艳：** 传统蒸馏只迁移输出分布，WPT 额外蒸馏了"价值判断能力"——学生不仅学会模仿教师的轨迹，还学会用世界模型的评判标准来评估轨迹。这种"元知识"蒸馏使得学生在部署时具备了自主评估候选轨迹质量的能力，而不仅仅是记忆教师的输出。

#### 实验结果

| 指标 | WPT Teacher | WPT Student | 开环基线最佳 | 闭环基线最佳 |
|------|-----------|-----------|------------|------------|
| 碰撞率 (开环) | **0.09** | 0.11 | — | — |
| Driving Score (闭环) | — | **79.23** | — | — |
| 推理速度 | 1× | **4.9×** | — | — |

---

### 3.2 Deep Dive #2: WorldMAP — Bootstrapping VLN Trajectory Prediction

**论文：** [WorldMAP](https://arxiv.org/abs/2604.07957) (2026, 清华 + 合工大 + USTC)

#### 核心架构

WorldMAP 采用 **World-Memory-Action-Perception** 四模块解耦设计，灵感源自 LeCun 的自主机器智能架构：

```
Instruction + Observation
         │
    ┌────▼────┐
    │ Perception │ ← 轻量 VLM 编码器
    └────┬────┘
         │
    ┌────▼──────────┐     ┌─────────────────────┐
    │  World Model   │────→│ Semantic-Spatial     │
    │  (Video Gen)   │     │ Memory Builder       │
    └────────────────┘     │  • 目标检测         │
                           │  • 障碍物定位       │
                           │  • 可通行区域       │
                           └────────┬────────────┘
                                    │ 语义-空间记忆
                           ┌────────▼────────────┐
                           │  Explicit Planner    │
                           │  → 轨迹伪标签       │
                           └────────┬────────────┘
                                    │
         ┌──────────────────────────┘
         │  监督信号
    ┌────▼──────────────┐
    │ Student Predictor  │
    │ • Multi-hypothesis │
    │   Trajectory Head  │
    └───────────────────┘
```

**关键创新：**
1. **世界模型作为"数据引擎"而非"推理引擎"：** 世界模型生成未来视频，但这些视频不直接用于决策——而是被解析为**持久的语义-空间结构**（目标位置、障碍物分布、可通行区域）。
2. **从生成到结构化的桥梁：** 通过对生成视频进行语义理解（目标检测、深度估计等），将隐式的像素预测转为显式的空间表示。
3. **规划驱动的伪标签：** 基于语义-空间记忆进行显式路径规划，生成的轨迹作为学生的训练伪标签。

#### Loss 函数设计（关键！）

> ⚠️ **声明：** 以下 Loss 公式基于论文原文中的精确描述（经 arXiv HTML 版逐字核对），置信度极高。

**(a) 轨迹蒸馏损失（Trajectory Distillation Loss）**

教师规划器生成的伪标签轨迹与学生预测的 K 个假设轨迹之间，通过 L2 距离 + 方向余弦一致性进行匹配。具体地，对每个假设轨迹 $k$ 计算与伪标签的 L2 距离，再取所有假设中的最小值作为该样本的轨迹损失：

$$\mathcal{L}_{\text{traj}} = \min_{k \in \{1,\ldots,K\}} \left\| \tau_k - \hat{\tau} \right\|_2 + \lambda_{\text{dir}} \cdot \left(1 - \cos(\mathbf{d}_{\tau_k}, \mathbf{d}_{\hat{\tau}})\right)$$

其中第一项为 L2 位置距离（best-hypothesis min matching），第二项为方向余弦一致性约束（确保轨迹行进方向一致），$\lambda_{\text{dir}}$ 为方向项权重。

**(b) 总训练目标：**

$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{traj}} + \lambda_{\text{task}} \mathcal{L}_{\text{task}}$$

其中 $\mathcal{L}_{\text{task}}$ 为标准端到端轨迹回归损失。

**为什么惊艳：** WorldMAP 的核心洞察是——世界模型的最大价值不在于提供"可直接使用的想象证据"，而在于**合成结构化监督信号**。通过将生成式预测转化为语义-空间记忆再进行显式规划，它避免了直接用像素级生成指导决策的不可靠性。方向余弦一致性约束确保学生不仅学到正确的路径位置，还学到正确的行进方向——这对导航任务至关重要。

#### 实验结果 (Target-Bench)

| 指标 | WorldMAP | 最佳基线 (VLM) | 最佳基线 (开源) |
|------|---------|--------------|---------------|
| ADE | **0.82** | 1.00 | — |
| FDE | **1.24** | 2.14 | — |
| DTW (小 VLM 提升) | 与 GPT-5.4 竞争 | — | — |
| ADE 降幅 | -18.0% vs 最佳基线 | — | — |
| FDE 降幅 | -42.1% vs 最佳基线 | — | — |

---

## 4. Research Gaps（研究空白与改进方向）

基于以上论文的分析，以下 3 个方向适合作为研究生开题方向：

### Gap 1: 多模态世界模型的跨域蒸馏（Cross-Domain Distillation）

**现状：** 现有方法（WPT、WorldMAP、Drive-KD）都在同一领域内蒸馏——世界模型和策略模型看到的是同一种数据分布。

**问题：** 在 V2X 车路协同场景中，路侧感知设备（鸟瞰/俯视、固定视角、多传感器融合）和车载感知（透视视角、运动模糊、受限视野）的数据分布差异巨大。能否用路侧世界模型作为教师，蒸馏到车载策略学生？

**可行性线索：** WPT 的"世界奖励蒸馏"机制天然适合跨域——奖励模型可以学习领域不变的评价标准；WorldMAP 的语义-空间记忆提供了一种模态无关的中间表示。

**建议切入点：** 设计一个 **Domain-Invariant World Reward Model**，使教师（路侧世界模型）和学生在奖励空间中对齐，而非在像素或特征空间中直接蒸馏。

### Gap 2: 多假设蒸馏中的不确定性建模（Uncertainty-Aware Multi-Hypothesis Distillation）

**现状：** WorldMAP 引入了多假设轨迹头（通过 best-hypothesis min matching 训练），但各假设之间缺乏显式的不确定性建模。Drive-KD 对 VLM 的感知/推理/规划能力进行了分层蒸馏，但未建模预测不确定性。

**问题：** 在自动驾驶预测中，未来是内在不确定的（多模态行为）。当前的蒸馏方法要么输出单轨迹（WPT），要么输出多轨迹但缺乏不确定性校准（WorldMAP）。

**可行性线索：** PolyGRAD 的扩散框架天然建模多模态分布；WMPO 在世界模型中用像素级预测进行策略优化，其梯度信号可被用于不确定性估计。

**建议切入点：** 将 **扩散蒸馏（Diffusion Distillation）** 引入 WorldMAP 式的框架，用扩散模型参数化多假设轨迹分布，通过知识蒸馏压缩扩散步数（类似 SD-Turbo 的思路），在保持多模态覆盖的同时实现实时推理。

### Gap 3: 闭环反馈的在线持续蒸馏（Closed-Loop Online Continual Distillation）

**现状：** WPT 号称"在线蒸馏"，但实际上是在训练阶段让策略与世界模型交互，部署后世界模型即被丢弃。WMPO 在世界模型内做 on-policy RL，但世界模型本身是固定的。这些方法的世界模型在部署后**不再更新**。

**问题：** 真实驾驶环境是动态变化的（天气、道路施工、新交通模式）。一旦世界模型被冻结，学生策略无法适应分布偏移（distribution shift）。

**可行性线索：** PWM 的"action-free 预训练 + collaborative prediction"范式表明世界模型可以通过持续的视频预测自监督来维持更新；On-Policy Distillation (GPT-Driver 蒸馏) 展示了在 LM 框架中如何用学生自身的 on-policy 样本进行持续蒸馏。

**建议切入点：** 设计一个 **World Model Rejuvenation + Student Adaptation 联合循环**：部署后，用学生收集的真实数据定期微调世界模型（保持其与真实环境的一致性），再用更新后的世界模型重新蒸馏学生。关键挑战是如何在边缘设备上实现轻量级世界模型更新。

---

## 附录：补充候选论文（未入选核心矩阵但值得参考）

| 论文 | 年份 | 备注 |
|------|------|------|
| [Survey: World Models for Autonomous Driving](https://arxiv.org/abs/2501.11260) | 2025 | 综述论文，系统梳理驾驶世界模型分类 |
| [OneDP: One-Step Diffusion Policy](https://arxiv.org/abs/2410.21257) | 2024 | 单步扩散蒸馏用于机器人操作，NVIDIA 出品 |
| [DriveDreamer-Policy](https://arxiv.org/abs/2604.01765) | 2026 | 几何引导的世界-动作联合生成 |
| [TesserAct: Learning 4D Embodied World Models](https://arxiv.org/abs/2504.20995) | 2025 ICCV | RGB-DN 4D 世界模型，预测 3D 场景动态演化，含显式动作建模 |

---

*本报告所有论文链接均经过实际验证。未标注开源的论文在 arXiv、GitHub、PapersWithCode 上均未找到官方代码仓库。*

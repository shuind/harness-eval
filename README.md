# harness-eval

个人关于 **Agent Harness** 的实测记录与观察笔记。

维护 [@shuind/dsh-codex-harness](https://github.com/shuind/dsh-codex-harness)（为 DeepSeek Harness 提供 Codex 混合模式与 Freehand 极简模式）的过程中，一直在思考工具形态、提示词和运行时机制到底对模型有多大实际影响。这里以 [AI-All-Round-Bench](https://github.com/Wendystar0628/AI-All-Round-Bench) 的 **No.04《数字电路仿真器加速》**（60 分钟限时、独占 16 核、7 项隐藏逐位正确性 + 9 组性能加速比）为切入点，在两个模型（`GPT-6.3-Astra` 11 轮、`DeepSeek-V4.1-Flash-1214` 6 轮）和多个 Harness 上做了一组对照，顺手记录下自己目前的一些理解。

> 说明：这只是单道 C++ 性能优化题上的有限样本观察，不是通用榜单，也不建议直接外推成“某个 Harness 全面更强”。

---

## 目前的一些理解

### 1. `GPT-6.3-Astra` 明显适应 Hybrid，但「吞吐提升」并没有带来大幅成绩跃升

- **工具使用偏好很清晰**：开放 `DSH Hybrid` 后，`GPT-6.3-Astra` 非常习惯用可编程工具与批量读取——5 轮合计 1,303 次顶层调用中，`run_code` 占 **53.9%**（内部还执行了 1,691 次嵌套 SDK 读写/任务读取）、`inspect` 占 **9.2%**、`apply_patch` 占 **2.1%**，`bash` 只占 **34.8%**。
- **`Codex CLI (0.177.3)` 本身有比较明确的工程缺陷**：缺少后台任务完成自动唤醒，模型只能反复调 `write_stdin` / `poll` 查编译与评测进度。3 轮合计 **30.6%（199/650）** 的步数耗在空等上（其中 `std` 占 33.8%，单轮空等浪费约 7.7M 输入 token 和 7.7 分钟模型等待；`max` 占 34.8%）。叠加首步约 `13.4K` tok 的固定上下文，3 轮均在 44–55 分钟提前用完 5h 额度。
- **补齐短板后吞吐确实高了，但最终成绩提升有限**：`DSH Hybrid` 用后台任务自动唤醒、批量工具与更轻的首步开销（`0.3.9` 约 `3.6K`，后续在 `0.3.12` 进一步压至 `2.1–2.3K`）把有效迭代吞吐拉到了 5 轮均值 **261 步**（vs Codex CLI 有效 ~150 步、Freehand 145 步）。不过拉到 99% 锁频（稳态 3.30 GHz）同场对比看，8 轮全样本均值其实比较接近：**`Hybrid 77.8` vs `Codex CLI 74.9` vs `Freehand 74.1`**，组间差距（3.7 分）远小于同一 Harness 内部 **13–14 分**的单次路线方差。换句话说，修掉明显缺陷改善了吞吐和额度利用率，但在这类吃单次算法灵感的任务上，对上限的实质提升是有限的。
- **顺带验证了 Persona 影响**：针对 `Hybrid` 默认自带的 `"You are Codex..."` 身份前缀补测了一组 60 分钟 A/B，清空后 Astra 的表现并未受损（单测 `87.0` / 同炉 H2H `87.8` vs 带前缀 `82.5` / `80.4`），去掉这句对非 Codex 模型也更自然。

### 2. `DeepSeek-V4.1-Flash-1214` 极度偏向 `bash`

- 在同一道题上，无论把 `DSH Standard`（15 工具）、`DSH Hybrid`（8 工具）还是 `Claude Code`（9 工具）完整开放给它，4 轮多工具测试里它有 **97.7%（417/427）** 的调用依然只走 `bash`，专用文件写/改/搜工具（`write`/`edit`/`apply_patch`/`glob`/`grep`）调用次数全部为 **0**。81%–84% 的 `bash` 调用都是把“写代码 + 编译 + 跑测”打成一条复合命令。
- 对这种强 `bash-first` 训练习惯的模型，往上下文里塞几千 token 的多工具说明几乎没有正向收益。反而是零系统提示词 + 单 `bash` 的 `DSH Freehand` 与它更贴合，两轮都独立写出了 AVX2 JIT（同炉 H2H `39.5`，二轮独立官测 `41.5`），明显高于同批其他 Harness（`Standard 31.0`、`Hybrid 27.0`、`Claude Code 19.8`、`Minimal 19.0`）。
- 不过同为单 `bash` 的 `DSH Minimal` 因为全程停留在解释器、没有决定写 JIT，只拿到 `19.0`——可见单次是否走对核心路线，依然是很大的变量。

### 3. 按场景选模式：`work`（日常开发）和 `performance`（极限刷分）不是一回事

测试本身是单文件 C++ 性能优化（`performance`），它和日常多文件工程开发（`work`）对 Harness 的诉求并不一样：

| 维度 | `performance`（单文件算法/性能优化） | `work`（多文件日常工程开发） |
| --- | --- | --- |
| **主要动作** | 写代码 → 编译 → 跑基准 → 看耗时，单 shell 即可闭环 | 跨文件检索、同时阅读多段源码、局部修改、后台构建测试、长会话续跑 |
| **影响结果的主因** | 单次算法/架构路线选择（方差常大于 Harness 差异） | 工具摩擦、上下文信噪比、并发唤醒与单步编辑可靠性 |
| **模式取舍** | 强 `bash` 模型优先 `Freehand`；多工具模型用 `Hybrid` 换吞吐，或用 `Freehand` 省约一半 5h 额度 | 多工具能力强的模型（如 Astra）更适合 `Hybrid`（`inspect` / `run_code` / `apply_patch` / 自动唤醒）；偏 `bash` 的模型或轻量任务可用 `Freehand` |

简单说，**没有一套预设通吃所有模型和所有任务**：看模型更吃哪种工具分布，再看手头的活偏 `work` 还是偏 `performance`，按需切换即可。

---

## 实测概览

![No.04 双模型跨 Harness 实测分布](assets/no04-scores-overview.png)

![行为与工程开销拆解](assets/no04-behavior-overhead.png)

### GPT-6.3-Astra（99% 锁频 3.30 GHz，5 轮轮转）

全部 11 轮提交均 **7/7 隐藏正确性通过**、0 违规。8 轮同场锁频（共享基线 `4307ms`）按 Harness 汇总：

| Harness | 锁频样本 | 均值 | 区间（低–高） | 平均步数（有效 / 空等） | 首步输入 | 备注 |
| --- | :---: | :---: | :---: | :---: | :---: | --- |
| **DSH Hybrid `0.3.9`** | 3 轮 | **77.8** | `72.6 – 86.0` | `261`（含 5 轮，自动唤醒） | ~3.6K | 三强锁频 `r1 = 85.4`；另测 Persona OFF 单测 `87.0` / H2H `87.8` |
| **Codex CLI `0.177.3`** | 2 轮 | **74.9** | `72.8 – 77.1` | `217`（有效 `150` + 空等 `66`） | ~13.4K | 3 轮均提前耗尽 5h 额度；另测 `max` 原测 `85.8` → 三强锁频 `74.2` |
| **DSH Freehand `0.3.8/9`** | 3 轮 | **74.1** | `66.8 – 80.6` | `145`（单 `bash` 阻塞） | ~0.45K | 三强锁频 `std = 79.0`；60m 约耗 `59%` 5h 额度 |

### DeepSeek-V4.1-Flash-1214（同炉 3 轮交替 H2H）

全部 6 轮提交均 **7/7 隐藏正确性通过**、0 违规、0 压缩。5 路同炉 H2H（共享基线 `3907ms`，离散度 `≤ 2.7%`）：

| Harness | 同炉 H2H 分 | 原单次官测 | 写了 AVX2 JIT | 首步输入 | `bash` 占比 |
| --- | :---: | :---: | :---: | :---: | :---: |
| **DSH Freehand `0.3.9` (r1)** | **39.5** | 40.2 | 是 | 724 | 100%（单工具） |
| **DSH Freehand `0.3.9` (r2)** | *未入 5 路同炉* | **41.5** | 是 | 728 | 100%（单工具） |
| **DSH Standard `0.2.2-rc.5`** | **31.0** | 30.3 | 是 | 3,653 | 98.0%（100/102） |
| **DSH Hybrid `0.3.9`** | **27.0** | 26.5 | 否（`Inst16` 解释器） | 3,675 | 96.4%（160/166） |
| **Claude Code `2.1.318`** *(1M)* | **19.8** | 19.5 | 否（位切片解释器） | 7,674 | 99.1%（110/111） |
| **DSH Minimal `0.2.2-rc.5`** | **19.0** | 18.7 | 否（掩码表解释器） | 872 | 100%（单工具） |

---

## 评测方法与边界

- **为什么做锁频与同炉交替**：测试机为笔记本（Ryzen 9 5900HX，8C/16T，16 MB L3，WSL2），睿频下冷热机温差会让基线在 `3.4s–4.8s` 之间漂移，且主频变化对偏计算基线与偏内存带宽的 JIT 提交影响不对称。跨批次对比因此改用 **Windows 电源最大处理器状态 99%（关闭睿频，稳锁 3.30 GHz）+ 多路同场轮转 5 轮取中位数**（`Hybrid r1` 两次独立锁频分别为 `492.6ms` 与 `491.0ms`，复现误差 `0.3%`）。DeepSeek 5 路采用同炉 3 轮正反交替，离散度控制在 `0.6%–2.7%`。
- **已知局限**：目前仅覆盖单题（单文件 C++ 性能优化），且每个配置样本量为 `1–3` 轮。测试环境按赛题第 11 条禁用了联网与子代理，因此也未考察多 Agent 协作与多文件代码库场景。

---

## 目录导航

- 详细报告（全 17 轮明细、逐题数据、空轮询与工具调用审计、Persona A/B）：[tasks/no04-circuit-sim/report.md](tasks/no04-circuit-sim/report.md)
- 脱敏原始汇总数据：[tasks/no04-circuit-sim/data/](tasks/no04-circuit-sim/data/)
- 全 17 轮模型最终提交源码（可直接配合 [AI-All-Round-Bench](https://github.com/Wendystar0628/AI-All-Round-Bench) 自行编译复测）：[tasks/no04-circuit-sim/solutions/](tasks/no04-circuit-sim/solutions/)
- 图表生成脚本：[tasks/no04-circuit-sim/scripts/plot_charts.py](tasks/no04-circuit-sim/scripts/plot_charts.py)
- 相关插件仓库：[@shuind/dsh-codex-harness](https://github.com/shuind/dsh-codex-harness) · [@shuind/dsh-codex-connect](https://github.com/shuind/dsh-codex-connect)

## License

本仓库中的文档、脚本与统计数据采用 [MIT](LICENSE) 协议。原赛题题面、测试输入与评分器归属 [Wendystar0628/AI-All-Round-Bench](https://github.com/Wendystar0628/AI-All-Round-Bench)，本仓库不包含原赛题测试数据文件。

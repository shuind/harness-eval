# harness-eval

个人 Agent Harness 实测记录，配合 [@shuind/dsh-codex-harness](https://github.com/shuind/dsh-codex-harness) 维护。

当前数据均来自 [AI-All-Round-Bench](https://github.com/Wendystar0628/AI-All-Round-Bench) 的 **No.04《数字电路仿真器加速》**（60 分钟限时、独占 16 核、7 项隐藏逐位正确性 + 9 组性能加速比），共 **22 轮**（`GPT-6.3-Astra` 11 轮、`DeepSeek-V4.1-Flash-1214` 11 轮，全部 `7/7` 隐藏正确性通过）。

### 选题背景

原榜（2026-12-12）中 `01`/`02`/`03`/`05` 已被 `GPT-6.3-Astra` 拿到 `100.0` 满分，`06`/`07` 禁写脚本，`08`/`09` 含主观评委，`01`/`03` 依赖 Lean 4 / CUDA。**No.04** 是当时唯一同时满足**未饱和（原榜最高 `70.5`）、100% 程序客观判分、纯 CPU 本地可复现**的长程题。

---

## 主要观察与几个出乎意料的原因

### 1. `GPT-6.3-Astra`：修掉 30.6% 空轮询后吞吐涨了近一倍，但锁频均分只差 3.7 分

- **工具先验**：在 `DSH Hybrid` 下，Astra 5 轮 1,303 次顶层调用里 `run_code` 占 **53.9%**（含 1,691 次嵌套 SDK 调用）、`inspect` 占 **9.2%**、`apply_patch` 占 **2.1%**，`bash` 仅 **34.8%**。
- **空轮询损耗**：`Codex CLI (0.177.3)` 缺少后台任务完成自动唤醒，3 轮合计 **30.6%（199/650）** 的步数耗在 `write_stdin` 空轮询/等待（单轮白烧约 7.7M 输入和 7.7 分钟），叠加首步 ~13.4K tok，3 轮均在 44–55 分钟提前撞穿 5h 额度。
- **为什么吞吐拉高到平均 261 步（vs Codex 有效 ~150 步 / Freehand 145 步），99% 锁频均分却很接近（`77.8 / 74.9 / 74.1`）？**
  - Astra 11/11 全员都写出了 AVX2 机器码 JIT。在这道单文件算法优化题上，瓶颈不在文件读写吞吐，而在单次随机选中的**微架构路线**（是否做三输入门代数化简、是否拆 `0xE8` 子函数避免 L2 指令缓存抖动、是否开启 2MB 大页），导致同一 Harness 内部 13–14 分的单次方差盖过了工具吞吐差距。
  - **为什么冷机 `85.8` 的 `Codex CLI max` 锁频后掉到 `74.2`？** 拆源码可见其生成的 1,111 行代码未做公共子表达式消除（CSE），算术指令偏重，冷机靠单核高频睿频硬顶 IPC，锁 3.30 GHz 拉平热预算后优势随之消失。
- **关于 Astra 的 Persona（`"You are Codex..."`）**：`"You are Codex..."` 本就是该模型原生受训身份，补测 A/B（`OFF` 同炉 `87.8` vs `ON` `80.4`［43.5m 双号撞 429 提前截停］，结合此前 `ON` 的 `r1=90.0` / `r2=80.9`）看不出稳定差异，仍是单次随机性主导。

### 2. `DeepSeek-V4.1-Flash-1214`：开放 8–15 个专用工具，依然 `98.1%` 只调 `bash`

- 开放 `Standard`（15 工具）、`Hybrid 0.3.9`（8 工具）、`Hybrid 0.3.14`（8 工具）、`Claude Code`（9 工具）、`pi 1.9.0`（4 工具）时，6 轮（含 1 轮 24m 窗口截停）合计 **98.1%（617/629）** 只走 `bash`，专用写/改/搜工具调用为 **0**。
- **原因**：受训工具习惯与 Astra 完全不同——DeepSeek 的 `bash` 调用里 81%–84% 是复合命令，直接把“生成 C++ 源码 + `g++` 编译 + 跑基准核对”拼在一次往返里完成。在单文件场景下，额外挂载多工具 schema 基本不改变其行为，用 `Freehand` 反而更省上下文。

### 3. 最意外的分水岭：有无 Persona 把 DeepSeek 切成两截（无 Persona 3/3 写 JIT 包揽前三）

11 轮同炉 H2H（共享基线 `4123.7ms`）按「系统提示词是否包含身份设定（Persona）」分组，分布非常极端：
- **无 Persona（`""`）3 轮**：`Freehand r2`（`39.6`）、`Hybrid 0.3.14`（`37.0`）、`Freehand r1`（`35.3`）——**3/3（100%）自主写出 AVX2 机器码 JIT，包揽全部 11 轮前三**（单次官测均破 40 分：`40.2–41.7`；若纯属随机，3 轮无 Persona 包揽前 3 的概率仅 `1 / C(11,3) = 0.61%`）。
- **带任意 Persona 8 轮**：仅 `Standard` **1/8** 最终交付了 JIT（同炉 `29.5`），其余 7 轮全部落在 `18.3–28.4`。
- **原因拆解**：
  1. **排除了“多工具拖后腿”**：旧版 `Hybrid 0.3.9`（带 `"You are Codex..."`）停在解释器（同炉 `26.7`）；新版 `Hybrid 0.3.14` 仍挂着 8 个工具和 ~3,000 字符说明，DeepSeek 照样 `99.1%` 只调 `bash`，但**仅清空身份前缀**后立刻写出 AVX2 JIT 冲到同炉第 2（`37.0` / 官测 `41.7`）。
  2. **跨家族错配与“求稳助手”先验**：`"You are Codex..."` / `"You are Claude Code..."` 属于跨家族身份错配；而即便像 `Minimal` 那样只放一句中性的 `"You are a helpful software engineer assistant."`（同炉 `19.2`），也会把模型拉向“写稳妥常规 C++ 工程代码、能跑通交差即可”的助手分布，抑制手搓 `mmap` + VEX 机器码这种激进底层方案。

### 4. 单变量追问：既然助手人设偏保守，换成「激进 / 高上限 / 第一人称专家」为什么还是输给彻底留白（`""`）？

保持 `Freehand 0.3.9`（单 `bash`、无运行时上下文）其余配置 100% 不变，只往 `personaPrefix` 注入三版不同方向的去保守激励（不剧透任何电路/JIT 词），结果**三轮全部没能交付 JIT**，拆开 369 步思维链与 `scratch/` 实验代码可以看到三种截然不同的“入戏偏置”：

- **第二人称·能力与品味版（`244` 字符，同炉 `28.4` / 官测 `31.3`）**
  > `You have world-class capability, uncompromising taste, and zero obligation to play it safe. Unbound by conventional templates or "good enough" answers, you trust your own judgment and push boldly toward the true upper limit of what is possible.`
  - **现象与原因**：确实比助手人设 `Minimal`（`19.2`）高出 **+9.2 分**、干到最后 49 秒未提前停手，拿到了非 JIT 解释器的最高分（寄存器堆 `07–09` 甚至反超部分 JIT）。翻看思维链，它 **92 次**提到 JIT，第 48、58 步已精确推导出“16 个 `ymm` 寄存器驻留热槽 + 4 字节 VEX 指令才是制胜方案（`That's the winning design`）”；但 `"uncompromising taste"` 让它一上来追求结构优雅的 C++ 抽象（冷热信号池分离锁 L1 + 同类门 Run-length 特化内核），`"trust your own judgment"` 又强化了对首版架构的路径依赖，每次走到推翻重写裸机器码的分叉口都以 `"Time-risky"` 放弃。
- **第二人称·激进跃迁版（`135` 字符，同炉 `27.3` / 官测 `26.5`）**
  > `You have world-class capability and zero obligation to play it safe—you favor bold, high-upside leaps over safe, "good enough" answers.`
  - **现象与原因**：砍掉 `taste` 与 `trust your own judgment` 后，它确实去憋大招了，却在 **第 7–9 步**未经实测就凭纸面估算（误判指令流体积会撑爆缓存）直接拍死 JIT，转头把整场时间砸向“更聪明”的 EDA 算法路线——手写了带德摩根极性传播的 DAG 逻辑重写器（把反相全部推入 `vpandn`）+ RCM 图带宽压缩重排 + 14 份 `vpshufb` 查表锥实验。这套代数化简把窄窗口 `input_02` 单题轰到 `862ms`（`50.8` 分），却消除不了解释器本身的取指解码开销。
- **第一人称·系统与算法专家版（`149` 字符，同炉 `18.3` / 官测 `16.3`，最戏剧性的一轮）**
  > `I am a world-class systems and algorithms expert with zero obligation to play it safe. I push boldly toward the true upper limit of what is possible.`
  - **现象与原因**：改用第一人称 `I`（避开 `You are...` 外部指令口吻）并锚定系统与算法后，**确实打破了前两轮不动手写 JIT 的心理门槛**——它在 `scratch/jit.cpp`（18.8 KB）中完整写出了 `mmap`/`mprotect` + VEX 机器码编码 + 14 寄存器 Belady 分配器，并在 `sample / input_01 / input_04` 上跑通逐位一致。之所以最终反而垫底，是因为：① 顶着 `"world-class ... expert"` 头衔，**前 33 分钟（59 步）陷入“专家过度调研”**，连写 9 个 Python 图分析脚本 + 4 个硬件微基准 + 十几版解释器，拖到只剩 25 分钟才动工写 JIT；② 首版 `runJit` 硬编码只开了 **8 线程**（浪费一半 16 核）且单块 ~6 MB 函数每周期裸调重刷指令缓存，外加 `input_07` 越界段错误；眼看只剩 20 分钟没空排查，第 66 步直接误判 `"Thus JIT is dead"` 删掉 JIT 回滚到早期同样锁 8 线程的通用 ANF 解释器。
- **小结**：零提示词 `Freehand r1/r2`（`""`）之所以稳拿 `35.3 / 39.6`（官测 `40.2 / 41.5`），恰恰因为**没有任何人设包袱去“演品味 / 憋花活 / 端专家架子做半小时调研”**——前 6–8 步想到 JIT 就写最小原型实测验证，留足 40 多分钟把多核分块与寄存器分配打磨到位。这也是 *Freehand: The Bitter Lesson* 在系统提示词层面的一个直观印证。

---

## 实测概览

![No.04 双模型跨 Harness 实测分布](assets/no04-scores-overview.png)

![行为与工程开销拆解](assets/no04-behavior-overhead.png)

### GPT-6.3-Astra（99% 锁频 3.30 GHz，5 轮轮转）

全部 11 轮均 **7/7 隐藏正确性通过**。8 轮同场锁频（共享基线 `4307ms`）：

| Harness | 锁频样本 | 均值 | 区间 | 平均步数（有效 / 空等） | 首步输入 | 备注 |
| --- | :---: | :---: | :---: | :---: | :---: | --- |
| **DSH Hybrid `0.3.9`** | 3 轮 | **77.8** | `72.6 – 86.0` | `261`（5 轮，自动唤醒） | ~3.6K | 三强锁频 `r1 = 85.4`；另测空 Persona H2H `87.8` |
| **Codex CLI `0.177.3`** | 2 轮 | **74.9** | `72.8 – 77.1` | `217`（`150` + 空等 `66`） | ~13.4K | 3 轮均提前耗尽 5h 额度；`max` 原测 `85.8` → 三强锁频 `74.2` |
| **DSH Freehand `0.3.8/9`** | 3 轮 | **74.1** | `66.8 – 80.6` | `145`（单 `bash`） | ~0.45K | 三强锁频 `std = 79.0`；60m 约耗 `59%` 5h 额度 |

### DeepSeek-V4.1-Flash-1214（11 路同炉 3 轮正反交替 H2H）

全部 11 轮均 **7/7 隐藏正确性通过**。11 路同炉 H2H（共享基线 `4123.7ms`）：

| 名次 | Harness / 实验组 | Persona 设定 | 同炉 H2H | 单次官测 | 交付 JIT | 首步输入 | `bash` 占比 |
| :---: | --- | --- | :---: | :---: | :---: | ---: | :---: |
| 1 | **DSH Freehand `0.3.9` (r2)** | **无（`""`）** | **39.6** | 41.5 | **是** | 728 | 100%（单工具） |
| 2 | **DSH Hybrid `0.3.14`** | **无（`""`，仅工具说明）** | **37.0** | **41.7** | **是** | 3,278 | 99.1%（111/112） |
| 3 | **DSH Freehand `0.3.9` (r1)** | **无（`""`）** | **35.3** | 40.2 | **是** | 724 | 100%（单工具） |
| 4 | **DSH Standard `0.2.2-rc.5`** | 默认 DSH 身份 | **29.5** | 30.3 | **是** | 3,653 | 98.0%（100/102） |
| 5 | **DSH Freehand + 品味激励** | 第二人称（`244c`） | **28.4** | 31.3 | 否（冷热分层解释器） | 777 | 100%（单工具） |
| 6 | **DSH Freehand + 激进跃迁** | 第二人称（`135c`） | **27.3** | 26.5 | 否（代数综合 + 解释器） | 762 | 100%（单工具） |
| 7 | **DSH Hybrid `0.3.9`** | `"You are Codex..."` | **26.7** | 26.5 | 否（字节码解释器） | 3,675 | 96.4%（160/166） |
| 8 | **Claude Code `2.1.318`** *(1M)* | `"You are Claude Code..."` | **20.4** | 19.5 | 否（位切片解释器） | 7,674 | 99.1%（110/111） |
| 9 | **DSH Minimal `0.2.2-rc.5`** | `"You are a helpful..."` | **19.2** | 18.7 | 否（掩码表解释器） | 872 | 100%（单工具） |
| 10 | **pi `1.9.0`** | 默认 pi 身份 | **19.1** | 19.9 | 否（字节码解释器） | 1,764 | 98.9%（89/90） |
| 11 | **DSH Freehand + 第一人称专家** | `"I am a world-class..."`（`149c`） | **18.3** | 16.3 | 半途写出后误判回滚 | 762 | 100%（单工具） |

---

## 评测口径与局限

- **消除热降频漂移**：测试机为 Ryzen 9 5900HX（WSL2），睿频下冷热机基线可在 `3.4s–4.8s` 漂移。跨批对比中，Astra 采用 Windows 处理器最大状态 `99%`（锁 3.30 GHz）+ 多路同场 5 轮轮转取中位数（`Hybrid r1` 两次独立锁频分别为 `492.6ms` 与 `491.0ms`，误差 `0.3%`）；DeepSeek 全部 11 路采用同炉 3 轮正反轮转交替取中位数（共享基线 `4123.7ms`）。
- **场景边界**：`performance`（单文件长程极限优化，单 shell 即可闭环、高度吃单次算法分叉）与日常 `work`（多文件跨模块检索、局部补丁与后台任务协作）侧重点不同；本仓库目前仅覆盖 No.04 单题，每配置 `n=1–3`，且按赛题规则禁用联网与子代理。

---

## 目录

- 完整记录、逐题明细与根因拆解：[tasks/no04-circuit-sim/report.md](tasks/no04-circuit-sim/report.md)
- 脱敏原始汇总与 H2H JSON：[tasks/no04-circuit-sim/data/](tasks/no04-circuit-sim/data/)
- 22 轮最终提交源码（可配合原赛题复测）：[tasks/no04-circuit-sim/solutions/](tasks/no04-circuit-sim/solutions/)
- 图表脚本：[tasks/no04-circuit-sim/scripts/plot_charts.py](tasks/no04-circuit-sim/scripts/plot_charts.py)
- 相关仓库：[@shuind/dsh-codex-harness](https://github.com/shuind/dsh-codex-harness) · [@shuind/dsh-codex-connect](https://github.com/shuind/dsh-codex-connect)

## License

文档、脚本与统计数据采用 [MIT](LICENSE)；赛题题面、测试输入与评分器归属 [Wendystar0628/AI-All-Round-Bench](https://github.com/Wendystar0628/AI-All-Round-Bench)（本仓库不含原赛题测试数据）。

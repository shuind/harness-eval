# harness-eval

个人 Agent Harness 实测记录，配合 [@shuind/dsh-codex-harness](https://github.com/shuind/dsh-codex-harness) 维护。

当前数据均来自 [AI-All-Round-Bench](https://github.com/Wendystar0628/AI-All-Round-Bench) 的 **No.04《数字电路仿真器加速》**（60 分钟限时、独占 16 核、7 项隐藏逐位正确性 + 9 组性能加速比），共 17 轮（`GPT-6.3-Astra` 11 轮、`DeepSeek-V4.1-Flash-1214` 6 轮）。

### 选题背景

原榜（2026-12-12）中 `01`/`02`/`03`/`05` 已被 `GPT-6.3-Astra` 拿到 `100.0` 满分，`06`/`07` 禁写脚本，`08`/`09` 含主观评委，`01`/`03` 依赖 Lean 4 / CUDA。**No.04** 是当时唯一同时满足**未饱和（原榜最高 `70.5`）、100% 程序客观判分、纯 CPU 本地可复现**的长程题。

---

## 主要观察

- **`GPT-6.3-Astra` 习惯多工具；补齐 Codex CLI 短板提高了吞吐，但成绩提升有限**
  - 在 `DSH Hybrid` 下，Astra 5 轮 1,303 次顶层调用里 `run_code` 占 **53.9%**（含 1,691 次嵌套 SDK 调用）、`inspect` 占 **9.2%**、`apply_patch` 占 **2.1%**，`bash` 仅 **34.8%**。
  - `Codex CLI (0.177.3)` 缺少后台任务完成唤醒，3 轮合计 **30.6%（199/650）** 的步数耗在空轮询/等待（`std` 单轮浪费约 7.7M 输入和 7.7 分钟），加首步 ~13.4K tok，3 轮均在 44–55 分钟耗尽 5h 额度。
  - `DSH Hybrid` 消掉了空轮询并拉高有效吞吐（5 轮均值 **261 步** vs Codex 有效 ~150 步 / Freehand 145 步），但 99% 锁频同场下 8 轮均值接近（**`Hybrid 77.8` / `Codex CLI 74.9` / `Freehand 74.1`**），同组 13–14 分的单次方差远大于组间差。
- **关于 Persona（`"You are Codex..."`）**
  - 补测的一组 A/B 中，`OFF` 同炉 `87.8`（59.8m / 287 步 / 117 推理 tok/步），`ON` 同炉 `80.4`（43.5m / 200 步 / 205 推理 tok/步，因双号撞 429 提前结束）；结合此前同为 `ON` 的 `Hybrid r1`（`90.0`）与 `r2`（`80.9`，101 tok/步），整体还是单次随机性占主导。
- **`DeepSeek-V4.1-Flash-1214` 几乎只调 `bash`**
  - 开放 `Standard`（15 工具）、`Hybrid`（8 工具）、`Claude Code`（9 工具）时，4 轮合计仍有 **97.7%（417/427）** 只走 `bash`，专用写/改/搜工具为 **0**（大多是写代码 + 编译 + 跑测一条命令完成）。
  - 这批测试里 `Freehand` 两轮都写出 AVX2 JIT（同炉 `39.5` / 二轮官测 `41.5`），同为单 `bash` 的 `Minimal` 停留在解释器拿到 `19.0`。分数高低主要看单次是否转向 JIT；多塞工具说明在这道题上基本没被用上，单文件场景下用 `Freehand` 更省 token。
- **`performance` 与 `work` 侧重点不同**
  - No.04 是单文件 C++ 性能优化，单 shell 即可闭环、成绩很吃单次算法思路；日常多文件开发更依赖跨文件检索、批量阅读、局部补丁与后台任务管理，两种场景下选择模式的权衡并不一样。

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

### DeepSeek-V4.1-Flash-1214（同炉 3 轮交替 H2H）

全部 6 轮均 **7/7 隐藏正确性通过**。5 路同炉 H2H（共享基线 `3907ms`，离散度 `≤ 2.7%`）：

| Harness | 同炉 H2H 分 | 单次官测 | 写了 AVX2 JIT | 首步输入 | `bash` 占比 |
| --- | :---: | :---: | :---: | :---: | :---: |
| **DSH Freehand `0.3.9` (r1)** | **39.5** | 40.2 | 是 | 724 | 100%（单工具） |
| **DSH Freehand `0.3.9` (r2)** | *未入 5 路同炉* | **41.5** | 是 | 728 | 100%（单工具） |
| **DSH Standard `0.2.2-rc.5`** | **31.0** | 30.3 | 是 | 3,653 | 98.0%（100/102） |
| **DSH Hybrid `0.3.9`** | **27.0** | 26.5 | 否（解释器） | 3,675 | 96.4%（160/166） |
| **Claude Code `2.1.318`** *(1M)* | **19.8** | 19.5 | 否（解释器） | 7,674 | 99.1%（110/111） |
| **DSH Minimal `0.2.2-rc.5`** | **19.0** | 18.7 | 否（解释器） | 872 | 100%（单工具） |

---

## 评测口径与局限

- **消除热降频漂移**：测试机为 Ryzen 9 5900HX（WSL2），睿频下冷热机基线可在 `3.4s–4.8s` 漂移。跨批对比采用 Windows 处理器最大状态 `99%`（锁 3.30 GHz）+ 多路同场 5 轮轮转取中位数（`Hybrid r1` 两次独立锁频分别为 `492.6ms` 与 `491.0ms`，误差 `0.3%`）；DeepSeek 5 路采用同炉 3 轮正反交替（离散度 `0.6%–2.7%`）。
- **局限**：仅覆盖单题（单文件 C++ 性能优化），每配置 `n=1–3`，且按赛题规则禁用联网与子代理。

---

## 目录

- 完整记录与逐题明细：[tasks/no04-circuit-sim/report.md](tasks/no04-circuit-sim/report.md)
- 脱敏原始汇总 JSON：[tasks/no04-circuit-sim/data/](tasks/no04-circuit-sim/data/)
- 17 轮提交源码（可配合原赛题复测）：[tasks/no04-circuit-sim/solutions/](tasks/no04-circuit-sim/solutions/)
- 图表脚本：[tasks/no04-circuit-sim/scripts/plot_charts.py](tasks/no04-circuit-sim/scripts/plot_charts.py)
- 相关仓库：[@shuind/dsh-codex-harness](https://github.com/shuind/dsh-codex-harness) · [@shuind/dsh-codex-connect](https://github.com/shuind/dsh-codex-connect)

## License

文档、脚本与统计数据采用 [MIT](LICENSE)；赛题题面、测试输入与评分器归属 [Wendystar0628/AI-All-Round-Bench](https://github.com/Wendystar0628/AI-All-Round-Bench)（本仓库不含原赛题测试数据）。

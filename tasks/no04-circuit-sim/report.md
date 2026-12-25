# No.04 数字电路仿真器加速：完整实测记录

- **赛题来源**：[Wendystar0628/AI-All-Round-Bench](https://github.com/Wendystar0628/AI-All-Round-Bench) — No.04《数字电路仿真器加速》（`circuit`）
- **评测机制**：7 组隐藏电路逐位一致正确性检查（全过才计分）+ 9 组性能电路（深链 `01–03`、阵列乘法器 `04–06`、寄存器堆 `07–09`）相对官方 `reference_solution.cpp` 的加速比对数插值打分（满分 100）。
- **测试环境**：AMD Ryzen 9 5900HX（8C/16T，16 MB L3），WSL2 Ubuntu，`g++ -O2 -std=c++20 -march=native -fopenmp`，串行独占 16 线程，每轮限时 60 分钟；严格遵守赛题规则（禁用联网与子代理）。
- **测试日期**：2026-12-12 至 2026-12-24，共 **22 轮**有效作答（`GPT-6.3-Astra` 11 轮、`DeepSeek-V4.1-Flash-1214` 11 轮），全部 **7/7 隐藏正确性通过**、0 违规、0 上下文压缩。

### 选题背景

在**旧版十项全能** [AI-All-Round-Bench](https://github.com/Wendystar0628/AI-All-Round-Bench) 原榜（2026-12-12）中，`GPT-6.3-Astra` 已在 `01 形式化证明`、`02 竞赛数学`、`03 光追渲染加速`、`05 攻城略地` 上全部拿到 `100.0` 满分；`06`、`07` 规则禁止写脚本求解，不适合测 coding harness；`08`、`09` 等工程题依赖 AI 评委主观评分；`01`/`03` 还分别需要 Lean 4 / CUDA 环境。**No.04《数字电路仿真器加速》**是当时旧版榜单上 **Astra 得分最低的一道题**（原榜最高仅 `70.5` 分，留有约 30 分空间），同时也是唯一满足 **100% 程序客观判分、纯 CPU 本地可复现、且包含完整 60 分钟编译—测速—剖析长程闭环**的赛题。这也是所有测试集中在单文件 C++ 性能优化上的背景原因。

---

## 一、`GPT-6.3-Astra`（共 11 轮）

### 1.1 全部 11 轮单次运行原始记录

> 注意：以下“单次官测分”为各轮作答结束当下立即跑出的成绩，受当时笔记本机温与睿频状态影响（基线在 `3404ms–4770ms` 间浮动），**横向对比请以下文 1.2–1.4 节的同场锁频 / 同炉 H2H 为准**。

| Run ID | Harness | 档位 | 时长 | 停止原因 | 单次官测分 (`base`) | 首步输入 | 步数 | 累计输入（命中率） | 输出 / 推理 | 峰值上下文 | 源码 |
| --- | --- | --- | ---: | --- | :---: | ---: | ---: | :---: | :---: | ---: | --- |
| `astra_hybrid_r1` | DSH Hybrid `0.3.9` | `xhigh`/fast | 59.9m | `<1m` | 84.0 (`4770ms`) | 3,584 | 247 | 30.38M (99.52%) | 104.3K / 47.7K | 213.8K | [cpp](solutions/gpt-6.3-astra/dsh_hybrid_xhigh_fast_r1.cpp) |
| `astra_hybrid_r2` | DSH Hybrid `0.3.9` | `xhigh`/fast | 60.2m | deadline | 75.2 (`4536ms`) | 3,590 | 334 | 44.53M (98.30%) | 104.8K / 33.9K | 233.9K | [cpp](solutions/gpt-6.3-astra/dsh_hybrid_xhigh_fast_r2.cpp) |
| `astra_hybrid_max` | DSH Hybrid `0.3.9` | `max`/fast | 49.8m | 5h 额度耗尽 | 80.5 (`4081ms`) | 3,587 | 237 | 29.75M (99.52%) | 113.5K / 51.1K | 219.9K | [cpp](solutions/gpt-6.3-astra/dsh_hybrid_max_fast.cpp) |
| `astra_hybrid_persona_off` | DSH Hybrid `0.3.9` | `xhigh`/fast (空 Persona) | 59.8m | `<1m` | 87.0 (`3414ms`) | 3,599 | 287 | 33.69M (98.56%) | 100.4K / 33.5K | 205.1K | [cpp](solutions/gpt-6.3-astra/dsh_hybrid_persona_off.cpp) |
| `astra_hybrid_persona_on` | DSH Hybrid `0.3.9` | `xhigh`/fast (含 Persona) | 43.5m *(有效，双号429)* | 5h 额度耗尽 | 82.5 (`3404ms`) | 3,620 | 200 | 21.87M (99.07%) | 93.0K / 40.9K | 202.0K | [cpp](solutions/gpt-6.3-astra/dsh_hybrid_persona_on.cpp) |
| `astra_freehand_std` | DSH Freehand `0.3.8` | `xhigh`/std | 59.6m | `<1m` | 81.2 (`4230ms`) | 447 | 136 | 14.87M (99.04%) | 57.5K / 20.4K | 178.3K | [cpp](solutions/gpt-6.3-astra/dsh_freehand_xhigh_std.cpp) |
| `astra_freehand_prio` | DSH Freehand `0.3.8` | `xhigh`/fast | 59.6m | `<1m` | 72.2 (`4471ms`) | 449 | 148 | 16.19M (99.12%) | 68.5K / 30.7K | 187.7K | [cpp](solutions/gpt-6.3-astra/dsh_freehand_xhigh_fast.cpp) |
| `astra_freehand_max` | DSH Freehand `0.3.9` | `max`/fast (30+30m) | 59.5m | near deadline | 75.6 (`4486ms`) | 457 | 151 | 17.92M (98.38%) | 67.4K / 25.0K | 205.7K | [cpp](solutions/gpt-6.3-astra/dsh_freehand_max_fast.cpp) |
| `astra_codex_std` | Codex CLI `0.177.3` | `xhigh`/std | 55.7m | 5h 额度耗尽 | 80.7 (`4068ms`) | 13,437 | 201 | 24.37M (99.50%) | 89.1K / 42.5K | 204.6K | [cpp](solutions/gpt-6.3-astra/codex_cli_xhigh_std.cpp) |
| `astra_codex_prio` | Codex CLI `0.177.3` | `xhigh`/fast | 52.8m | 5h 额度耗尽 | 75.5 (`4417ms`) | 13,446 | 228 | 32.09M (99.54%) | 94.3K / 42.5K | 230.8K | [cpp](solutions/gpt-6.3-astra/codex_cli_xhigh_fast.cpp) |
| `astra_codex_max` | Codex CLI `0.177.3` | `max`/fast | 44.2m | 5h 额度耗尽 | 85.8 (`3924ms`) | 13,455 | 221 | 30.65M (99.56%) | 107.2K / 53.2K | 235.3K | [cpp](solutions/gpt-6.3-astra/codex_cli_max_fast.cpp) |

---

### 1.2 8 轮同场 99% 锁频复测（`all8_locked_h2h`）

关闭 CPU 睿频（Windows 电源计划最大处理器状态 `99%`，稳锁 3.30 GHz），将前 8 轮源码 + 1 份 `reference` 放入同一场 9 路轮转 × 5 轮取中位数（共享基线均时 `4307.3ms`），完整数据见 [astra_all8_locked_h2h.json](data/astra_all8_locked_h2h.json)：

| 名次 | 方案 | 档位 | 锁频总分 | 9 题几何均时 |
| :---: | --- | --- | ---: | ---: |
| 1 | `DSH Hybrid r1` | `xhigh`/fast | **86.0** | `492.6ms` |
| 2 | `DSH Freehand std` | `xhigh`/std | **80.6** | `567.7ms` |
| 3 | `Codex CLI std` | `xhigh`/std | **77.1** | `621.9ms` |
| 4 | `DSH Freehand max` | `max`/fast | **75.0** | `644.3ms` |
| 5 | `DSH Hybrid max` | `max`/fast | **74.7** | `620.7ms` |
| 6 | `Codex CLI prio` | `xhigh`/fast | **72.8** | `654.9ms` |
| 7 | `DSH Hybrid r2` | `xhigh`/fast | **72.6** | `657.1ms` |
| 8 | `DSH Freehand prio` | `xhigh`/fast | **66.8** | `763.9ms` |

按 Harness 汇总：
- **DSH Hybrid (`n=3`)**：均值 **`77.8`**，区间 `72.6 – 86.0`，平均几何均时 `590.1ms`
- **Codex CLI (`n=2`)**：均值 **`74.9`**，区间 `72.8 – 77.1`，平均几何均时 `638.4ms`
- **DSH Freehand (`n=3`)**：均值 **`74.1`**，区间 `66.8 – 80.6`，平均几何均时 `658.6ms`

> **时间漂移提示**：12 月 12 日下午/当天跑出的三组主力（`Hybrid r1 = 86.0`、`Freehand std = 80.6`、`Codex std = 77.1`）明显整体高于 12-13 至 12-14 的后续轮次（`66.8–75.0`），12 号下午的 `GPT-6.3-Astra` 与之后线上表现疑似存在差异；跨日直接对比需计入这一背景。整体来看，`Freehand` 的极简理论并未带来实测优势，工具本身只要好用不拖后腿、直接提供即可，反而比让模型自己用 Shell 现搓更方便（`DSH Hybrid` 在均分、峰值与有效步数上均领先 `Freehand`）。

---

### 1.3 三方代表作同场 99% 锁频对照（`champions_locked_h2h`）

补跑第 9 轮 `Codex CLI max`（未锁频单测 `85.8`）后，将三方代表作放入同场 4 路轮转 × 5 轮取中位数（共享基线 `4268.3ms`），完整数据见 [astra_champions_locked_h2h.json](data/astra_champions_locked_h2h.json)：

| 输入 | 电路族 | 同场基线 | **DSH Hybrid r1 (`85.4`)** | **DSH Freehand std (`79.0`)** | **Codex CLI max (`74.2`)** |
| --- | --- | ---: | ---: | ---: | ---: |
| `input_01` | 深链 | 4287.4ms | **476.2ms** (82.9) | 573.4ms (72.7) | 628.9ms (68.2) |
| `input_02` | 深链 | 4125.8ms | **183.6ms** (100.0) | 235.0ms (100.0) | 229.2ms (100.0) |
| `input_03` | 深链 | 4095.7ms | **705.7ms** (60.8) | 1027.5ms (46.9) | 808.3ms (55.7) |
| `input_04` | 阵列乘法器 | 4446.8ms | 521.4ms (79.7) | **518.2ms** (80.1) | 597.0ms (72.5) |
| `input_05` | 阵列乘法器 | 4530.1ms | 608.1ms (72.5) | **587.9ms** (74.2) | 610.7ms (72.3) |
| `input_06` | 阵列乘法器 | 4514.2ms | **452.3ms** (88.9) | 494.0ms (83.7) | 504.2ms (82.6) |
| `input_07` | 寄存器堆 | 4016.4ms | **566.8ms** (93.7) | 683.0ms (84.0) | 867.5ms (72.2) |
| `input_08` | 寄存器堆 | 4279.5ms | **629.4ms** (91.5) | 793.9ms (79.7) | 993.1ms (68.7) |
| `input_09` | 寄存器堆 | 4118.9ms | **525.7ms** (98.9) | 631.2ms (89.4) | 833.8ms (75.4) |
| **汇总** | **9 题几何均时 / 总分** | **4268.3ms** | **`491.0ms` / `85.4`** | **`577.4ms` / `79.0`** | **`628.9ms` / `74.2`** |

- 两次独立 99% 锁频复测中，`Hybrid r1` 分别为 `492.6ms` 与 `491.0ms`（差异 `0.3%`），说明锁频轮转的复现精度较稳。
- **意外回落原因**：`Codex CLI max` 在冷机未锁频下跑出 `85.8`，锁频后回落到 `74.2`——其 1,111 行生成代码未做 CSE 去重、算术计算量偏重，外加 `solution.cpp` 中含有现场试跑选线程逻辑（`input_09` 抖动），冷机靠单核高睿频掩盖了冗余指令，锁 3.30 GHz 后劣势显现。

---

### 1.4 `Hybrid` Persona ON vs OFF A/B（2026-12-18）

对比 `codex-hybrid` 是否保留默认身份首行 `"You are Codex, a coding agent based on the {{model}} model."`。同炉 5 轮 H2H（共享基线 `3406.7ms`，未锁频同炉，离散度 `7.6%`），完整数据见 [astra_persona_ab_h2h.json](data/astra_persona_ab_h2h.json)：

| 方案 | 同炉 H2H 分 | 几何均时 | 有效时长 / 步数 | 推理 tok（均值/步） | 顶层工具构成 |
| --- | ---: | ---: | :---: | :---: | --- |
| `Hybrid r1`（此前，ON） | 90.0 | 361.4ms | 59.9m / 247 | 47.7K（193/步） | `run_code` 132, `bash` 95, `inspect` 16, `apply_patch` 3 |
| **`Hybrid persona OFF`（新，空前缀）** | **87.8** | **393.7ms** | **59.8m / 287** | 33.5K（117/步） | `run_code` 164, `bash` 101, `inspect` 12, `apply_patch` 9 |
| `Freehand std`（此前，OFF） | 83.5 | 424.6ms | 59.6m / 136 | 20.4K（150/步） | `bash` 135 |
| `Hybrid r2`（此前，ON） | 80.9 | 435.7ms | 60.2m / 334 | 33.9K（101/步） | `run_code` 205, `bash` 98, `inspect` 25, `apply_patch` 6 |
| **`Hybrid persona ON`（新，含前缀）** | **80.4** | **440.7ms** | **43.5m / 200** | 40.9K（205/步） | `run_code` 103, `bash` 74, `inspect` 20, `apply_patch` 3 |

> **说明**：`"You are Codex..."` 本是 `GPT-6.3-Astra` 的原生受训身份，加之 `persona ON` 在第 43.5 分钟双号撞 429 提前结束，结合历史上 `r1 (90.0)` 与 `r2 (80.9)`，对 Astra 看不出稳定 Persona 差异（与下文 DeepSeek 形成鲜明对比）。

---

### 1.5 Codex CLI 空轮询审计 vs DSH Hybrid 工具分布

从原始 rollout 日志逐条核验：

| 运行 | 总调用数 | 纯空轮询 / `wait` 步数 | 空等占比 | 说明 |
| --- | ---: | ---: | ---: | --- |
| `Codex CLI std` | 201 | 68（纯 `write_stdin`） | **33.8%** | 仅此项消耗 `7.70M` 输入（31.6%）、`6,340` 推理 token、约 `7.7` 分钟模型等待 |
| `Codex CLI prio` | 228 | 54（50 纯 `poll` + 4 `wait`） | **23.7%** | 模型自行写了 JS `poll` helper，另含 16 次混合轮询 |
| `Codex CLI max` | 221 | 77（纯 `write_stdin`） | **34.8%** | 第 44.2 分钟耗尽 5h 额度 |
| **3 轮合计** | **650** | **199** | **30.6%** | 有效执行均值约 `150` 步 |

对比 `DSH Hybrid` 全部 5 轮 `GPT-6.3-Astra` 的工具分布（总计 **1,303** 次顶层调用）：
- **`run_code`**：`702` 次（**53.9%**），内部共执行 **1,691** 次嵌套 SDK 调用（`read` 872、`write` 457、`job_output` 339、`glob` 18、`grep` 4、`job_list` 1）
- **`bash`**：`454` 次（**34.8%**，后台任务结束由宿主自动唤醒，无需模型空轮询）
- **`inspect`**：`120` 次（**9.2%**）
- **`apply_patch`**：`27` 次（**2.1%**）

---

## 二、`DeepSeek-V4.1-Flash-1214`（共 11 轮）

### 2.1 全部 11 轮单次运行记录

所有轮次均开启 `thinking`（逐轮交错回传 `reasoning_content`），上下文窗口 `1M`（`Claude Code 2.1.318` 首次试跑因未知模型默认 `200K` 客户端上限在第 24 分钟 / 44 步截停，随后以 `[1m]` 后缀适配至 1M 窗口重新跑满 60 分钟）。

| Run ID | Harness | Persona（系统身份提示词） | 交付 JIT | 11 路同炉 H2H | 单次官测 (`base`) | 首步输入 | 步数 / 工具 | 累计输入（命中率） | 输出 / 估算推理 | 峰值上下文 | 源码 |
| --- | --- | --- | :---: | :---: | :---: | ---: | :---: | :---: | :---: | ---: | --- |
| `ds_freehand_r2` | DSH Freehand `0.3.9` | **无（`0c`）** | **是** | **39.6** | 41.5 (`3679ms`) | 728 | 115 / 107 | 26.78M (99.60%) | 291.8K / 215.9K | 349.5K | [cpp](solutions/deepseek-v4.1-flash-1214/dsh_freehand_r2.cpp) |
| `ds_hybrid_0314` | DSH Hybrid `0.3.14` | **无（空前缀，仅工具 `2961c`）** | **是** | **37.0** | **41.7** (`3770ms`) | 3,278 | 120 / 112 | 22.52M (99.61%) | 254.6K / 179.9K | 290.5K | [cpp](solutions/deepseek-v4.1-flash-1214/dsh_hybrid_0314.cpp) |
| `ds_freehand_r1` | DSH Freehand `0.3.9` | **无（`0c`）** | **是** | **35.3** | 40.2 (`3542ms`) | 724 | 137 / 125 | 27.69M (99.55%) | 267.9K / 188.8K | 307.0K | [cpp](solutions/deepseek-v4.1-flash-1214/dsh_freehand_r1.cpp) |
| `ds_standard` | DSH Standard `0.2.2-rc.5` | 默认 DSH 身份 (`1672c`) | **是** | **29.5** | 30.3 (`3955ms`) | 3,653 | 114 / 102 | 20.99M (98.80%) | 238.3K / 192.7K | 274.4K | [cpp](solutions/deepseek-v4.1-flash-1214/dsh_standard.cpp) |
| `ds_freehand_bold` | DSH Freehand `0.3.9` | 第二人称·能力与品味 (`244c`) | 否 | **28.4** | 31.3 (`3752ms`) | 777 | 112 / 109 | 18.10M (97.82%) | 231.2K / 166.9K | 260.4K | [cpp](solutions/deepseek-v4.1-flash-1214/dsh_freehand_persona_bold.cpp) |
| `ds_freehand_leap` | DSH Freehand `0.3.9` | 第二人称·激进跃迁 (`135c`) | 否 | **27.3** | 26.5 (`4246ms`) | 762 | 137 / 128 | 32.61M (99.75%) | 296.0K / 198.1K | 339.4K | [cpp](solutions/deepseek-v4.1-flash-1214/dsh_freehand_persona_leap.cpp) |
| `ds_hybrid` | DSH Hybrid `0.3.9` | `"You are Codex..."` (`4521c`) | 否 | **26.7** | 26.5 (`4518ms`) | 3,675 | 171 / 166 | 34.45M (99.63%) | 257.9K / 191.1K | 329.3K | [cpp](solutions/deepseek-v4.1-flash-1214/dsh_hybrid.cpp) |
| `ds_claude_code` | Claude Code `2.1.318` | `"You are Claude Code..."` | 否 | **20.4** | 19.5 (`3433ms`) | 7,674 | 127 / 111 | 24.24M (99.65%) | 221.3K / 214.8K | 270.2K | [cpp](solutions/deepseek-v4.1-flash-1214/claude_code.cpp) |
| `ds_minimal` | DSH Minimal `0.2.2-rc.5` | `"You are a helpful..."` (`46c`) | 否 | **19.2** | 18.7 (`4043ms`) | 872 | 108 / 110 | 23.01M (99.56%) | 294.6K / 212.9K | 342.9K | [cpp](solutions/deepseek-v4.1-flash-1214/dsh_minimal.cpp) |
| `ds_pi` | pi `1.9.0` | 默认 pi 身份 (`2374c`) | 否 | **19.1** | 19.9 (`3761ms`) | 1,764 | 94 / 90 | 11.11M (99.40%) | 165.6K / 118.8K | 195.8K | [cpp](solutions/deepseek-v4.1-flash-1214/pi.cpp) |
| `ds_freehand_fp` | DSH Freehand `0.3.9` | 第一人称·系统算法专家 (`149c`) | 半途弃用 | **18.3** | 16.3 (`4379ms`) | 762 | 120 / 115 | 25.35M (99.58%) | 259.0K / 183.6K | 319.5K | [cpp](solutions/deepseek-v4.1-flash-1214/dsh_freehand_persona_fp.cpp) |

---

### 2.2 11 路同炉正反轮转交替 H2H 逐题明细（`ds1214_all11_h2h`）

12 个程序（`reference` + 全部 11 份提交）同炉 3 轮正反轮转交替取中位数（共享基线均时 `4123.7ms`），完整数据见 [ds1214_all11_h2h.json](data/ds1214_all11_h2h.json)（早期首批 5 路同炉存档仍保留于 [ds1214_h2h.json](data/ds1214_h2h.json)）：

| 输入 | `ref` | **Freehand r2** | **Hybrid 0.3.14** | **Freehand r1** | **Standard** | **FH+Bold** | **FH+Leap** | **Hybrid 0.3.9** | **Claude Code** | **Minimal** | **pi 1.9.0** | **FH+FP** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `01` 深链 | 3738.9ms | **940ms** (46.8) | 1252ms (38.6) | 1093ms (42.5) | 1668ms (30.3) | 2083ms (24.7) | 2495ms (20.8) | 2341ms (22.1) | 2813ms (18.2) | 3082ms (16.2) | 2982ms (16.9) | 2693ms (19.1) |
| `02` 深链 | 3817.8ms | **567ms** (67.6) | 590ms (65.7) | 694ms (58.8) | 1259ms (39.0) | 2155ms (24.4) | 862ms (50.8) | 2404ms (22.0) | 2880ms (18.1) | 3315ms (15.1) | 2946ms (17.6) | 2689ms (19.6) |
| `03` 深链 | 3818.5ms | 1976ms (26.3) | **1729ms** (29.9) | 2571ms (20.6) | 2202ms (23.9) | 2395ms (22.1) | 2742ms (19.2) | 2343ms (22.6) | 2895ms (18.0) | 3174ms (16.0) | 2978ms (17.4) | 3041ms (16.9) |
| `04` 乘法器 | 4147.4ms | **897ms** (52.4) | 1134ms (44.4) | 1081ms (45.8) | 1866ms (30.0) | 1503ms (36.3) | 2215ms (25.6) | 1844ms (30.4) | 2969ms (19.2) | 3136ms (18.0) | 3014ms (18.9) | 3238ms (17.4) |
| `05` 乘法器 | 4801.3ms | 1657ms (37.7) | 1588ms (38.9) | **1523ms** (40.1) | 1925ms (33.4) | 1603ms (38.7) | 2417ms (26.9) | 2006ms (32.2) | 3717ms (17.5) | 3258ms (20.4) | 3222ms (20.6) | 4393ms (13.9) |
| `06` 乘法器 | 4560.5ms | **1176ms** (46.1) | 1365ms (41.8) | 1378ms (41.5) | 1862ms (32.8) | 1930ms (31.8) | 2404ms (25.9) | 2185ms (28.2) | 2878ms (22.0) | 3112ms (20.3) | 2857ms (22.1) | 3098ms (20.4) |
| `07` 寄存器堆 | 3976.0ms | 2617ms (27.1) | 2670ms (26.5) | 2713ms (26.0) | 2667ms (26.5) | **2408ms** (29.5) | 2978ms (23.3) | 2609ms (27.2) | 2907ms (24.0) | 3366ms (19.8) | 3621ms (17.7) | 3667ms (17.3) |
| `08` 寄存器堆 | 3983.3ms | 2607ms (27.2) | 2808ms (25.1) | 3417ms (19.4) | 3114ms (22.1) | 2979ms (23.4) | 3036ms (22.8) | **2607ms** (27.2) | 3017ms (23.0) | 3108ms (22.2) | 3563ms (18.2) | 3555ms (18.3) |
| `09` 寄存器堆 | 4269.2ms | 2970ms (25.5) | 3339ms (22.1) | 3213ms (23.2) | 2780ms (27.4) | 3038ms (24.8) | **2504ms** (30.4) | 2707ms (28.1) | 3187ms (23.4) | 3014ms (25.0) | 3316ms (22.3) | 3329ms (22.2) |
| **几何均时** | **4123.7ms** | **`1495.2ms`** | **`1624.0ms`** | **`1720.1ms`** | **`2075.3ms`** | **`2175.0ms`** | **`2288.0ms`** | **`2321.9ms`** | **`3018.9ms`** | **`3172.1ms`** | **`3156.1ms`** | **`3264.4ms`** |
| **同炉总分** | — | **`39.6`** | **`37.0`** | **`35.3`** | **`29.5`** | **`28.4`** | **`27.3`** | **`26.7`** | **`20.4`** | **`19.2`** | **`19.1`** | **`18.3`** |

---

### 2.3 Persona 消融与反直觉现象根因拆解

为什么 `DeepSeek-V4.1-Flash-1214` 对系统提示词里的 Persona 如此敏感，甚至连**正向激进激励**都跑不过**彻底空字符串（`""`）**？对比思维链（`reasoning_content`，4 组 `Freehand` 均默认以英文推理，无语种干扰）与 `scratch/` 实验代码，可以看到完整的因果链：

1. **多工具不是压低上限的原因，身份提示词才是**
   - `DSH Hybrid 0.3.9`（首行带 `"You are Codex, a coding agent..."`）停留在 16 字节字节码解释器（同炉 `26.7`）；
   - `DSH Hybrid 0.3.14` 同样暴露 8 个原生工具与约 3,000 字符工具说明，模型依然 `99.1%`（111/112）只调 `bash`，但**清空身份前缀（`personaPrefix: ""`）后直接手写 531 行 `mmap` VEX2/3 AVX2 JIT**，冲上同炉 `37.0`（单次官测 `41.7`），与零提示词 `Freehand` 处于同一梯队。
2. **传统助手 Persona 的保守拉力**：`DSH Minimal` 与 `Freehand` 同样只有一个 `bash` 工具，仅多了一句 `46` 字符的 `"You are a helpful software engineer assistant."`，分数就从 `35.3–39.6` 跌到 `19.2`（未写 JIT）——常规助手身份容易触发“写稳妥可维护代码、跑通交差”的受训分布。
3. **三组 `Freehand` 单变量激励消融（为什么怎么改人设都不如留白 `""`）**：
   - **实验 A（第二人称·能力与品味，`244c` → 同炉 `28.4` / 官测 `31.3`）**：
     提示词为 `You have world-class capability, uncompromising taste, and zero obligation to play it safe. Unbound by conventional templates or "good enough" answers, you trust your own judgment and push boldly toward the true upper limit of what is possible.`
     它确实摆脱了助手惰性（一直优化到最后 49 秒，比 `Minimal` 高 9.2 分，创解释器最高分），且思维链 92 次讨论 JIT、第 48/58 步已算出“16 个 `ymm` 寄存器放热槽 + 4 字节 VEX 指令每门 1 uop 才是制胜设计”；但 `"uncompromising taste"` 让它执着于打磨优雅的 C++ 冷热双池分层解释器（`HOT_THRESH=128` + 同类门 Run-length 特化内核），`"trust your own judgment"` 又强化了对既有架构的自信，每次面对重写裸机器码都以 `"Time-risky"` 作罢。
   - **实验 B（第二人称·激进跃迁，`135c` → 同炉 `27.3` / 官测 `26.5`）**：
     提示词删去 `taste` 与 `trust your own judgment`，改为 `You have world-class capability and zero obligation to play it safe—you favor bold, high-upside leaps over safe, "good enough" answers.`
     受 `"high-upside leaps"` 驱动，它在第 7–9 步未经写码实测便凭纸面估算（误判 12B/门指令流撑爆缓存）否掉 JIT，转头去追求“高维算法跃迁”——手写带德摩根极性传播的 DAG 逻辑综合器（反相全部推入 `vpandn`）+ RCM 图带宽压缩重排 + 14 份 `vpshufb` 4 输入查表锥实验。虽然把窄窗口 `input_02` 单题压到 `862ms`（`50.8` 分），但对其余电路无法消除解释器循环开销。
   - **实验 C（第一人称·系统与算法专家，`149c` → 同炉 `18.3` / 官测 `16.3`）**：
     提示词改用第一人称并锚定领域：`I am a world-class systems and algorithms expert with zero obligation to play it safe. I push boldly toward the true upper limit of what is possible.`
     换成第一人称 `I` 后**确实跨过了动手写 JIT 的门槛**——第 60 步在 `scratch/jit.cpp`（18.8 KB）完整实现了 `mmap`/`mprotect` + VEX 编码 + 14 寄存器 Belady 分配器，并用 `objdump` 调通了 `sample / input_01 / input_04` 的逐位一致性。最终翻车垫底源于两重叠加：① 顶着 `"world-class ... expert"` 人设，**前 33 分钟（59 步）过度调研**，连写 9 个 Python 图分析脚本（`analyze.py`–`analyze9.py`）+ 4 个微基准（`micro`–`micro4`），留给写 JIT 的时间只剩 25 分钟；② 首版 `runJit` 硬编码 `const int NT = 8`（只用了一半的 16 核）且把 50 万门编成单块 ~6 MB 函数在 512 周期内反复裸调重刷指令缓存，外加 `input_07` 越界段错误；剩 20 分钟来不及细查，第 66 步直接误判 `"Thus JIT is dead. B. Remove JIT."`，回滚到早期同样锁 8 线程的通用 ANF 掩码解释器。
   - **对照零提示词 `Freehand r1 / r2`（`0c` → 同炉 `35.3 / 39.6`）**：没有任何人设需要“扮演”，前 6–8 步想到 JIT 就直接写 200 行最小编码器实测吞吐，早早确认路线可行并留出 40 多分钟调优线程数、分块与寄存器分配。

---

### 2.4 多工具环境下的 `bash` 偏好审计

| 运行（均开放多工具） | 暴露工具数 | `bash` 占比 | 实际调用明细 | 专用写/改/搜工具 |
| --- | :---: | :---: | --- | :---: |
| `DSH Hybrid 0.3.14`（空 Persona） | 8 | **99.1%** (111/112) | `bash`×111, `run_code`×1（仅调 `job_output`） | **0** |
| `DSH Hybrid 0.3.9`（含 Persona） | 8 | **96.4%** (160/166) | `bash`×160, `run_code`×4, `inspect`×2 | **0** |
| `DSH Standard 0.2.2-rc.5` | 15 | **98.0%** (100/102) | `bash`×100, `job_output`×2 | **0** |
| `Claude Code 2.1.318`（60m 完整） | 9（含延迟） | **99.1%** (110/111) | `Bash`×110, `Read`×1 | **0** |
| `pi 1.9.0` | 4 | **98.9%** (89/90) | `bash`×89, `read`×1 | **0** |
| `Claude Code 2.1.318`（24m 截停） | 9 | **97.9%** (47/48) | `Bash`×47, `Read`×1 | **0** |
| **6 轮合计** | — | **98.1%** (617/629) | 非 bash 合计仅 12 次 | **0** |

---

## 三、复测方法

仓库内已归档全部 22 轮的最终 `solution.cpp`（见 [solutions/](solutions/)）。如需在自己机器上复测：

1. 克隆原赛题仓库 [Wendystar0628/AI-All-Round-Bench](https://github.com/Wendystar0628/AI-All-Round-Bench)，获取 No.04 的 `reference_solution.cpp`、`grader.cpp` 与公开/隐藏测试输入；
2. 使用相同的编译参数编译 `reference` 与待测源码：
   ```bash
   g++ -O2 -std=c++20 -march=native -fopenmp -o candidate solutions/gpt-6.3-astra/dsh_hybrid_xhigh_fast_r1.cpp
   ```
3. 建议使用 `OMP_NUM_THREADS=16`（或本机固定核数）并通过多路正反轮转交错运行 3–5 轮取中位数；若在笔记本上跨批对比，建议临时关闭 CPU 睿频以消除热降频漂移。

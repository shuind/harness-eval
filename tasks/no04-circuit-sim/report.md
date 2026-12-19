# No.04 数字电路仿真器加速：完整实测记录

- **赛题来源**：[Wendystar0628/AI-All-Round-Bench](https://github.com/Wendystar0628/AI-All-Round-Bench) — No.04《数字电路仿真器加速》（`circuit`）
- **评测机制**：7 组隐藏电路逐位一致正确性检查（全过才计分）+ 9 组性能电路（深链 `01–03`、阵列乘法器 `04–06`、寄存器堆 `07–09`）相对官方 `reference_solution.cpp` 的加速比对数插值打分（满分 100）。
- **测试环境**：AMD Ryzen 9 5900HX（8C/16T，16 MB L3），WSL2 Ubuntu，`g++ -O2 -std=c++20 -march=native -fopenmp`，串行独占 16 线程，每轮限时 60 分钟；严格遵守赛题规则（禁用联网与子代理）。
- **测试日期**：2026-12-12 至 2026-12-18，共 **17 轮**有效作答（`GPT-6.3-Astra` 11 轮、`DeepSeek-V4.1-Flash-1214` 6 轮），全部 **7/7 隐藏正确性通过**、0 违规、0 上下文压缩。

### 选题背景

在 [AI-All-Round-Bench](https://github.com/Wendystar0628/AI-All-Round-Bench) 原榜（2026-12-12）中，`GPT-6.3-Astra` 已在 `01 形式化证明`、`02 竞赛数学`、`03 光追渲染加速`、`05 攻城略地` 上全部拿到 `100.0` 满分；`06`、`07` 规则禁止写脚本求解，不适合测 coding harness；`08`、`09` 等工程题依赖 AI 评委主观评分；`01`/`03` 还分别需要 Lean 4 / CUDA 环境。**No.04《数字电路仿真器加速》**是当时榜单上唯一同时满足**未饱和（原榜最高仅 `70.5` 分，留有约 30 分空间）、100% 程序客观判分、纯 CPU 本地可复现、且包含完整 60 分钟编译—测速—剖析长程闭环**的赛题。这也是所有测试集中在单文件 C++ 性能优化上的背景原因。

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

可以看到，三个 Harness 的均值落在一个很窄的区间（`74.1–77.8`），而单一 Harness 内部不同轮次之间能差出 **13–14 分**。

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
- `Codex CLI max` 在冷机未锁频下跑出 `85.8`，锁频后回落到 `74.2`，主要因为其 1,111 行生成代码未做 CSE 去重、算术计算量偏重，对高睿频更敏感。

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

> **变量干扰说明**：这组 A/B **不够严格**——先跑的 `persona OFF` 在第 52.8 分钟用完 1 号账号后切到 2 号账号跑满 60 分钟，导致紧接着启动的 `persona ON` 在第 **43.5 分钟（200 步）** 就双号撞 429 提前终止（后续 14.8 分钟均为重连报错空转），少了约 16.5 分钟有效作答时间。另外两轮的单步节奏也存在差异（`ON` 为 `205` 推理 tok/步、`340` 次 thinking 段；`OFF` 为 `117` 推理 tok/步、`211` 次 thinking 段），但结合历史上 `Hybrid r1`（ON，`193`/步，`90.0`）与 `Hybrid r2`（ON，`101`/步，`80.9`），单轮样本仍无法剥离是人格提示本身的影响还是单次波动，暂不下“加不加人格提示有无区别”的结论。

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

## 二、`DeepSeek-V4.1-Flash-1214`（共 6 轮）

### 2.1 全部 6 轮单次运行记录

所有轮次均开启 `thinking`，上下文窗口 `1M`（`Claude Code 2.1.318` 首次测试因未知模型默认 `200K` 客户端上限在第 24 分钟 / 44 步截停，随后以 `[1m]` 后缀适配至 1M 窗口重新跑满 60 分钟）。

| Run ID | Harness | 写了 JIT | 单次官测分 (`base`) | 同炉 H2H 分 | 首步输入 | 步数 / 工具 | 累计输入（命中率） | 输出 / 估算推理 | 峰值上下文 | 源码 |
| --- | --- | :---: | :---: | :---: | ---: | :---: | :---: | :---: | ---: | --- |
| `ds_freehand_r2` | DSH Freehand `0.3.9` | **是** | **41.5** (`3679ms`) | *未入同炉* | 728 | 115 / 107 | 26.78M (99.60%) | 291.8K / 215.9K | 349.5K | [cpp](solutions/deepseek-v4.1-flash-1214/dsh_freehand_r2.cpp) |
| `ds_freehand_r1` | DSH Freehand `0.3.9` | **是** | **40.2** (`3542ms`) | **39.5** | 724 | 137 / 125 | 27.69M (99.55%) | 267.9K / 188.8K | 307.0K | [cpp](solutions/deepseek-v4.1-flash-1214/dsh_freehand_r1.cpp) |
| `ds_standard` | DSH Standard `0.2.2-rc.5` | **是** | 30.3 (`3955ms`) | **31.0** | 3,653 | 114 / 102 | 20.99M (98.80%) | 238.3K / 192.7K | 274.4K | [cpp](solutions/deepseek-v4.1-flash-1214/dsh_standard.cpp) |
| `ds_hybrid` | DSH Hybrid `0.3.9` | 否 | 26.5 (`4518ms`) | **27.0** | 3,675 | 171 / 166 | 34.45M (99.63%) | 257.9K / 191.1K | 329.3K | [cpp](solutions/deepseek-v4.1-flash-1214/dsh_hybrid.cpp) |
| `ds_claude_code` | Claude Code `2.1.318` | 否 | 19.5 (`3433ms`) | **19.8** | 7,674 | 127 / 111 | 24.24M (99.65%) | 221.3K / 214.8K | 270.2K | [cpp](solutions/deepseek-v4.1-flash-1214/claude_code.cpp) |
| `ds_minimal` | DSH Minimal `0.2.2-rc.5` | 否 | 18.7 (`4043ms`) | **19.0** | 872 | 108 / 110 | 23.01M (99.56%) | 294.6K / 212.9K | 342.9K | [cpp](solutions/deepseek-v4.1-flash-1214/dsh_minimal.cpp) |

---

### 2.2 五路同炉交替 H2H 逐题明细（`ds1214_h2h`）

6 个程序（`reference` + 5 份提交）同炉 3 轮正反轮转交替（共享基线均时 `3906.8ms`，9 题最大离散度仅 **`2.7%`**），完整数据见 [ds1214_h2h.json](data/ds1214_h2h.json)：

| 输入 | 电路族 | `ref` (离散度) | **Freehand r1** | **Standard** | **Hybrid** | **Claude Code** | **Minimal** |
| --- | --- | :---: | ---: | ---: | ---: | ---: | ---: |
| `input_01` | 深链 | 3684.5ms (1.8%) | **1094.4ms** (42.0) | 1656.8ms (30.1) | 2351.7ms (21.7) | 2815.1ms (17.8) | 3116.9ms (15.6) |
| `input_02` | 深链 | 3669.3ms (0.6%) | **699.2ms** (57.0) | 1264.0ms (37.7) | 2383.6ms (21.3) | 2839.4ms (17.5) | 3074.7ms (15.8) |
| `input_03` | 深链 | 3611.4ms (2.3%) | **2017.8ms** (24.6) | 2085.2ms (23.9) | 2321.8ms (21.6) | 2816.8ms (17.4) | 3204.2ms (14.6) |
| `input_04` | 阵列乘法器 | 4062.9ms (1.3%) | **864.9ms** (52.9) | 1537.5ms (35.0) | 1869.1ms (29.4) | 2919.3ms (19.2) | 3004.8ms (18.5) |
| `input_05` | 阵列乘法器 | 4411.9ms (2.7%) | **1182.0ms** (45.0) | 1628.1ms (35.8) | 1853.2ms (32.0) | 3631.8ms (16.2) | 3161.1ms (19.2) |
| `input_06` | 阵列乘法器 | 4314.2ms (1.6%) | **909.8ms** (53.3) | 1592.0ms (35.8) | 1940.0ms (30.1) | 2804.9ms (21.3) | 3003.4ms (19.8) |
| `input_07` | 寄存器堆 | 3801.3ms (1.7%) | 2518.1ms (26.9) | 2473.7ms (27.4) | **2269.6ms** (29.9) | 2823.7ms (23.6) | 2930.4ms (22.5) |
| `input_08` | 寄存器堆 | 3720.0ms (1.1%) | 2452.3ms (27.0) | 2442.6ms (27.1) | **2344.0ms** (28.3) | 2799.9ms (23.2) | 2997.9ms (21.2) |
| `input_09` | 寄存器堆 | 3885.2ms (2.7%) | 2564.5ms (27.0) | 2607.5ms (26.5) | **2424.6ms** (28.6) | 3010.4ms (22.4) | 2899.0ms (23.4) |
| **汇总** | **几何均时 / 总分** | **3906.8ms** | **`1415.0ms` / `39.5`** | **`1865.9ms` / `31.0`** | **`2183.5ms` / `27.0`** | **`2930.4ms` / `19.8`** | **`3042.1ms` / `19.0`** |

> 附注：曾尝试将不同温度下测出的原始毫秒数直接套入静态基线折算，结果虚抬了冷机下测出的 `Claude Code`（误算成与 `Hybrid` 持平）。同炉重测纠正了这一点：同一温度下 `Hybrid (27.0)` 对 `Claude Code (19.8)` 实际 9–0 胜出，而各自原本的交替官测分（`40.2 / 30.3 / 26.5 / 19.5 / 18.7`）与同炉 H2H（`39.5 / 31.0 / 27.0 / 19.8 / 19.0`）全部只差 `±0.7` 分以内。

---

### 2.3 多工具环境下的 `bash` 偏好审计

| 运行（均开放多工具） | 暴露工具数 | `bash` 占比 | 实际调用明细 | 专用写/改/搜工具 |
| --- | :---: | :---: | --- | :---: |
| `DSH Standard` | 15 | **98.0%** (100/102) | `bash`×100, `job_output`×2 | **0** |
| `DSH Hybrid` | 8 | **96.4%** (160/166) | `bash`×160, `run_code`×4, `inspect`×2 | **0** |
| `Claude Code`（60m 完整） | 9（含延迟） | **99.1%** (110/111) | `Bash`×110, `Read`×1 | **0** |
| `Claude Code`（24m 截停） | 9 | **97.9%** (47/48) | `Bash`×47, `Read`×1 | **0** |
| **4 轮合计** | — | **97.7%** (417/427) | 非 bash 合计仅 10 次 | **0** |

在 `bash` 调用内容里，81%–84% 为复合命令，47%–60% 直接将写文件、编译和跑测合并在一次工具往返中完成。这也解释了为什么在单文件任务上它与 `Freehand` 更契合；但在大型多文件仓库里是否仍维持如此极端的比例，还需要另行验证。

---

## 三、复测方法

仓库内已归档全部 17 轮的最终 `solution.cpp`（见 [solutions/](solutions/)）。如需在自己机器上复测：

1. 克隆原赛题仓库 [Wendystar0628/AI-All-Round-Bench](https://github.com/Wendystar0628/AI-All-Round-Bench)，获取 No.04 的 `reference_solution.cpp`、`grader.cpp` 与公开/隐藏测试输入；
2. 使用相同的编译参数编译 `reference` 与待测源码：
   ```bash
   g++ -O2 -std=c++20 -march=native -fopenmp -o candidate solutions/gpt-6.3-astra/dsh_hybrid_xhigh_fast_r1.cpp
   ```
3. 建议使用 `OMP_NUM_THREADS=16`（或本机固定核数）并通过多路轮转交错运行 3–5 轮取中位数；若在笔记本上跨批对比，建议临时关闭 CPU 睿频以消除热降频漂移。

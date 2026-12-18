# 新版 verl / FSDPTurbo 的 R3 未暂存增量补丁

本目录归档当前新版代码中的未暂存增量，以及未被 Git 忽略的独立新文件。它是代码补丁归档，不是完整的训练环境或运行脚本备份，也不是某个历史任务启动时的代码快照。导出时间、源仓库 HEAD、逐文件基线与校验值见 `export-manifest.json`。

## 文件与基线

| 文件 | 源仓库 | 范围 |
| --- | --- | --- |
| `newverl-unstaged.patch` | `/efs_rl/y00943488/v4-turbo/verl` | 4 个文件，457 行新增、15 行删除；其中 2 个新增测试文件 |
| `turbo-unstaged.patch` | `/efs_rl/y00943488/v4-turbo/FSDPTurbo_cp_0_merge_new_1127_rebuild` | 9 个文件，2095 行新增、3 行删除；包含全部 5 个未跟踪新文件 |
| `export-manifest.json` | 两个仓库 | 导出时间、HEAD、补丁 SHA256、文件清单、相关暂存区 blob、排除的暂存增量和校验结果 |

**两个补丁的基线都是导出时各自仓库的暂存区（index），不是单独的 HEAD。** 已暂存的修改没有重复导出；标记为 `MM` 的文件只导出第二段，即 index 到工作区的变化。verl 两个测试文件原先是 intent-to-add 状态，仍作为完整新文件包含在补丁中。忽略文件、缓存和其他已暂存新文件不属于本次导出范围。

源仓库 HEAD：

- verl：`91b5caeb49f31fb8812c570b172879af8a19a403`
- Turbo：`f1b43b6063c0fecd05946d06cd9a95af8559a1f1`

verl 暂存区中已经有 streaming loader、MoE 权重导出辅助代码、相关模型选择/加载测试及 `transformer_impl.py` 等修改。这些属于本次补丁的已有基线，**本次未暂存补丁不包含它们**。因此，仅在干净 HEAD 上应用这两个补丁，不能保证复原当前环境；接收方应先具备相同基线。清单记录了受影响文件的 index blob，但没有额外导出一份完整的暂存区补丁。

## verl 补丁实现的功能

### 1. 将 Actor R3 开关接入 FSDPTurbo

`verl/workers/engine_workers.py` 为 `fsdp_turbo` 策略读取 `actor.fsdp_config.router_replay.mode`。`verl/workers/engine/fsdp/fsdp_turbo_impl.py` 将 `R3` 转为 Turbo 的 `distributed.router_replay_plan.mode=rollout_routing_replay`，检查不支持的模式以及 Actor 开关与 Turbo 计划不一致的情况；forward-only 且外层禁用 R3 时，关闭已有的重放计划。

配置转换支持 OmegaConf 容器，并避免直接修改原配置对象。补丁同时将 `turbo_config.ops` 注册到算子后端配置，并写入模型 HF 配置的 `ops` 字段，让新版算子配置进入模型构建流程；它本身没有硬编码某个算子必须使用 ascendc。

### 2. 对齐训练 token 与推理侧专家 ID

`prepare_model_inputs()` 在启用重放时要求存在 `routed_experts`，检查维度及 nested tensor 的 token offsets。路由展平后转换为设备上的 int32，与训练输入使用相同 padding，并用 `-1` 标记填充路由。

对于输入已经被 CP/SP 切片的路径，路由按同一 rank 和分片长度切片；存在 Ulysses group 时优先采用该 group 的 rank。对于 embedding 后才切片的路径，保持输入与路由在这一阶段的对应关系，再交由 Turbo 处理。长度不匹配、不可整除等情况显式报错，避免静默错位。

### 3. 修正 DeepSeek-V4 原生 CP 的 packed 边界传参

在 `model_type=deepseek_v4` 且 CP 大于 1 时，不再向模型传全局 packed `cu_seqlens` / `cu_seqlens_cpu`，保留 `position_ids` 供原生 CP 路径恢复文档边界。该修改针对全局边界导致进入不兼容路径、输出额外维度的问题。无 CP 或其他模型仍保留原有边界传参判定。

### 4. 管理重放缓存生命周期

保留 `FSDPTurbo` 包装对象，在优化器更新的 finally 分支和迁移至 CPU 前调用 `on_step_end()`，清理当前 step 的状态，减少跨步残留路由。

### 5. 新增测试

- `tests/workers/engine/test_fsdp_turbo_native_cp_inputs_on_cpu.py`：覆盖 DeepSeek-V4 CP4、CP1 与其他模型的边界传参区别。
- `tests/workers/engine/test_fsdp_turbo_router_replay_on_cpu.py`：覆盖 packing、padding、CP/SP 切分、输入校验、模式配置与生命周期清理。

## Turbo 补丁实现的功能

### 1. 新增显式路由重放控制器

新增 `fsdp_turbo/distributed/router_replay/__init__.py` 和 `router_replay.py`，提供 `RouterReplayPlanConfig`、`RouterReplayController`、`router_replay_modules()`、`resolve_router_replay()`。

通过根模块 pre-hook 消费 `routed_experts`，按 `apply_modules` 匹配目标 MoE/路由模块，并绑定静态层号；支持全 decoder 层槽位或仅 MoE 层的紧凑槽位。目标模块显式调用 `resolve_router_replay()` 获取重放专家 ID，不使用全局 top-k 拦截；启用重放但目标没有调用解析接口时会报错。

包含负值哨兵的 token 行，以及 top-k 大于 1 时包含重复专家 ID 的行，会回退原生路由，覆盖未录制区段和全零占位行等情况。top-k 等于 1 时，专家 0 本身合法，调用方必须用负值明确标记未录制位置。

### 2. 激活重计算使用各次前向自己的路由

每次前向保存独立路由快照，通过已有 recompute context 注册接口，为反向重计算绑定当次前向状态，防止后续 microbatch 覆盖当前重计算需要的路由。提供 step-end 清理、控制器卸载以及弱引用清理，避免安装残留。

该补丁依赖基线已经提供 `register_replay_context` / `unregister_replay_context` 等重计算接口；它不是一份独立替代整个重计算子系统的补丁。

### 3. CP 适配与配置校验

支持 embedding 后的连续/zigzag CP 路由切片。`routes_pre_sharded=True` 表示调用方已按本地训练 token 切好路由，此时发现 token 数不一致会报错，不会再次切片。

新增 `distributed.router_replay_plan` 配置及校验：模式、目标模块、专家数、布尔选项等；禁止与 fixed router 或 chunk batch 同时开启；原生 KV all-gather 且并行度大于 1 时要求预先切片。可选统计原生与重放路由的 match/flip rate。

### 4. DeepSeek-V4 MoE 接入与路由器梯度

`fsdp_turbo/models/deepseek/deepseek_v4/modeling.py` 在 Hash/TopK gate 得到原生专家 ID 后调用重放接口，再从当前 router logits 计算的 scores 中 gather 被选专家的权重、归一化并乘原缩放系数。专家选择复用 rollout 记录，权重计算仍保留当前 router 的可微路径。

注意：代码在未启用 R3 时同样按原生专家 ID 重新计算这段权重；这也是补丁的实际改动范围，不能将其理解为只在 R3 分支内执行的改动。

### 5. 新增文档和测试

- `docs/zh/features/router_replay.md`：配置、模型接入、fallback、CP 与重计算约束；训练指南新增入口链接。
- `tests/unit_tests/distributed/router_replay/test_router_replay.py`：覆盖路由替换、fallback、梯度、层映射、重计算快照、多控制器隔离、CP 切分及清理。
- `tests/unit_tests/models/test_deepseek_v4_router_replay.py`：验证 DeepSeek-V4 接入后的 gate 梯度。

## 使用方法

先准备**完整代码副本**，并确认副本具备与导出时相同的暂存区基线；不要直接在当前训练使用的原仓库上应用。下面路径仅为示例，应替换成实际副本路径：

```bash
cd /path/to/verl-copy
git apply --check /efs_rl/y00943488/v4-turbo/r3/newverl-unstaged.patch
git apply /efs_rl/y00943488/v4-turbo/r3/newverl-unstaged.patch

cd /path/to/turbo-copy
git apply --check /efs_rl/y00943488/v4-turbo/r3/turbo-unstaged.patch
git apply /efs_rl/y00943488/v4-turbo/r3/turbo-unstaged.patch
```

普通 `git apply` 不会自动暂存补丁，确认后自行决定是否暂存。需要运行副本时，应在 Ray 启动脚本设置副本的 `PYTHONPATH`。

R3 运行还需要推理侧录制专家路由、Actor 侧 R3 模式与相匹配的 Turbo replay plan。这两个源码补丁不包含训练启动脚本、运行配置、vLLM 修改或 `ray_actor_max_concurrency=4096` 的实验配置，不能仅应用补丁就认为这些设置已经生效。

## 对应的四机实验日志

当前新 verl＋新 Turbo、Ray Actor 并发 4096 实验：

- 任务名称：`dsv4-r3-newverl-newturbo-c4096-4node-1217-2348`
- 平台 JobID：`645b62a6-b056-46e3-9783-cf44bb47d2e0`
- 日志目录：`/efs_rl/y00943488/v4-turbo/log/dsv4-r3-newverl-newturbo-c4096-4node-1217-2348-20261217_235358/`
- 主日志：`/efs_rl/y00943488/v4-turbo/log/dsv4-r3-newverl-newturbo-c4096-4node-1217-2348-20261217_235358/dsv4-r3-newverl-newturbo-c4096-4node-1217-2348-20261217_235358.log`
- 值守记录：`/home/y00943488/yundao-runs/20261217/r3-concurrency4096/`，其中 `duty.md`、`latest.json`、`c4096-job.json` 记录授权、巡检结果与提交信息。

该实验使用 `/efs_rl/y00943488/v4-turbo/verl` 和 `/efs_rl/y00943488/v4-turbo/FSDPTurbo_cp_0_merge_new_1127_rebuild`；保留全层 R3、level2、IS/RS，关闭 fused kernel，`actor_rollout_ref.rollout.ray_actor_max_concurrency=4096`。日志用于追溯实际运行；本目录补丁仍以导出时的代码状态为准，不是任务启动时的完整代码快照。

## 本次验证

已对两个补丁分别执行以下验证：

1. 从源仓库 index blob 构建临时基线，执行 `git apply --check`，再实际应用补丁。
2. 逐文件比对应用结果与源工作区内容，并检查可执行位和符号链接类型。
3. 核对源仓库 Git 状态及 index 条目未改变；未启停或干预训练。

以上验证均通过。本次导出没有重新执行 CPU 单测或训练实验；测试文件包含在补丁内，不代表本次已重跑通过。补丁可应用性也不等于训练精度或长跑稳定性已经得到验证。

## oldverl 增量补丁（新增归档）

`oldverl-r3-vs-verl-cp-2-new.patch` 是 **oldverl 的 patch**：以 `/efs_rl/y00943488/v4-turbo/verl-cp-2-new` 当前工作区为基线，导出 `/efs_rl/y00943488/v4-turbo/verl-cp-2-new-r3` 当前工作区多出的修改，包含暂存、未暂存及独立新增文件之间的实际内容差异。它不是直接相对干净 HEAD 的补丁。两目录 HEAD 均为 `236579c1cbc9c59aec85e57b9814a5fe1890c3c7`。

本次已按用户要求回退 R3 目录 `verl/utils/distributed/device.py` 的 NPU 查询重试与缓存，使其与基础目录及 HEAD 一致；该改动不在 oldverl patch 内。

补丁包含 5 个文件：

- `verl/workers/engine_workers.py`：为 fsdp_turbo 接入 R3 模式。
- `verl/workers/engine/fsdp/fsdp_turbo_impl.py`：R3 配置校验、路由 token 对齐、padding 与 CP/SP 切分；保留 Turbo 对象并在更新/CPU offload 时调用 `on_step_end()`；通过 `export_hf_weights()` 适配推理同步和 HF 权重导出。后两项不能理解为只受 R3 开关控制的改动。
- `docs/advance/fsdp_turbo_backend.rst`：增加 R3 配置说明。
- `tests/workers/engine/test_fsdp_turbo_router_replay_on_cpu.py`：新增路由对齐、模式和生命周期测试。
- `tests/workers/engine/test_fsdp_turbo_export_hf_weights_on_cpu.py`：新增权重导出适配测试。

两个目录共有的 rank0/meta 权重加载、专家权重流式导出、模型选择兜底和进程组超时修改不重复包含。请对具备相同当前工作区基线的完整代码副本执行 `git apply --check` 后再应用，不要将此补丁叠加到已经包含这些改动的 R3 目录。

原 `verl-unstaged.patch` 已重命名为 `newverl-unstaged.patch`，内容及 SHA256 不变；它仍是新版 `/efs_rl/y00943488/v4-turbo/verl` 导出时 index 到工作区的归档，与本次 oldverl 补丁的基线不同。`turbo-unstaged.patch` 保持原名及原内容。

本次 oldverl patch 已在隔离的基线文件中通过 `git apply --check`、实际应用及逐文件内容/权限比对。未重跑训练或单测，未启停任务，源仓库暂存区未修改。导出清单见 `oldverl-export-manifest.json`。

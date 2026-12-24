# 验证实验的两臂配方（A：论文形状，B：双峰形状）

spec #89 的验证实验只改变一个变量：奖励形状。A 臂就是现有的 rubric-rlcr 主运行，
B 臂把奖励换成双峰形状。两臂共用同一个基座 checkpoint、同一份数据与全部超参。

| 臂 | 奖励形状 | 置信度读出 | 渲染命令 |
| --- | --- | --- | --- |
| A | `paper` | 文本解析（打分段） | `render_verl_recipe.py configs/verl/rubric-rlcr.yaml --arm a` |
| B | `bimodal` | 文本解析（打分段） | `render_verl_recipe.py configs/verl/rubric-rlcr.yaml --arm b` |

- 不带 `--arm` 时脚本输出与现有主运行逐字相同（只有配方自身的 override）。
- 带 `--arm a` 时在配方输出之后追加一行
  `+ray_kwargs.ray_init.runtime_env.env_vars.CYGNUS_REWARD_SHAPE=paper`。
- 带 `--arm b` 时追加 `CYGNUS_REWARD_SHAPE=bimodal` 与
  `CYGNUS_REWARD_TAU=<tau>`（`--reward-tau` 覆盖，默认 `0.2`；该参数只对 B 臂有效）。
- 形状选择走与 `CYGNUS_CONFIDENCE_SOURCE` 相同的 `ray_kwargs.ray_init.runtime_env.env_vars`
  通道，因此训练进程与奖励 worker 看到同一个环境变量。

## CLI 演示四角奖励

不启动训练也能看到四个角的精确奖励。示例输入覆盖四个象限
（做对+确信、做错+不确定、做对+不确定、做错+确信），脚本化打分器给每条记录一个置信度：

```bash
uv run python -m cygnus.cli \
    --rollouts examples/bimodal-corners-rollouts.jsonl \
    --scorer examples/scripted-scorer-corners.json \
    --reward-shape bimodal
```

输出中四条 `rollout ...` 行的 `reward=` 分别是 `1.500`（正确峰）、`1.300`（自知峰）、
`0.700`（低估谷）、`0.050`（高估谷，全局最小），且每行 `shape=bimodal`。

## 用 launcher 启动某一臂

真实启动走 `scripts/launch_rubric_rlcr_cygnus.sh`，新增三个变量：

- `REWARD_ARM`：留空 = 现有单运行（逐字不变）；`a` = 论文形状；`b` = 双峰形状。
  其它取值直接 `exit 2`。
- `REWARD_TAU`：只对 `REWARD_ARM=b` 有效，默认 `0.2`；`a` 臂或留空时设置它会报错退出。
- `ARM_RECORD_DIR`：`REWARD_ARM` 非空时必填。两臂的 deployment 记录写在这个**共享**
  目录里（必须在 `CKPT_ROOT` 下、在持久卷上），而不是各自的 `RUN_DIR`；留空时设置它
  同样报错。每个实验（包括 τ 扫描的每个点）必须用自己的 `ARM_RECORD_DIR`。

**每臂必须有自己的 `RUN_NAME`**，因此也有自己的 `RUN_DIR`、checkpoint 目录、诊断目录和
`metrics.jsonl`。两臂共享 run 目录时 `trainer.resume_mode=auto` 会让 B 臂从 A 臂的
checkpoint 续训，冻结记录也停在 A 臂；共享的只有 `ARM_RECORD_DIR`。

```bash
REWARD_ARM=b REWARD_TAU=0.2 \
ARM_RECORD_DIR=/mount/checkpoints/cygnus/arm-records/spec89-tau0.2 \
bash scripts/launch_rubric_rlcr_cygnus.sh
```

非空 `REWARD_ARM` 时，launcher 会：

- 渲染配方时额外传 `--arm <arm>`（B 臂另传 `--reward-tau <tau>`），所以渲染出的
  override 里带上 `ray_kwargs.ray_init.runtime_env.env_vars.CYGNUS_REWARD_SHAPE`
  （B 臂另带 `CYGNUS_REWARD_TAU="<tau>"`，引号保持字符串），与
  `CYGNUS_CONFIDENCE_SOURCE` 走同一通道；
- `export CYGNUS_REWARD_SHAPE`（a→`paper`，b→`bimodal`），B 臂另
  `export CYGNUS_REWARD_TAU`；A 臂会 `unset CYGNUS_REWARD_TAU`；
- 把 `REWARD_ARM` / `REWARD_SHAPE` / `REWARD_TAU` / `ARM_RECORD_DIR` 写入
  `launch_env.txt`；`env.txt` 记录的是有效形状（留空臂记成 `paper`）。

留空 `REWARD_ARM` 的默认单运行会显式 `export CYGNUS_REWARD_SHAPE=paper` 并
`unset CYGNUS_REWARD_TAU`。另外三个 launcher（`launch_grpo_cygnus.sh`、
`launch_rlcr_cygnus.sh`、`launch_rubric_rlcr_async_cygnus.sh`）做同样的钉死，因此环境里
残留的 `CYGNUS_REWARD_SHAPE=bimodal` 不会静默改变任何对照臂的奖励。

## 续跑规则

同一 `RUN_NAME` 续跑时，`launch_env.txt` 是冻结记录。launcher 在复用
`recipe_overrides.txt` 之前会检查，任一不一致即 `exit 2`：

- `REWARD_ARM` / `REWARD_SHAPE` / `REWARD_TAU` / `ARM_RECORD_DIR` 必须与冻结记录逐字
  相同（换臂或换 τ 必须用新的 `RUN_NAME`）；冻结的 `launch.sh` 也把这些值钉住，经它续跑
  不会漏掉臂；
- 臂运行会重新渲染配方并与缓存的 `recipe_overrides.txt` 比较。缓存里带着
  `CYGNUS_REWARD_SHAPE` / `CYGNUS_REWARD_TAU` 的 Ray runtime-env 覆盖，只信「文件已存在」
  会让 driver 与 reward worker 用两种形状；
- `check_arm_symmetry.py record` 只在记录与新值完全相同时接受覆盖；同一目录里另一 τ 的
  记录会报错并提示换 `ARM_RECORD_DIR`。

## 预检：两臂对称性

`cygnus.adapters.verl_config` 的值对象承载启动预检：

- `ArmDeployment` 记录一个臂的部署量：基座 checkpoint（`model_path`）、数据目录
  （`data_dir`）、`rollout_n`、`temperature`、`max_response_length`、
  `total_training_steps`、`seed`。后五项可由 `ArmDeployment.from_recipe(recipe, ...)`
  从配方读出，前两项是 launcher 输入。
- `ArmDeploymentRecord`（`arm` + `ArmDeployment` + 本臂的 `reward_shape` / `reward_tau`）
  与 `ArmDeploymentFile` 负责把本臂记录读写为
  `${ARM_RECORD_DIR}/arm_deployment-<arm>.json`。形状与 τ 只记录、不参与跨臂比较——
  它们正是两臂之间唯一允许不同的量。
- `ArmSymmetryCheck().validate({arm.name: deployment}, TwoArmRecipes())` 逐项比较两臂，
  任一共享量不一致时抛 `ValueError`，并逐项给出键名与两值（例如
  `rollout_n differs between arms: a=32, b=16`）。任一臂缺部署记录同样失败。

launcher 在启动前调用 `scripts/check_arm_symmetry.py record`：

- 把本臂 deployment 写到 `${ARM_RECORD_DIR}/arm_deployment-<arm>.json`，并先校验它的
  `rollout_n` 与 launcher 实际使用的 `ROLLOUT_N` 一致（`temperature` 从配方读，不另设变量）；
- 若**同一 `ARM_RECORD_DIR` 下已存在另一臂的 deployment 文件**，就用它做跨臂比较，不一致
  则退出 2；
- 若不存在（该臂首次启动），只校验本臂记录与配方一致，并打印
  「另一臂尚未记录，跳过跨臂比较」。理由：此时没有可信的另一臂数据，凭空造一份再比较
  证明不了任何事；跨臂比较推迟到另一臂写出自己的记录之后。因此两臂的启动顺序无所谓：
  第一次比较发生在第二条臂启动前，而不是训练结束之后。

`check_arm_symmetry.py` 也可独立使用：

```bash
uv run python scripts/check_arm_symmetry.py check \
    "$ARM_RECORD_DIR/arm_deployment-a.json" "$ARM_RECORD_DIR/arm_deployment-b.json"
uv run python scripts/check_arm_symmetry.py check "$ARM_RECORD_DIR"
```

不一致时打印 `ValueError` 的完整消息并以非零退出。

## 运行中途看 pilot 判据

launcher 只在训练结束后才写 `reward_summary.json`，pilot 的 30 步判据不能等它。诊断 JSONL
在训练过程中就按进程落盘，可以直接对诊断目录重算：

```bash
uv run python scripts/summarize_reward_diagnostics.py \
    "$RUN_DIR/reward_diagnostics" /tmp/pilot-summary.json
```

摘要里的 `reward_shape` / `reward_tau` 表明这一批行属于哪个形状与 τ；`gate_mean`、
`low_confidence_mass`（`q ≤ 0.35` 的占比）与 `low_confidence_accuracy` 就是 pilot 判据与
中止线的数据源。0.35 这个桶贴着的是默认 `τ = 0.2` 的危害区边界（约 0.353）；换 τ 时桶与
边界的距离随之改变，所以要看同一份摘要里的 `reward_tau`。同一个诊断目录里出现两种形状
或两个 τ 时摘要直接报错，不会把两种奖励定义合并。

## 审计 B 臂

health 复算用审计行记录的形状与 τ 重建奖励，并要求当前环境与之相同。审计 B 臂时二选一：

```bash
CYGNUS_REWARD_SHAPE=bimodal CYGNUS_REWARD_TAU=0.3 uv run python scripts/audit_health.py \
    --run-dir "$RUN_DIR" --step 10

uv run python scripts/audit_health.py --run-dir "$RUN_DIR" --step 10 \
    --reward-shape bimodal --reward-tau 0.3
```

不带这两个值（或带错值）时复算显式 `exit 2`，不会用默认 τ 重放。复算同时比对审计行里的
`gate` 与 `shape_term`；双峰行缺少 `reward_tau` 也直接失败。

## 自动报告

`finish_run` 生成的 `report.json` / `report.md` 读取 `launch_env.txt` 的
`REWARD_ARM` / `REWARD_SHAPE` / `REWARD_TAU`：

- B 臂的 AUROC 判据是 `REPORT`（只报告、不设门，ADR-0007），不会因为 AUROC 低于 0.6 让
  整份报告 `FAIL`，也不参与总体状态；
- B 臂多一条 pilot 判据（`gate_mean`、`low_confidence_mass`、`low_confidence_accuracy`、
  τ），同样只报告；
- 报告标题与首部标出臂与形状，健康曲线多出 gate mean 与低置信准确率两栏。

## 打分段训练臂（`SCORING_ARM=rubric-rlcr-st`）

ADR-0008 新增并列臂 `rubric-rlcr-st`：打分段作为独立训练行进入共享 actor 更新，
按 question 与段类型分别成组计算 GRPO advantage，打分段以纯 Brier 项
`1 − (o−q)²` 训练。旧 `rubric-rlcr` 臂与默认路径逐字不变。

```bash
SCORING_ARM=rubric-rlcr-st \
bash scripts/launch_rubric_rlcr_cygnus.sh
```

- `SCORING_ARM`：留空 = 旧 `rubric-rlcr` 臂；`rubric-rlcr-st` = 同步双段打分段训练臂。
  其它取值直接 `exit 2`。该臂不能与 `REWARD_ARM`（`a` 或 `b`）、延迟打分
  （`CYGNUS_DEFERRED_SCORING` 非 0）组合，异步 launcher
  （`launch_rubric_rlcr_async_cygnus.sh`）也直接拒绝它；这些组合在启动时明确失败，
  不会回退到旧打分段推理。
- 该臂钉死配方 `configs/verl/rubric-rlcr-st.yaml`、agent loop
  `scoring_training_agent`（`configs/verl/scoring_training_agent_loop.yaml`）与
  manager class `cygnus.adapters.dual_segment_training.DualSegmentAgentLoopManager`。
  旧臂钉死 `cygnus.adapters.health.HealthAgentLoopManager`；full 模式拒绝任何其它
  `AGENT_LOOP_MANAGER_CLASS`，该值写入 `launch_env.txt` 并在续跑时冻结比对。
- `SEGMENT_LOSS_MODE` 固定为 `joint_token_mean`（`L_solve + λL_scoring`，`λ=1`），
  其它取值 `exit 2`。
- **每步 optimizer step 数**：verl 会把 `ppo_mini_batch_size` 乘以 `rollout.n`。
  st 臂每步行数翻倍（2048 → 4096），因此 launcher 把 `PPO_MINI_BATCH_SIZE` 设为
  `MINI_BATCH * 2 = 128`（128 × 32 = 4096 行），保持与旧臂（64 × 32 = 2048 行）
  相同的「每个 global step 一次 optimizer step」语义；旧臂仍是 64。该值写入
  `launch_env.txt` 并在续跑时冻结比对。

### run provenance

launcher 通过 `scripts/scoring_arm_provenance.py` 从 `cygnus.reward.reflective`
的版本化 rubric 代码读取 provenance（忽略环境里残留的 `CYGNUS_RUBRIC_VERSION` /
`CYGNUS_SCORING_PROMPT_HASH` 等值），写入 `launch_env.txt` 与 `env.txt`，导出为
`CYGNUS_*` 环境变量并经 `ray_kwargs.ray_init.runtime_env.env_vars` 送到 Ray actor：

- `RUBRIC_VERSION`：`ReflectiveRubric.VERSION`（当前 `reflective-v2`）；
- `SCORING_PROMPT_HASH`：`ReflectiveRubric().template_hash()`（版本化 rubric 模板哈希）；
- 打分段 system context 独立于解题段的 `gen` 协议；训练、训练同款评测与固定 checkpoint 对照逐字复用 `ReflectiveRubric` 的完整请求。
- 新臂 `scoring_max_tokens=2048`；固定 checkpoint 对照的两种提示各使用相同 greedy 预算 2048。旧 `rubric-rlcr` 的 512 配置不变。
- `SCORING_TEMPERATURE=0.7`、`SCORING_TOP_P=1.0`：打分段采样参数（非 greedy）；
- `SCORING_LOSS_WEIGHT=1.0`：`λ`；
- `SEGMENT_LOSS_MODE=joint_token_mean`；
- `SEGMENT_LOSS_INTEGRATION=pilot_validation_required`：联合段损失的组装与遥测已暴露，
  但 verl 0.9 没有自定义 actor loss hook，其 actor 接线与每段梯度范数必须由真实训练
  instance 的 pilot 确认；在此之前报告把它列为证据缺口，不当作已验证。

### 遥测落盘与汇总

st 臂的遥测都写在 `$RUN_DIR` 下：

- `reward_diagnostics/segment_update_telemetry.jsonl`：segment 更新接缝的追加式 JSONL。
  `expanded_batch` 事件记录每步展开后的 solve/scoring 行数、`missing_pairs` 与集成缺口；
  `update_plan` 事件记录每段 `effective_tokens`、`accepted`、`parse_failures`、
  `truncated`、`unique_confidences`、`reward_mean`、`advantage_mean`、
  `nonzero_advantage_proportion`、old/new logprob 与 ratio 摘要、`gradient_norm_status`
  （可用时附 `gradient_norm`）。目录由 `CYGNUS_SEGMENT_UPDATE_TELEMETRY_DIR` 指定
  （launcher 设为 `DIAG_DIR`）。
- `reward_diagnostics/reward-diagnostics-*.jsonl`：逐 rollout 奖励诊断；
  `reward_summary.json`：`summarize_reward_diagnostics.py` 汇总；
  `scoring_costs.json`：`summarize_scoring_costs.py` 汇总的打分段耗时占比。

汇总命令：

```bash
uv run python scripts/summarize_reward_diagnostics.py \
    "$RUN_DIR/reward_diagnostics" "$RUN_DIR/reward_summary.json"
uv run python scripts/summarize_scoring_costs.py \
    "$RUN_DIR/reward_summary.json" "$RUN_DIR/metrics.jsonl" \
    "$RUN_DIR/scoring_costs.json"
```

`finish_run` 调用的 `scripts/report_rubric_rlcr_run.py` 会读 `launch_env.txt` 的
`SCORING_ARM`（缺失时回退到环境变量）：st 臂输出单独的 `report.json` / `report.md`，
列出臂名、rubric 版本、prompt 哈希、segment 遥测路径与证据缺口（遥测缺失、无
`update_plan` 记录、梯度范数缺失、奖励诊断为空、`pilot_validation_required` 等），
不套用旧臂的三条成立判据；旧臂报告保持不变。

## 不在范围内

- B2 期望值读出在本仓库内不存在，因此没有 C 臂；`双峰 + B2` 同样不开。
- 配方不设置任何 `logprobs` / `log_probs` 开关。A 臂的文本解析读出就是现有主运行的读出。
- `RewardArm` 的置信度来源只能取 `ConfidenceSource` 的成员，B2 在构造期就无法表达。

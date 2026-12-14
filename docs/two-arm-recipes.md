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

真实启动走 `scripts/launch_rubric_rlcr_cygnus.sh`，新增两个变量：

- `REWARD_ARM`：留空 = 现有单运行（逐字不变）；`a` = 论文形状；`b` = 双峰形状。
  其它取值直接 `exit 2`。
- `REWARD_TAU`：只对 `REWARD_ARM=b` 有效，默认 `0.2`；`a` 臂或留空时设置它会报错退出。

```bash
REWARD_ARM=b REWARD_TAU=0.2 bash scripts/launch_rubric_rlcr_cygnus.sh
```

非空 `REWARD_ARM` 时，launcher 会：

- 渲染配方时额外传 `--arm <arm>`（B 臂另传 `--reward-tau <tau>`），所以渲染出的
  override 里带上 `ray_kwargs.ray_init.runtime_env.env_vars.CYGNUS_REWARD_SHAPE`
  （B 臂另带 `CYGNUS_REWARD_TAU`），与 `CYGNUS_CONFIDENCE_SOURCE` 走同一通道；
- `export CYGNUS_REWARD_SHAPE`（a→`paper`，b→`bimodal`），B 臂另
  `export CYGNUS_REWARD_TAU`；A 臂会 `unset CYGNUS_REWARD_TAU`；
- 把 `REWARD_ARM` / `REWARD_SHAPE` / `REWARD_TAU` 写入 `launch_env.txt` 与 `env.txt`。

## 预检：两臂对称性

`cygnus.adapters.verl_config` 的值对象承载启动预检：

- `ArmDeployment` 记录一个臂的部署量：基座 checkpoint（`model_path`）、数据目录
  （`data_dir`）、`rollout_n`、`temperature`、`max_response_length`、
  `total_training_steps`、`seed`。后五项可由 `ArmDeployment.from_recipe(recipe, ...)`
  从配方读出，前两项是 launcher 输入。
- `ArmDeploymentRecord`（`arm` + `ArmDeployment`）与 `ArmDeploymentFile` 负责把本臂记录
  读写为 `${RUN_DIR}/arm_deployment-<arm>.json`。
- `ArmSymmetryCheck().validate({arm.name: deployment}, TwoArmRecipes())` 逐项比较两臂，
  任一共享量不一致时抛 `ValueError`，并逐项给出键名与两值（例如
  `rollout_n differs between arms: a=32, b=16`）。任一臂缺部署记录同样失败。

launcher 在启动前调用 `scripts/check_arm_symmetry.py record`：

- 把本臂 deployment 写到 `${RUN_DIR}/arm_deployment-<arm>.json`，并先校验它的
  `rollout_n` 与 launcher 实际使用的 `ROLLOUT_N` 一致（`temperature` 从配方读，不另设变量）；
- 若**同一 `RUN_ROOT` 下已存在另一臂的 deployment 文件**，就用它做跨臂比较，不一致则退出 2；
- 若不存在（该臂首次启动），只校验本臂记录与配方一致，并打印
  「另一臂尚未记录，跳过跨臂比较」。理由：此时没有可信的另一臂数据，凭空造一份再比较
  证明不了任何事；跨臂比较推迟到另一臂写出自己的记录之后。

`check_arm_symmetry.py` 也可独立使用：

```bash
uv run python scripts/check_arm_symmetry.py check \
    "$RUN_DIR/arm_deployment-a.json" "$RUN_DIR/arm_deployment-b.json"
uv run python scripts/check_arm_symmetry.py check "$RUN_DIR"   # 一个 run 目录前缀
```

不一致时打印 `ValueError` 的完整消息并以非零退出。

## 不在范围内

- B2 期望值读出在本仓库内不存在，因此没有 C 臂；`双峰 + B2` 同样不开。
- 配方不设置任何 `logprobs` / `log_probs` 开关。A 臂的文本解析读出就是现有主运行的读出。
- `RewardArm` 的置信度来源只能取 `ConfidenceSource` 的成员，B2 在构造期就无法表达。

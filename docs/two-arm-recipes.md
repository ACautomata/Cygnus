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

## 预检：两臂对称性

`cygnus.adapters.verl_config` 的两个值对象承载启动预检：

- `ArmDeployment` 记录一个臂的部署量：基座 checkpoint（`model_path`）、数据目录
  （`data_dir`）、`rollout_n`、`temperature`、`max_response_length`、
  `total_training_steps`、`seed`。后五项可由 `ArmDeployment.from_recipe(recipe, ...)`
  从配方读出，前两项是 launcher 输入。
- `ArmSymmetryCheck().validate({arm.name: deployment}, TwoArmRecipes())` 逐项比较两臂，
  任一共享量不一致时抛 `ValueError`，并逐项给出键名与两值（例如
  `rollout_n differs between arms: a=32, b=16`）。任一臂缺部署记录同样失败。

预检在启动前拒绝失去对称性的两臂，而不是等训练跑起来以后才发现。

## 不在范围内

- B2 期望值读出在本仓库内不存在，因此没有 C 臂；`双峰 + B2` 同样不开。
- 配方不设置任何 `logprobs` / `log_probs` 开关。A 臂的文本解析读出就是现有主运行的读出。
- `RewardArm` 的置信度来源只能取 `ConfidenceSource` 的成员，B2 在构造期就无法表达。

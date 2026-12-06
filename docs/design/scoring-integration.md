# 打分段在 verl 中的接线

依据：`docs/research/verl-server-facts.md` 第 4、5 节。结论：标准 reward 函数拿不到 policy rollout server 的地址，不能从 reward 函数发起生成请求。

## 路线

用自定义 AgentLoop 生成打分段。它由 `actor_rollout_ref.rollout.agent.agent_loop_config_path` 加载。

1. 用解题 prompt 生成解题段。输出只包含解题段的 `response_ids` 与 `response_mask`。
2. 构造打分请求：固定 rubric 的四条检查项（顺序是契约）、解题段原文（不改动）、输出格式说明。把它作为新的 user 回合接在解题对话之后。
3. 调用 policy rollout server，greedy，K = 1，`max_tokens` 默认 512。取得打分文本。
4. 用内核解析器抽取置信度。首次失败时，按论文事后问法重问一次（greedy，`max_tokens` 默认 20），把重问文本也记下来。
5. 打分段 token 不进入 `response_ids`；只把打分文本、重问文本与解析状态放进 `extra_fields`。训练 batch 里只有解题段。
6. reward 管理器用 `RecordedScorer` 实现内核的 `Scorer` 端口：`score()` 返回记录的首次打分文本，`reask()` 返回记录的重问文本。内核的奖励与诊断流程不变。

## 权重时机

- 同步模式：生成发生在训练步开始、上一步权重同步之后。AgentLoop 打分用的就是训练这一步的 policy 权重（π_old）。
- `colocate_async` / `separate_async`：生成与训练重叠，AgentLoop 打分用的是生成时的权重，不一定是训练步的权重。T12 要求的延迟打分需要关闭流式 reward，把打分放到 `_step_once` 的 reward 阶段（权重同步后）。当前镜像的 vLLM 0.11 缺少 `pause_generation` / `resume_generation`，需要先升级 vLLM。详见 T2 笔记第 5.3 节。

## 长度与掩码

- 打分段不追加到 `response_ids`，所以不受 `rollout.response_length` 的截断影响，也不会进入 actor loss。
- 如果实现选择追加，必须把对应 `response_mask` 设为 0；但这样会占用解题段的长度预算，不采用。

## 契约

- 打分请求包含四条检查项，顺序固定。
- 解题段原文逐字出现在请求里。
- 解析失败最多重问一次，重问文本使用论文原文。
- 每条 rollout 只打分一次（K = 1）。

## 标准 GRPO 的奖励接线（T4）

标准 GRPO 不使用打分段。它走 verl 的标准 reward loop，不新增 AgentLoop。

- 配置：`reward.reward_manager.source=importlib`，`name=VerlRewardManager`，
  `module.path=<repo>/cygnus/adapters/verl_reward.py`。加载点在
  `verl/trainer/ppo/reward.py:resolve_reward_manager_cls`。
- `VerlRewardManager.run_single(data)` 把一条 DataProto 行转成内核
  `RolloutRecord`：`uid` 是组号，`reward_model.ground_truth` 是标准答案，
  `raw_prompt` 的 user 回合给出题目，`responses` 是解题段。
- 内核配置是 `ConfidenceSource.NONE`：格式变体 `ta`，Brier 系数 0，
  `score_batch` 只算格式项和目标值项。
- 每条 rollout 的返回是 `reward_score` 加 `reward_extra_info`
  （`format`、`outcome`、`acc`、`brier_term`、`confidence`、`parse_status`）。
  同时把逐条诊断写到运行目录的 `reward_diagnostics/`，运行结束后由
  `scripts/summarize_reward_diagnostics.py` 汇总为 `reward_summary.json`。
- 奖励入口仍在 `cygnus/reward/`，不导入 verl、torch 或 vLLM。

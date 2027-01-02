# verl 的 off-policy correction 与异步训练：文档事实

一句话结论：verl 把「生成数据的 policy」「训练 epoch 起点的 policy」「正在更新的 policy」分成三个，用截断的重要性采样（TIS）和可选的拒绝采样（RS）纠正它们之间的差距。异步训练由 V1 trainer 的 `colocate_async` / `separate_async` 两种模式提供。

来源：verl 官方文档 `main` 分支，2026-12-06 查。

- `docs/algo/rollout_corr.md`
- `docs/advance/v1_async_trainer.md`
- `docs/blog/v0.7.md`（One-step-off-policy）

已核对（2026-12-07，服务器源码）：见 `docs/wiki/research/verl-server-facts.md`。v0.9.0 里有 `algorithm.rollout_correction.*`、`actor_rollout_ref.rollout.calculate_log_probs` 和 `trainer.v1.trainer_mode`（默认 `sync`）。差异：v0.9.0 没有 `score_centering`；`rollout_is` 的 YAML 默认值是 `null`（dataclass 默认 `sequence`）。

## 三个 policy

| 名字 | 含义 |
|---|---|
| π_rollout | 行为 policy。实际生成样本的那个（vLLM / SGLang，精度可能与训练引擎不同） |
| π_old | 近端 policy。训练 epoch 开始时由 `actor.compute_log_prob()` 算出 |
| π_θ | 当前 policy。正在被更新的 |

## 两种模式

| | decoupled | bypass |
|---|---|---|
| policy 数 | 3 | 2（π_rollout = π_old） |
| 配置 | `bypass_mode: false` | `bypass_mode: true` |
| 代价 | 多一次 forward（`compute_log_prob`） | 跳过 `compute_log_prob`，更快 |
| 文档说法 | 分别纠正 rollout→old 和 old→current 两段漂移；「Efficient stale data utilization」 | PPO ratio 隐式处理 IS |

## IS 的粒度

- token 级：逐 token 截断。典型阈值 1.5–5.0。文档：「Lower variance than sequence-level」。
- sequence 级：`ρ_seq = ∏_t ρ_t`。典型阈值 2.0–10.0。文档：「More sensitive to outliers than token-level」。
- 处理顺序固定：安全界 `exp(clamp(log_ratio, -20, 20))` → 截断到阈值上限（TIS，总是执行）→ 乘 `response_mask` → 可选按 batch 归一化到均值 1。

## 拒绝采样（RS）

RS 改 `response_mask`，不改权重。

- `token_k1` / `seq_sum_k1` / `seq_mean_k1`：基于 `-log r`，需要上下界，如 `"0.6_1.4"`。
- `*_k2`：`0.5 * (log r)^2`，只有上界。
- `*_k3`：`exp(log r) - 1 - log r`。文档称 K3「more stable for small KL」。

文档的选择建议：只截断「Maximizes information efficiency; extracts signal from all samples. Use when data is clean and mismatch is moderate」。加拒绝「Maximizes safety; acts as a hard trust region filter. Use when mismatch is severe or when high-weight samples are likely garbage rather than signal」。

## 配置键

```yaml
actor_rollout_ref:
  rollout:
    calculate_log_probs: true   # 必需：让 rollout 引擎输出 logprob
algorithm:
  rollout_correction:
    rollout_is: token           # "token" | "sequence" | null
    rollout_is_threshold: 2.0
    rollout_is_batch_normalize: false
    rollout_rs: null
    rollout_rs_threshold: null
    bypass_mode: false
    loss_type: ppo_clip         # "ppo_clip" | "reinforce"
    score_centering: false
```

bypass 模式额外需要：`actor_rollout_ref.actor.use_rollout_log_probs: true`、`actor_rollout_ref.actor.policy_loss.loss_mode: bypass_mode`，并把 correction 设置镜像到 `actor_rollout_ref.actor.policy_loss.rollout_correction`。

## 异步训练

`trainer.v1.trainer_mode`：

| 模式 | rollout 资源 | 文档给的用途 |
|---|---|---|
| `sync` | 与 trainer 同卡的 hybrid replica | 严格同步的基线 |
| `colocate_async` | 同上 | 用 warmup batch + partial rollout 提速 |
| `separate_async` | 独立的 rollout GPU | 训练卡不跑推理引擎 |

- One-step-off-policy（v0.7 blog）：当前训练步与下一批生成重叠。效率提升 20%–40%，稳定性「very close to strict on-policy」。
- Partial rollout：请求被中断时保留已生成的 token 和 logprob，用**更新的模型版本**续跑。代价是 trajectory 内部的 policy 版本会变。
- 文档没有给 staleness 的数值上界，也没有指定异步专用的 correction 预设。

## 监控指标

前缀 `rollout_corr/`：`rollout_is_mean`、`rollout_is_eff_sample_size`、`rollout_rs_masked_fraction`、`kl`。文档的告警条件：IS 均值 < 0.5 或 > 2.0；有效样本量 < 0.3。

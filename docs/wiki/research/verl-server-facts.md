# verl 服务器事实核对（T2）

核对日期：2026-12-07。核对对象：服务器 `/openbayes/home/cygnus/src/third_party/verl-das` 的实际源码。只做只读检查和 import 探测。没有启动训练。

## 结论速查

| 项 | 结论 |
|---|---|
| verl 版本与源码位置 | verl-das `0.9.0.dev`；子模块 verl `0.9.0`。源码在 `/openbayes/home/cygnus/src/third_party/verl-das`。没有 pip 安装的 verl 包。 |
| 重要性采样和异步配置键 | `algorithm.rollout_correction.*` 和 `trainer.v1.*` 存在。`score_centering` 没有。 |
| reward 函数调用 rollout server | 不能。标准 reward 接口不传 policy server 地址。替代路线是自定义 AgentLoop。 |
| 异步模式打分用的权重 | 不一定是训练这一步的 policy 权重。路线：把打分推迟到训练步的 reward 阶段、权重同步之后。 |
| 截断 rollout 不进 loss | 没有开关。`algorithm.norm_adv_by_std_in_grpo=false` 可以关掉 advantage 的标准差归一化。 |
| FSDP2 / vLLM / DCU | `actor_rollout_ref.actor.strategy=fsdp2`。当前镜像的 vLLM 0.11 没有 cumem，必须关闭 sleep mode。DCU 适配层是 `hcu_verl` 的四处 patch。 |

## 已核对（源码/实测）

### 1. version 和源码位置

| 项 | 值 | 依据 |
|---|---|---|
| 超级仓库 | `HYGON-AI/verl-das`，分支 `main`，commit `580141f9b7e008d8ea38a7035bfb20b7fc441e86` | 服务器 `git log -1` |
| 超级仓库 version | `0.9.0.dev` | `version/version` |
| verl 子模块 | `verl-project/verl`，分支 `release/v0.9.0`，commit `88512193628b95f24916c0898d51a8a877d09203` | `.gitmodules`、`git submodule status` |
| verl 子模块 version | `0.9.0` | `third_party/verl/verl/version/version` |
| 部署路径 | `/openbayes/home/cygnus/src/third_party/verl-das` | 服务器实际目录 |
| `/openbayes/home` | 实体路径是 `/output` | `readlink -f` |
| 安装状态 | 没有 pip 的 `verl` 包。`import verl` 报 `ModuleNotFoundError` | 服务器 `/usr/bin/python3` 实测 |
| 工作树状态 | `git status --short` 无输出。`third_party/verl` 检出干净 | 服务器实测 |
| 已检出的子模块 | 只有 `third_party/verl`。`Megatron-LM`、`VeOmni`、`verl-SpeCo` 没有检出 | 服务器实际目录 |

`hcu_verl/patch_init.py` 没有覆盖到 `third_party/verl/verl/__init__.py`。源码保持原样。安装方法见第 7 节。

### 2. 依赖版本和缺口（服务器实测）

| 包 | 服务器版本 | verl 0.9.0 的声明 |
|---|---|---|
| torch | `2.7.1+das.opt1.dtk2604.20260206.g04100de4` | 未声明固定值 |
| torch.version.hip | `6.3.26045`；`torch.cuda.device_count()=8` | — |
| vLLM | `0.11.0+das.opt1.rc4.dtk2604.torch271.20260305.g49a30c70` | `setup.py` 要求 `vllm>=0.18.0` |
| ray | `2.48.0` | `ray[default]` |
| transformers | `5.3.0` | `requirements.txt` 要求 `>=5.5.3,!=5.6.0,<5.11` |
| numpy | `1.25.0` | `requirements.txt` 要求 `numpy>=2.0.0` |
| tensordict | 无 | 要求 `>=0.8.0,<=0.10.0,!=0.9.0` |
| TransferQueue | 无 | 要求 `TransferQueue==0.1.8` |
| math_verify | 无 | `requirements.txt` 列出 |

verl-das 自己的 `requirements.txt` 写 `transformers==5.12.1`，并注释 `vllm>=0.22.0`。这和 verl 子模块的 `<5.11` 冲突。当前镜像不满足任何一套声明的下限。

这些缺口阻塞训练。本 ticket 没有安装任何包，以免顶掉 DCU 的 torch 和 vLLM。

### 3. 重要性采样和异步的配置键

#### 3.1 `algorithm.rollout_correction.*`

| 键 | YAML 实际默认值 | 说明 |
|---|---|---|
| `rollout_is` | `null` | 可选 `null`、`token`、`sequence`。`null` 表示不算 IS 权重。 |
| `rollout_is_threshold` | `2.0` | 单值 = TIS 上界。`"lower_upper"` 字符串 = IcePop 上下界。 |
| `rollout_is_batch_normalize` | `false` | 为 `true` 时把 IS 权重归一化到 batch 均值 1。 |
| `rollout_rs` | `null` | 可选 `token_k1`、`token_k2`、`token_k3`、`seq_sum_k1`、`seq_sum_k2`、`seq_sum_k3`、`seq_mean_k1`、`seq_mean_k2`、`seq_mean_k3`、`seq_max_k2`、`seq_max_k3`。可逗号分隔。 |
| `rollout_rs_threshold` | `null` | 拒绝采样的阈值。k1 用 `lower_upper`。 |
| `bypass_mode` | `false` | `false` = decoupled（3 个 policy）。`true` = bypass（2 个 policy）。 |
| `loss_type` | `ppo_clip` | `ppo_clip` 或 `reinforce`。只在 bypass 模式使用。 |

`score_centering`：**没有**。v0.9.0 源码里搜不到这个键。研究笔记里列的 `score_centering: false` 来自 `main` 文档，不适用于 v0.9.0。

注意：`RolloutCorrectionConfig` dataclass 的 `rollout_is` 字段默认值是 `"sequence"`。PPO 的 YAML 默认配置把它覆盖成 `null`。按 `ppo_trainer.yaml` 启动时，实际默认是 `null`。

#### 3.2 rollout logprob 和策略损失

| 键 | YAML 实际默认值 | 说明 |
|---|---|---|
| `actor_rollout_ref.rollout.calculate_log_probs` | `true` | `rollout.yaml` 里是 `True`。dataclass 字段默认是 `false`。IS 和 rollout/actor logprob 对比需要它。 |
| `actor_rollout_ref.actor.use_rollout_log_probs` | `false` | 在 actor 配置里存在。 |
| `actor_rollout_ref.actor.policy_loss.loss_mode` | `vanilla` | 可注册值包括 `vanilla`、`gspo`、`bypass_mode`、`clip_cov`、`kl_cov`、`gpg`、`sapo`、`dro` 等。 |
| `algorithm.adv_estimator` | `gae` | 主实验要显式设 `grpo`。 |
| `algorithm.norm_adv_by_std_in_grpo` | `true` | 设为 `false` 时 advantage 不除标准差。 |
| `algorithm.filter_groups.enable` | `false` | 过滤零方差组的开关。 |

v1 trainer 的 bypass 路径：`_compute_old_log_prob` 在 `bypass_mode=true` 时把 `rollout_log_probs` 复制成 `old_log_probs`。`apply_bypass_mode()`（它会把 `policy_loss.loss_mode` 设成 `bypass_mode` 并传 `rollout_correction`）只在旧 trainer `verl/trainer/ppo/ray_trainer.py` 里调用。v1 里没有这个调用。所以 v1 的 `loss_type=reinforce` 是否生效，源码层面看不到完整接线。未实测。

#### 3.3 异步训练

| 键 | 实际默认值 | 说明 |
|---|---|---|
| `trainer.use_v1` | `true` | 默认用 v1 trainer。 |
| `trainer.v1.trainer_mode` | `sync` | 可选 `sync`、`colocate_async`、`separate_async`。 |
| `trainer.v1.colocate_async.num_warmup_batches` | `1` | 训练开始前先提交的 warmup batch 数。 |
| `trainer.v1.separate_async.num_warmup_batches` | `1` | 同上。 |
| `trainer.v1.separate_async.parameter_sync_step` | `4` | 每个全局步做 4 次本地更新，然后同步权重。 |
| `trainer.v1.sampler.max_off_policy_threshold` | `8` | 一条 trajectory 最多跨 8 个模型版本。 |
| `trainer.v1.sampler.max_off_policy_strategy` | `drop` | 超限时丢弃，或 `wait`。 |
| `trainer.v1.sampler.sync_refill_failed_groups` | `false` | sync 模式下是否补失败的组。 |
| `actor_rollout_ref.rollout.mode` | `async` | `sync` 已删除。`RolloutConfig.__post_init__` 对 `sync` 直接抛 `ValueError`。 |

`parameter_sync_step` 的读取方式：`config.trainer.v1.get(trainer_mode, {}).get("parameter_sync_step", 1)`。所以 `sync` 和 `colocate_async` 的实际默认是 1。`separate_async` 是 4。

`separate_async` 的额外约束（源码 assert）：

- `data.train_batch_size == parameter_sync_step * actor.ppo_mini_batch_size`。
- `actor_rollout_ref.rollout.nnodes > 0`。
- `actor_rollout_ref.rollout.n_gpus_per_node > 0`。
- `actor_rollout_ref.rollout.checkpoint_engine.backend != naive`。
- 用 reward model 时，必须 `reward.reward_model.enable_resource_pool=true`。

#### 3.4 监控指标

`compute_rollout_correction_and_add_to_batch` 产出的指标统一加 `rollout_corr/` 前缀。实际键包括：

- `rollout_corr/rollout_is_mean`
- `rollout_corr/rollout_is_max`
- `rollout_corr/rollout_is_min`
- `rollout_corr/rollout_is_std`
- `rollout_corr/rollout_is_eff_sample_size`
- `rollout_corr/rollout_is_ratio_fraction_high`
- `rollout_corr/rollout_is_ratio_fraction_low`
- `rollout_corr/rollout_is_oob_ratio`
- `rollout_corr/kl`

### 4. reward loop worker 和 rollout server 地址

#### 4.1 结论

**不能。** 标准 reward 函数拿不到 policy rollout server 的地址，也不能从 reward 函数里发起生成请求。

#### 4.2 依据

- `RewardLoopManager._init_reward_loop_workers()` 创建 `RewardLoopWorker` 时只传两个参数：`config` 和 `reward_router_address`。
- `RewardLoopWorker.__init__(config, reward_router_address)`。它把这个地址传给 `load_reward_manager(..., reward_router_address=...)`。
- 这个 `reward_router_address` 是 **reward model** 的路由地址，来自 `RewardModelManager.get_router_address()`。没有 reward model 时它是 `None`。
- `NaiveRewardManager.run_single()` 调用自定义 reward 函数时，只传 `data_source`、`solution_str`、`ground_truth`、`extra_info`，以及有 reward model 时的 `reward_router_address` 和 `reward_model_tokenizer`。
- policy rollout server 的地址保存在 trainer/driver 进程的 `LLMServerManager.server_addresses`。它不写进 reward worker 的 config，也不写进 `DataProto`。
- `LLMServerManager` 的全局负载均衡 actor 是匿名 actor（`ray.remote(...).remote(...)`），没有名字。reward worker 不能用 `ray.get_actor()` 查到它。

所以「自定义 RewardManager 在 reward 阶段调用 policy 的 rollout server」这条路线，按现有标准接口走不通。需要额外的接线（见 4.4 和 5.3）。

#### 4.3 替代路线 A：自定义 AgentLoop

- 配置入口：`actor_rollout_ref.rollout.agent.agent_loop_config_path`。它指向一个 Hydra instantiate 列表，每项有 `name` 和 `_target_`。
- `AgentLoopBase.__init__` 收到 `server_manager: LLMServerClient`。这个 client 可以调用 `generate(request_id, prompt_ids, sampling_params, ...)`，直接请求 policy rollout server。
- 打分段可以做成第二次 `generate` 调用。`sampling_params` 可设 `temperature=0`、`top_p=1`、`top_k=-1`、`max_tokens=512`，得到 greedy 解码。
- 打分段的 token 可以放进 `AgentLoopOutput.response_ids`，同时把 `response_mask` 对应位置设成 0。`AgentLoopWorkerTQ` 会把 `loss_mask = response_mask` 写进 TransferQueue，actor loss 用 `response_mask`，所以这些 token 不进 loss。
- 打分文本和解析出的置信度可以放进 `AgentLoopOutput.extra_fields`。`AgentLoopWorker._compute_score()` 会把它作为 `tool_extra_fields` 传给 reward loop worker。`NaiveRewardManager` 会把 `tool_extra_fields` 合并进 `extra_info`。所以自定义 reward 函数可以读取打分结果。
- 注意长度：如果打分 token 追加进 `responses`，总长度受 `data.max_response_length` 约束。要么给解题段预留长度，要么不把打分 token 放进 `responses`，只把打分文本放进 `extra_fields`。
- 注意时机：AgentLoop 在 rollout 时打分。同步模式下，这时的权重就是训练步的权重。异步模式下不是，见第 5 节。

#### 4.4 替代路线 B：训练步的 reward 阶段打分

这条路线同时解决第 5 节的权重问题。要点：

1. 关闭 rollout 时的流式 reward。默认没有 reward model 时，`RewardLoopManager.reward_loop_worker_handles` 返回 worker handles，AgentLoop 会在 rollout 时算 reward，`_step_once` 随后跳过 `_compute_reward_colocate`。要改成 `None` 才能走 trainer 侧 reward。需要 patch `get_reward_handles()` 或该 property，或改 trainer 的条件。
2. 把 policy rollout server 的地址或 client 传给 trainer 侧 reward 路径。`RewardLoopManager` 在 `_setup` 里创建，早于 `llm_server_manager`。需要调整创建顺序，或用一个自定义的 trainer/reward manager 注入地址。
3. 在 `_compute_reward_colocate` 里改用 policy server 打分。可以让自定义 RewardManager 通过 HTTP 请求 vLLM 的 OpenAI 接口，也可以让自定义 trainer 用 `self.llm_server_manager.get_client().generate(...)`。
4. 处理 server 的暂停状态。`free_cache_engine=false` 时 `sleep()` 直接返回，权重和 KV cache 留在显存。`colocate_async` 的 `on_sample_end` 会 abort 并 sleep；vLLM >= 0.12 的 `pause_generation` 会阻止新请求，打分前要 `resume_generation`。当前镜像的 vLLM 0.11 没有这两个方法，见第 7 节。

### 5. 异步模式下打分用的权重

#### 5.1 同步模式

结论：**是**。

- `PPOTrainerSync` 在 `fit()` 里：`step()` → `_add_batch_to_generate()` 提交生成 → `_step_once()` 采样 → reward → old_log_prob → update_actor → `on_step_end()` 更新权重。
- 生成发生在上一步 `on_step_end()` 权重同步之后、本步 actor 更新之前。所以 rollout server 上的权重就是训练这一步开始时的 policy 权重（π_old）。
- 默认 `parameter_sync_step=1`，没有 partial rollout。AgentLoop 在 rollout 时打分，用的也是这组权重。
- 同步模式下，标准 reward 函数仍然拿不到 policy server 地址；这条结论只说明「如果能打分，权重是对的」。

#### 5.2 `colocate_async` 和 `separate_async`

结论：**不一定**。

- `colocate_async`：`on_train_begin` 先提交 warmup batch。生成和训练重叠。`on_sample_end` abort 未完成请求并 sleep；`on_step_end` 在 actor 更新后同步权重并 `resume_generation`。
- `separate_async`：独立的 rollout server。`on_step_end` 同步 standalone server 的权重。`parameter_sync_step` 默认 4，即一个全局步内做 4 次本地更新，然后同步一次。
- replay buffer 允许一条 trajectory 跨最多 8 个模型版本（`max_off_policy_threshold: 8`），超出按 `drop` 处理。
- 每个生成结果带 `global_steps` 标记。`LLMServerClient.generate()` 把它变成 `min_global_steps` 和 `max_global_steps`，写进 `extra_fields`。所以可以知道一条 rollout 是哪个权重版本生成的。
- AgentLoop 在生成时打分，用的是生成时的权重。一条旧 rollout 在训练步 t 被消费时，它的置信度来自更早的权重，不是训练步 t 的权重。所以第 5 条要求不满足。

#### 5.3 路线：把打分推迟到训练步开始、权重同步之后

v1 trainer 的 `_step_once` 顺序是：

1. 从 replay buffer 采样。
2. 可选 reward：`_compute_reward_colocate`。
3. balance batch。
4. 算 `old_log_probs`。
5. 算 advantage。
6. 更新 actor。

第 2 步在上一全局步的 `on_step_end` 权重同步之后、本步 actor 更新之前。此时 rollout server 上的权重是训练步开始时的 policy 权重（π_old）。把打分放在这里，就能满足「打分用训练这一步的权重」。

具体条件：

- 必须关闭流式 reward，否则第 2 步被跳过。见 4.4 第 1 条。
- 必须给 reward 路径 policy server 的地址或 client。见 4.4 第 2、3 条。
- `colocate_async` 默认 `parameter_sync_step=1`，每个本地步的 reward 阶段都对应刚同步的权重。
- `separate_async` 默认 `parameter_sync_step=4`。只有每个全局步的第一个本地步对应刚同步的权重。若要求每个本地步都精确，设 `parameter_sync_step=1`，或增加同步频率。
- 当前镜像的 vLLM 0.11 缺少 `pause_generation`/`resume_generation`。`colocate_async` 的 resume 调用没有 try/except，会在第一个 `on_step_end` 抛异常。所以这条路线在当前镜像上还需要升级 vLLM，见第 7 节。

#### 5.4 重要性比值如何进入估计量

- `compute_rollout_correction_and_add_to_batch` 用 `rollout_log_probs` 和 `old_log_probs` 计算 `rollout_is_weights`，写回 batch。
- `verl/workers/utils/losses.py` 选择 `rollout_is_weights`，传给 policy loss。policy loss 在算策略梯度时乘上它：`compute_policy_loss_vanilla`、`gspo` 等函数里执行 `pg_losses = pg_losses * rollout_is_weights`。
- reward manager 在 `old_log_probs` 计算之前运行，拿不到训练步的 actor logprob。所以 reward manager 自己没法算这个比值。
- 对 GRPO 路线，loss 侧的 IS 权重会把解题段的比值乘到由奖励得到的 advantage 上。sequence 级 IS 与奖励算术第 9 节的「置信度来自当前打分器、解题段带比值」一致。token 级 TIS 是逐 token 的近似。
- 打分 token 的 `response_mask=0`，所以它们不进入 IS 权重的计算。

### 6. 截断 rollout 和 advantage 标准差

#### 6.1 截断的 rollout 不进 loss：没有开关

- `SingleTurnAgentLoop` 把 `response_ids`、`response_mask`、`response_logprobs` 截到 `rollout.response_length`。截断后 `response_mask` 仍全是 1。
- vLLM server 把 `finish_reason` 的 `"stop"` 和 `"length"` 都映射成 `stop_reason="completed"`。AgentLoop 看不出是正常结束还是长度截断。
- `data.truncation` 只用于 prompt 的 tokenize 截断（`legacy_data.yaml`），不是 rollout 截断。
- DAPO 的 overlong buffer 是奖励惩罚，不是排除。键是 `reward.reward_kwargs.overlong_buffer_cfg.{enable,len,penalty_factor,log}` 和 `reward.reward_kwargs.max_resp_len`。
- `algorithm.filter_groups` 过滤零方差组，不过滤截断样本。

路线：

1. patch vLLM server，保留 `finish_reason="length"`，或在 AgentLoop 里检查最后一个 response token 不是 EOS。
2. 在自定义 AgentLoop/AgentLoopManager 里丢弃这条 trajectory，或把整条 `response_mask` 设为 0。
3. 只设 `response_mask=0` 会消掉这条样本的 token 梯度，但它仍进入 GRPO 的组统计（组均值/标准差）。要完全排除，需要从 batch 里丢掉它，或在组统计前过滤。

#### 6.2 advantage 不除标准差：有开关

键是 `algorithm.norm_adv_by_std_in_grpo`。默认 `true`。设成 `false` 即不除标准差，对应 Dr.GRPO 的做法。

同时要显式设 `algorithm.adv_estimator=grpo`。YAML 默认是 `gae`。

### 7. FSDP2、vLLM 和 DCU 适配

#### 7.1 FSDP2

- 规范键是 `actor_rollout_ref.actor.strategy=fsdp2`。
- `FSDPActorConfig.__post_init__` 会把 `self.strategy` 同步到 `fsdp_config.strategy`。只设 `fsdp_config.strategy=fsdp2` 而 `actor.strategy` 仍是 `fsdp` 时，可能被覆盖回 `fsdp`。用 actor 级键。
- 默认值：`actor.strategy=fsdp`，`fsdp_config.strategy=fsdp`，`fsdp_config.model_dtype=fp32`，`fsdp_config.dtype=bfloat16`，`param_offload=false`，`optimizer_offload=false`，`reshard_after_forward=true`。
- HCU 的 FSDP2 示例还设 `actor_rollout_ref.model.use_remove_padding=true`、`actor_rollout_ref.actor.use_dynamic_bsz=true`、offload 全关。
- 引擎实现支持 `strategy` 为 `fsdp` 或 `fsdp2`。未训练，显存和吞吐未实测。

#### 7.2 vLLM 配置和 sleep mode

| 键 | 默认值 | 当前镜像的建议 |
|---|---|---|
| `actor_rollout_ref.rollout.name` | 无默认，示例用 `vllm` | `vllm` |
| `actor_rollout_ref.rollout.mode` | `async` | `async` |
| `actor_rollout_ref.rollout.tensor_model_parallel_size` | `2` | 按显存和卡数设 |
| `actor_rollout_ref.rollout.gpu_memory_utilization` | `0.5` | HCU 示例用 0.4–0.8 |
| `actor_rollout_ref.rollout.enforce_eager` | `false` | 按实测 |
| `actor_rollout_ref.rollout.free_cache_engine` | `true` | **`false`** |
| `actor_rollout_ref.rollout.enable_sleep_mode` | `true` | **`false`** |
| `actor_rollout_ref.rollout.load_format` | `dummy` | 保持 `dummy`，权重由 checkpoint engine 同步 |
| `actor_rollout_ref.rollout.checkpoint_engine.backend` | `naive` | sync/colocate 用 `naive`；separate 不能用 `naive` |

sleep mode 关闭的依据：

- 服务器安装的 vLLM 0.11 的 `vllm/device_allocator/cumem.py` 在 import 失败时注释「rocm platform does not support cumem allocator」。
- 服务器实测 `cumem_available=False`。
- vLLM 的 sleep 依赖 `CuMemAllocator`。没有 cumem 时不能 sleep。
- `free_cache_engine=false` 会让 `vllm_async_server.sleep()` 直接返回，不调用 `engine.sleep`。`enable_sleep_mode=false` 会让 vLLM 不使用 memory pool。
- HCU 示例脚本写 `enable_sleep=True`，但脚本注释的依赖是 `vllm==0.25.1`。当前镜像是 0.11.0。不能照搬。

#### 7.3 vLLM 0.11 的 API 缺口

服务器实测：

- `AsyncLLM.pause_generation`：不存在。
- `AsyncLLM.resume_generation`：不存在。
- `AsyncLLM.sleep`、`wake_up`、`reset_prefix_cache`：存在。

verl 0.9.0 的 `abort_all_requests()` 调用 `engine.pause_generation(...)`，异常被 catch。`resume_generation()` 调用 `engine.resume_generation()`，没有 catch。`colocate_async.on_step_end` 会调用 `resume_generation_replicas()`。所以 `colocate_async` 在当前镜像上会在第一个 `on_step_end` 抛 `AttributeError`。

verl 0.9.0 的 `setup.py` 要求 `vllm>=0.18.0`。当前 0.11.0 不满足。异步训练在当前镜像上源码不兼容。没有启动训练，启动未实测。

#### 7.4 verl-das 的 DCU 适配层

安装方法：

- `tests/hcu/ci/prepare_workspace.sh` 把 `hcu_verl/patch_init.py` 复制到 `third_party/verl/verl/__init__.py`。
- `patch_init.py` 是上游 `verl/__init__.py` 加两处：`import torch`，以及末尾的 `if torch.version.hip is not None: from hcu_verl import verl_adaptor`。
- `hcu_verl` 包必须在 `PYTHONPATH` 上。HCU 示例的 `PYTHONPATH` 包含仓库根、`third_party/verl`、`third_party/Megatron-LM`、`third_party/verl-SpeCo`。

`hcu_verl/adaptor/verl_adaptor.py` 注册的 patch：

| 目标 | 内容 |
|---|---|
| `verl.plugin.platform.platform_rocm.PlatformROCm.rollout_env_vars` | 加 `SGLANG_USE_AITER=0` 默认值。 |
| `verl.trainer.constants_ppo.PPO_RAY_RUNTIME_ENV` | 加 `RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO=0`、`TORCH_CPP_LOG_LEVEL=fatal`、`GLOG_minloglevel=3`、`GPU_MAX_HW_QUEUES=10`。`NET_TYPE=mlnx|shca` 时再加 RCCL/RoCSHMEM 变量。 |
| `verl.utils.flops_counter._DEVICE_FLOPS` | 加 BW1000、BW1100、BW1101 的 flops。 |
| Megatron `FileSystemWriterAsync.preload_tensors` | DCU 的 checkpoint 预读 patch。 |

这个适配层**不**增加 sleep mode 支持。

HIP 可见性规则：

- 不要全局 export `HIP_VISIBLE_DEVICES`。它会覆盖 Ray 给每个 actor 的分配。
- DCU 上只有 `HIP_VISIBLE_DEVICES` 影响可见性。
- `RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO=0` 阻止 Ray 清空 `num_gpus=0` actor 的可见性。HCU 的 `constants_ppo.py` 已经设置它。
- 上游 `PlatformROCm.ray_noset_envvars` 告诉 Ray 不要管理 `HIP_VISIBLE_DEVICES` 和 `ROCR_VISIBLE_DEVICES`。

HCU 示例还设置：

- `VLLM_CUDART_SO_PATH=/opt/dtk/hip/lib/libgalaxyhip.so`
- `VLLM_USE_V1=1`
- `VLLM_DISABLE_COMPILE_CACHE=1`（来自 HCU runtime env）
- `HSA_NO_SCRATCH_RECLAIM=1`（来自 HCU runtime env）

这些在当前镜像上未实测。

## 未核对

本 ticket 明确不启动训练。以下内容没有核对：

- `sync`、`colocate_async`、`separate_async` 三种模式在 DCU 上的实际启动。
- FSDP2 在 8×K100_AI 上的显存、吞吐和 checkpoint 行为。
- vLLM 权重同步（`naive` 的 IPC/共享内存路径）在 DCU 上的实际行为。
- 当前镜像能否升级到 vLLM >= 0.18、transformers 5.5.3–5.10，同时不破坏 DCU 的 torch 栈。
- 更新后的 DCU vLLM 是否支持 cumem 和 sleep mode。
- policy rollout server 的 HTTP 生成、延迟和并发表现。
- `loss_type=reinforce` 在 v1 trainer 里是否真正生效（源码只看到旧 trainer 调用 `apply_bypass_mode`）。
- `colocate_async` 的 partial rollout 和 replay buffer 在 DCU 上的实际行为。
- 实际吞吐。

## 对实现的影响

- ADR-0003 的「打分器是 policy 自己」不变。生成打分段的调用需要新增接线：自定义 AgentLoop，或 trainer 侧的延迟打分。
- 异步模式的主实验要求打分用训练步的权重。流式 reward 是 v0.9.0 的默认路径，必须先关闭它，才能把打分放到训练步的 reward 阶段。
- 当前镜像不能直接启动 verl 0.9.0 训练。环境升级是后续 ticket 的前置条件。

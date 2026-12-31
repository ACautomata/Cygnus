---
status: accepted
---

# 训练栈用 verl，所有对比组在本框架重跑

训练栈用 verl（verl-das，verl 0.9）+ vLLM + FSDP2。verl 以固定版本的第三方源码基座引入，DCU 适配用可审计的 patch 文件。不用论文的 TRL + Open-R1 代码。所有对比组（标准 GRPO、RLCR、rubric-rlcr）都在本框架里用同样的数据、步数和优化配置重跑，不拿论文的数字当对比结果。原因：需求要求能用配置在 GRPO / DAPO / GSPO 之间切换，并支持带重要性采样的异步训练。这些是 verl 的现成能力。

## Considered Options

- **论文的 TRL + Open-R1 代码**。能最直接复现论文。但没有现成的算法切换和带重要性采样的异步训练，而且它默认的 vLLM colocate 模式依赖 sleep mode，DCU 上不可用。

## Consequences

- 两个基线组同时是管线校验。先在本框架里复现论文的数字（Math：标准 GRPO 72.9 / AUROC 0.47，RLCR 72.7 / 0.67），再解释 rubric-rlcr 的结果。
- 论文发布的 checkpoint 要用我们的评测代码跑一遍，校验指标实现。
- DCU 上 vLLM sleep mode 不可用。已核对（2026-12-07）：当前镜像的 vLLM 0.11.0 没有 cumem allocator（源码注释「rocm platform does not support cumem allocator」）。`actor_rollout_ref.rollout.enable_sleep_mode` 和 `free_cache_engine` 必须为 false。权重同步和显存安排按服务器的实测来。
- 基座版本已核对（2026-12-07）：`HYGON-AI/verl-das` 的 `main`（commit `580141f9b7e008d8ea38a7035bfb20b7fc441e86`，版本 `0.9.0.dev`）；子模块 `third_party/verl` 固定到 `verl-project/verl` 的 `release/v0.9.0`（commit `88512193628b95f24916c0898d51a8a877d09203`，版本 `0.9.0`）。源码部署在 `/openbayes/home/cygnus/src/third_party/verl-das`。决策方向不变：继续用这个固定基座。注意：当前镜像不满足 verl 0.9.0 的依赖下限（vLLM 0.11.0、transformers 5.3.0；verl 要求 vLLM >= 0.18.0、transformers >= 5.5.3,<5.11，且缺少 tensordict、TransferQueue、math_verify）。vLLM 0.11 还缺少 `AsyncLLM.pause_generation`/`resume_generation`，`colocate_async` 在源码层面不兼容。训练前必须先解决镜像依赖。详见 `docs/wiki/research/verl-server-facts.md`。

- 更正（2026-12-13）：T10 实际训练使用的是 `/openbayes/home/cygnus/python-packages` overlay（vLLM 0.21.0、transformers 5.5.4、torch 2.10.0+dtk），已满足 verl 0.9.0 的声明下限（vLLM >= 0.18.0；transformers >= 5.5.3,< 5.11）。基础镜像仍不满足；任何训练入口必须先挂这个 overlay。

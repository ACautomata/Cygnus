# Frontier：rubric-RLCR 估计器与机制层定理包

本包是 `cygnus/` 生产代码里 Microscopium `@check` 装饰器所绑定命题的 Lean 4 证明。
整个 Lean 项目共 15 个 `.lean` 文件：13 个保留模块、1 个独立研究审计模块
（`Frontier/Audit/CalibrationSurrogate.lean`，未绑定 `@check`）与根汇总模块 `Frontier.lean`；
`@check` 绑定的 55 条定理全部位于 13 个保留模块。

- 工具链：Lean `v4.36.0`；依赖以 `mathlib` `v4.36.0` 为主，并拉取 `brownian-motion`
  （固定提交 `8fd8dc52830cdd07cf9cc8eadd533e284425fa6f`，即 `8fd8dc5`）。保留模块只
  `import Mathlib...` 与包内模块，不 `import BrownianMotion`，因此不会编译
  brownian-motion 自身的测度论与文档模块。
- 依赖版本由 `lean-toolchain` 与 `lake-manifest.json` 固定；任何准备流程都不运行
  `lake update`。

## 模块

`Frontier.lean` 是汇总导入模块，只 import 下列 13 个保留模块与 1 个独立审计模块；`lakefile.toml` 的
`globs = ["Frontier", "Frontier.+"]` 与 `defaultTargets = ["Frontier"]` 保证 `lake build`
既编译根模块也编译全部模块。13 个保留模块各自只保留本模块内被 `@check` 绑定的定理，
定理名与所属 Lake 模块和 Python 侧 `@check(Lean(module=..., theorem=...))` 声明一致。

| 模块 | 被 `@check` 绑定的公开定理数 |
| --- | ---: |
| `Frontier/Layers/Protocol.lean` | 2 |
| `Frontier/Bridge/RewardIdentity.lean` | 2 |
| `Frontier/Mechanism/Reward.lean` | 8 |
| `Frontier/Mechanism/BayesAct.lean` | 2 |
| `Frontier/Mechanism/Bimodal.lean` | 8 |
| `Frontier/Mechanism/BimodalBayesAct.lean` | 2 |
| `Frontier/Estimator/Direct.lean` | 1 |
| `Frontier/Audit/InformationState.lean` | 2 |
| `Frontier/Audit/EstimatorComparison.lean` | 6 |
| `Frontier/Audit/PolicyOptimization.lean` | 4 |
| `Frontier/Audit/PromptComparison.lean` | 7 |
| `Frontier/Audit/SegmentTraining.lean` | 10 |
| `Frontier/Grid/EstimatorComparisonGrid.lean` | 1 |
| `Frontier/Audit/CalibrationSurrogate.lean` | 独立研究审计（未绑定 `@check`），13 |
| **合计** | **55** |

独立研究审计模块 `Frontier/Audit/CalibrationSurrogate.lean` 给出校准代理奖励的 13 条静态期望
奖励定理（CS1–CS13，见 `docs/wiki/research/calibration-surrogate-reward.md`）；它不引入生产
实现或 `@check` 绑定，仍随 Frontier 全量构建编译并受禁止项扫描。

Python—Lean 关系以 `cygnus/` 中的 `@check` 装饰器为唯一来源：共 83 条绑定、61 个被装饰
Python 目标，由 `cygnus/cli/proof_bindings.py` 经 Microscopium `SpecRegistry` 收集，不存在
独立策略清单或盘点器。

原 `proofs/tex/` 下的 TeX 推导稿只对应已删除的非绑定定理与旧网格层，已随本包收敛于
2027-01-01（#283）整体移除；数学陈述以保留模块的 Lean 定理类型为准，不再另维护 TeX 副本。

## 构建

```bash
# 仓库根目录：准备共享只读依赖缓存并执行 lake build（门面 `proof` 检查的入口）
python proofs/tools/prepare_proofs.py

# 依赖已就绪时可直接构建
cd proofs && lake build
```

`prepare_proofs.py` 按 `lean-toolchain` 与 `lake-manifest.json` 的内容哈希在共享只读缓存
（默认 `~/.cache/cygnus-lean`，可用 `CYGNUS_LEAN_CACHE_DIR` 覆盖）准备依赖并链接到
`proofs/.lake/packages`；Frontier 的编译产物留在当前 worktree 的 `proofs/.lake/build`，
并以成功标记记录。构建产物（`.lake`、`*.olean`、`*.ilean`、`*.ltar` 与临时探针）不入库。

## 验证

- `uv run python .github/scripts/validate.py --scope full --check proof`：调用
  `prepare_proofs.py` 准备依赖并 `lake build`，编译退出码 0 即 `passed`、非 0 即 `failed`。
- `uv run python .github/scripts/validate.py --scope full --check reward-identity`：由
  Microscopium `CheckRunner` 对 83 条绑定逐条裁决（定理存在、编译无错、无 `sorry`、公理
  闭包 ⊆ `{propext, Classical.choice, Quot.sound}`），严格 `Manifest` 要求 `@check` 声明的
  pytest 节点全部实际运行且 `passed`；证据写入 `reports/reward-identity.json` 与 `.md`
  摘要（不入库）。
- 禁止 `sorry`、`admit`、`native_decide` 与 `axiom`；`tests/test_proof_sources.py` 对全部
  Frontier 源码做文本扫描。

## 边界

Lean 定理只陈述其类型中的数学内容（有限支撑上的 `ℚ`/`ℝ` 代数与解析性质），不声称真实
LLM 训练收益、生产实现等价或实验结果；前提、适用域与数学边界见各定理类型、
`docs/agents/gradient-policy-formalization.md` 与 `docs/wiki/research/`。Lean 证明不能替代
实验，实验也不能替代 Lean 证明。

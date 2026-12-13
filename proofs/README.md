# Frontier：rubric-RLCR 定理包

本包从零重建，服务于 spec #57 的估计器层与机制层定理清单。当前内容由 ticket #58
（E2 桥引理 + 证明管线）交付；ticket #59–#64 在其上填充。包**不继承** PR #23/#55 的
任何结论，也不复活 #33 路线。

- 工具链：Lean `v4.36.0`、Mathlib `v4.36.0`（`lake-manifest.json` 固定）。
- 构建产物不入库：`/.lake`、`*.olean`、`*.ilean`、`*.ltar`、TeX 中间产物与 PDF 均已忽略。

## 模块表

| 模块 | 内容 | 层标注 |
| --- | --- | --- |
| `Frontier/Layers/Prob.lean` | 有限概率空间 `FinProb`、`E`、`Var`、`var_eq`、`mass`、`sliceSum`、`IsDetGiven`、`CondMean`、`sliceVar` | agnostic |
| `Frontier/Layers/LayerTags.lean` | 不透明 `QuestionId`/`SolveText`；`est_l2_not_determine_l1_witness` | agnostic（跨层反例） |
| `Frontier/Layers/Protocol.lean` | 协议/机制级奖励 `rewardOf` 及其化简引理 | L2（协议事实） |
| `Frontier/Bridge/RewardIdentity.lean` | E2 两条定理：`est_reward_simplify_of_valid`、`est_reward_expectation_bridge` | L2 / agnostic |
| `Frontier/Grid/Params.lean` | 网格参数（分母 20、`qNum`、`qOfNum`、`cNum`、`kOf`）与 `#eval` 基数 | agnostic（网格层） |
| `Frontier/Grid/BridgeGrid.lean` | `grid_reward_bridge`、`grid_reward_ge_half`、`grid_reward_eq_half_at_witness` 及 `_rat` 桥接推论 | agnostic（网格层） |
| `Frontier.lean` | 汇总导入（只含本票模块；#63 收口） | — |

## 定理计数

主陈述 6 条（design.md D 节 #58 清单的逐一展开；该节把网格层三项合并编号为 4–5）：

| # | 定理 | 层 |
| --- | --- | --- |
| 1 | `est_reward_simplify_of_valid` | L2 |
| 2 | `est_reward_expectation_bridge` | agnostic |
| 3 | `est_l2_not_determine_l1_witness` | agnostic |
| 4 | `grid_reward_bridge` | agnostic |
| 5 | `grid_reward_ge_half` | agnostic |
| 6 | `grid_reward_eq_half_at_witness` | agnostic |

辅助引理（单列，不计入主陈述）：

- `FinProb.E_add`、`FinProb.E_sub`、`FinProb.E_mul_left`、`FinProb.E_const`、`FinProb.E_congr`、`FinProb.E_add3`、`FinProb.var_eq`；
- `rewardOf_true`、`rewardOf_false`；
- `grid_reward_bridge_rat`、`grid_reward_ge_half_rat`、`grid_reward_eq_half_at_witness_rat`。

`var_decomp`（A 节的总方差分解）按归属留给 ticket #59（E3），本票不陈述、不留占位。

## 构建

```bash
cd proofs
lake exe cache get        # 首次；或按 .spec57-notes/BUILD-PRIMER.md 用 cp -al 预热
lake build                # 退出码 0
```

网格基数由 `Frontier/Grid/Params.lean` 的 `#eval` 打印：

```
21    -- (Finset.range 21).card
126   -- (Finset.range 21).card * 2 * 3（n ∈ Fin 21 × c ∈ Bool × K ∈ {2,4,8}）
```

## TeX

```bash
cd proofs
xelatex -interaction=nonstopmode -halt-on-error tex/main.tex
xelatex -interaction=nonstopmode -halt-on-error tex/main.tex   # 第二遍不得有 undefined reference
```

`tex/sec-e2-bridge.tex` 中每条命题的 `\label{thm:<Lean 名>}` 与 Lean 定理名一一对应。

## 公理记录

临时文件（已删除，未入库）中执行 `#print axioms`，输出如下：

```
'Frontier.est_reward_simplify_of_valid' depends on axioms: [propext, Classical.choice, Quot.sound]
'Frontier.est_reward_expectation_bridge' depends on axioms: [propext, Classical.choice, Quot.sound]
'Frontier.est_l2_not_determine_l1_witness' depends on axioms: [propext, Classical.choice, Quot.sound]
'Frontier.Grid.grid_reward_bridge' depends on axioms: [propext]
'Frontier.Grid.grid_reward_ge_half' depends on axioms: [propext]
'Frontier.Grid.grid_reward_eq_half_at_witness' depends on axioms: [propext]
'Frontier.Grid.grid_reward_bridge_rat' depends on axioms: [propext, Classical.choice, Quot.sound]
'Frontier.Grid.grid_reward_ge_half_rat' depends on axioms: [propext, Classical.choice, Quot.sound]
'Frontier.Grid.grid_reward_eq_half_at_witness_rat' depends on axioms: [propext, Classical.choice, Quot.sound]
'Frontier.FinProb.var_eq' depends on axioms: [propext, Classical.choice, Quot.sound]
```

没有 `sorryAx`；网格判定只经过 kernel（`decide`）。

## 形式化边界

1. **概率模型**：有限支撑、`ℚ` 值权重，不使用测度论。所有陈述对任意有限联合分布成立，不要求独立或矩假设。
2. **协议/机制级**：格式谓词是抽象 `Bool`；奖励函数 `rewardOf` 按协议事实引用，正则/解析器不形式化。填补规则留待 ticket #61。
3. **层纪律**：本包没有任何以 L1 逐题正确率 `p` 为前提的定理；`est_l2_not_determine_l1_witness` 是跨层组合不可构造的最小证据；L2 陈述不与 L1 量并列。包内不出现 `v_U = 0` 与 `p ∈ (0,1)` 并存的命题。
4. **网格层**：所有网格命题写成整数标度（分母 800），只用 kernel `decide`；`_rat` 推论负责把整数命题翻译回 `q = k/20` 的 `ℚ` 形式并连接到 `rewardOf`。网格是反例判定与 attainment 证据，不替代全称定理。
5. **入口**：本票不新增任何 Python 测试或运行时入口；`cygnus/`、`configs/`、`scripts/` 与训练路径不受影响。

## 与其他 ticket 的接口

- #59：在本包 `FinProb` 上添加 `var_decomp` 与 E3 方差定理；可复用 `E_*` 与 `var_eq`。
- #60：E4 基线定理，使用 `FinProb.E` 的线性性。
- #61：机制层引用 `rewardOf` 与格式谓词抽象。
- #62：E5 在 `ℝ` 上另起 `noncomputable section`，只借用本包类型区分的约定。
- #63：完成 `Frontier.lean` 汇总导入、TeX 收口与本 README 定稿。

<!-- ticket-59 -->

（待 ticket #59 填充：E3 方差层与 `var_decomp`。）

<!-- ticket-60 -->

（待 ticket #60 填充：E4 基线层。）

<!-- ticket-61 -->

（待 ticket #61 填充：机制层 M1–M4。）

<!-- ticket-62 -->

（待 ticket #62 填充：E5 直接项与导数层。）

<!-- ticket-63 -->

（待 ticket #63 填充：汇总导入、TeX 收口、换名检验与最终定理 → 层总表。）

<!-- ticket-64 -->

（待 ticket #64 填充：可测性表与证据边界。）

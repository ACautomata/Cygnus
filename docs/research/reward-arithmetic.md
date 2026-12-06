# 奖励算术：Lean 4 验证

一句话结论：本项目用到的奖励算术、重要性采样恒等式和截断的有偏性，都已用 Lean 4 + Mathlib 证明。下面每条结论都有对应的自然语言证明。Lean 源码是同目录的 `Verify.lean`，括号里是对应的定理名。

## 怎么复现

- 工具链：Lean 4.36.0（`leanprover/lean4:v4.36.0`），Mathlib 的 `v4.36.0` 标签。
- 步骤：在一个空目录里运行 `lake new demo math`，把 `Verify.lean` 放进 `demo/`，在 `demo/` 里运行 `lake env lean Verify.lean`。退出码 0、没有输出就是通过。
- 验证日期：2026-12-06。

## 记号

- `c`：目标值，0 或 1。
- `q`：置信度。
- `R c q = c − (q − c)²`：论文正文的 Eq. 8。
- `Rcode f c q = ½f + ½c + ½(1 − (c − q)²)`：论文代码实现的奖励。`f` 是格式。
- `ExpR p q`：解题段以概率 `p` 答对、置信度固定为 `q` 时的期望奖励，按 Eq. 8 计。

## 结论与证明

### 1. 目标值是 0 或 1 时，`R c q = 2qc − q²`

证明：展开 `c − (q − c)² = c − q² + 2qc − c²`。c 是 0 或 1 时 `c² = c`，前两项抵消。（`R_binary`）

### 2. 正确与错误的差距是 `2q`

`R 1 q − R 0 q = 2q`。证明：代入第 1 条。（`R_gap`）

### 3. 端点与排序

- `R 1 1 = 1`，`R 0 1 = −1`，`R 1 0 = 0`，`R 0 0 = 0`。（`R_extremes`）
- 答错的 rollout 奖励不高于 0：`R 0 q ≤ 0`。（`R_wrong_nonpos`）
- q 在 [0, 1] 时，答对的 rollout 奖励不低于 0：`0 ≤ R 1 q`。（`R_correct_nonneg`）
- 答对的 rollout 里，置信度越高奖励越高。（`R_correct_mono`）
- 答错的 rollout 里，置信度越高奖励越低。（`R_wrong_mono`）

### 4. 期望奖励是 `p² − (q − p)²`

`ExpR p q = p² − (q − p)²`。证明：代入第 1 条，`p(2q − q²) + (1 − p)(−q²) = 2pq − q²`，再配方。（`ExpR_eq`）

推论：

- 期望奖励不超过 `p²`。当且仅当 `q = p` 时取等。（`ExpR_le`、`ExpR_eq_iff`）
- p 在 [0, 1] 时 `p² ≤ p`。（`sq_le_self`）
- 置信度校准时，准确率从 `p₁` 升到 `p₂` 带来的期望奖励增量是 `(p₂ − p₁)(p₁ + p₂)`，不是 `p₂ − p₁`。（`ExpR_gain`）

### 5. 组内置信度相同时，中心化后的奖励是 `2q` 倍的中心化正确性

证明：由第 1 条，`R = 2q·c − q²`。减去组均值时，常数项 `q²` 抵消。（`const_q_centered`）

### 6. 论文代码的奖励是 Eq. 8 的正仿射变换

格式有效时 `Rcode 1 c q = 1 + ½ · R c q`。证明：`1 − (c − q)² = R c q + (1 − c)`，代入后 c 项抵消。（`Rcode_affine`）

推论：

- `Rcode 1 1 q − Rcode 1 0 q = q`。标准 GRPO 的差距是 ½。所以相对纯正确性奖励，差距是 `2q` 倍。（`Rcode_gap`、`Rl_gap`、`Rcode_gap_ratio`）
- 端点：答对且 q = 1 得 1.5；答错且 q = 1 得 0.5；q = 0 时不论对错都是 1。（`Rcode_extremes`）
- 格式有效时奖励不低于 ½。所以格式失败（0）比任何格式有效的结果都低。（`Rcode_valid_lower`）
- 排序性质与 Eq. 8 相同。（`Rcode_correct_mono`、`Rcode_wrong_mono`）
- 组内置信度相同时，中心化后的 `Rcode` 等于 `q` 乘以中心化后的正确性。（`const_q_centered_code`）

### 7. 重要性采样恒等式

在有限空间上，`Σ (t/b)·f·b = Σ t·f`。条件是 b 为 0 的地方 t 也为 0。（`is_identity`）

证明：逐项看。b 不为 0 时 `(t/b)·b = t`。b 为 0 时 t 也为 0，两边都是 0。

### 8. 截断有偏

截断后的权重有上界（`trunc_bound`），但第 7 条的恒等式不再成立。（`truncation_bias`）

反例：行为分布是 (½, ½)，目标分布是 (¾, ¼)，阈值是 1，`f = 1`。截断后的期望是 ¾，真实期望是 1。

## 对设计的含义

- 打分器对每条 rollout 给出差不多的 q 时，Brier 项不加入新信息，只把 advantage 放大 `2q` 倍（相对纯正确性奖励）。q 接近 0 时差距消失，没有学习信号。所以训练中要记录平均置信度和组内奖励差距。
- 解析失败时「Brier 项记 0」在代码形式下是最低分，比任何格式有效的结果都低。所以解析失败用填补。
- 重要性采样只纠正解题段的过期。打分器的过期不由它纠正：旧 rollout 的置信度是旧打分器给的。

# rubric-rlcr 与 RLCR 的偏差-方差前沿

本目录保存 Lean 4 形式化证明和自然语言 LaTeX 证明。证明不依赖训练产物。
自然语言版本见 `rlcr-frontier.tex`。

## 结论范围

固定解答分布时，任何置信度机制的 Brier 风险都不低于 RLCR 的理想极限。因此，
不能声称 rubric-rlcr 的置信度估计必然优于 RLCR。见 `Frontier/Rlcr.lean`。

允许 rubric-rlcr 的正确率更高后，可证明一个条件性结论。设：

- `pR`, `pU`：RLCR 和 rubric-rlcr 的逐题正确率；
- `mR`, `mU`：对应的平均置信度；
- `vR`, `vU`：单次置信度的条件方差；
- `K`：rubric-rlcr 的条件不相关打分数；
- `Δ = pR(1-pR) - pU(1-pU)`。

若

1. `pU > pR ≥ 1/2`；
2. `(pU-mU)^2 ≤ (pR-mR)^2`；
3. `vU/K - vR < Δ`，

则 rubric-rlcr 的校准偏差不差，总方差严格更小。这是弱帕累托支配。
若第 2 条也严格，则工作点严格位于 RLCR 左上。

这些是**条件性数学结论**，不是对现有训练结果的断言。正确率、校准偏差、
方差和相关性必须由实验测量。

## 文件

- `Frontier/Core.lean`：Brier 风险分解、帕累托支配、反例。
- `Frontier/Rlcr.lean`：固定正确率时的 RLCR 理想下界。
- `Frontier/Advantage.lean`：置信度方差对奖励方差的影响。
- `Frontier/Correctness.lean`：正确率优势、平均打分、精确阈值和前沿。
- `Frontier/Paper.lean`：聚合工作点及最终命题。
- `rlcr-frontier.tex`：使用 `theorem`、`lemma`、`proposition`、`proof` 环境的文稿。

## 复现 Lean 证明

要求 Lean `v4.36.0` 和 mathlib。进入本目录：

```bash
cd proofs
lake exe cache get
lake build Frontier
```

`lake-manifest.json` 固定依赖版本。全部定理无 `sorry`。
Lean 的 `lake build` 会生成 `.lake/`；该目录及编译产物不提交。

## TeX

文稿使用 `ctexart` 和 `amsthm`，可用 XeLaTeX 编译：

```bash
xelatex -interaction=nonstopmode -halt-on-error rlcr-frontier.tex
xelatex -interaction=nonstopmode -halt-on-error rlcr-frontier.tex
```

本次保存时本机没有 TeX 编译器，因此未生成 PDF。Lean 源码已实际构建验证。

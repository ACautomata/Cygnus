# Python Standards Gate

The syntax-decidable rules, exemptions, baseline semantics, and error format
live in `scripts/python_standards.py` (its module docstring and `RULES`).
Judgment-based rules (cohesion, naming quality, inheritance-for-reuse, class
size) are not mechanical errors and stay with standards review.

> 适用范围补充：vendored 的 Ordo 治理模块与其自测（`.github/`、`.githooks/`）由 Ordo 的 `lint_python.py` 与 `python-rules.toml`（`make lint-python`）约束，不进入本门禁扫描；`cygnus/`、`scripts/`、`tests/` 业务与仓库代码仍按本文规则与增量基线检查。

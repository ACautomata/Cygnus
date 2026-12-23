# Python Standards Gate

The `python-standards` check in `scripts/validate.py` enforces the
syntax-decidable rules of the Python standard on changed Python files in the
`ticket`, `merge`, and `full` scopes. The rule list, exemptions, incremental
baseline semantics, and error format live in `scripts/python_standards.py`
(its module docstring and `RULES`).

Judgment-based rules from the standard (cohesion, naming quality,
inheritance-for-reuse, class size) are not mechanical errors and stay with
standards review.

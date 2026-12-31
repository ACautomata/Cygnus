# Python AST lint task runner (temporary dual-track exception until Sagittarius CI covers it).
# Git Flow, Conventional Commits, PR issue links, review and lifecycle checks belong to the
# Sagittarius plugin and its .github/workflows/git-flow-lint.yml CI runner.

PYTHON ?= python3
LINT_PYTHON = $(PYTHON) .github/scripts/lint_python.py

.PHONY: help lint-python lint-python-staged

help:
	@echo "lint-python         - check tracked Python files for AST OOP rules"
	@echo "lint-python-staged  - check staged Python files only"

lint-python:
	$(LINT_PYTHON)

lint-python-staged:
	$(LINT_PYTHON) --staged

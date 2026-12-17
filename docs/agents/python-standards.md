# Python Standards Gate

The `python-standards` check in `scripts/validate.py` enforces the
syntax-decidable rules of the Python standard on **changed** Python files. It
runs in the `ticket`, `merge`, and `full` scopes. The rule list, exemptions,
and baseline semantics live in the `scripts/python_standards.py` module
docstring; this page is the short operating summary.

## Rules

| Rule id | Rejected pattern |
| --- | --- |
| `free-function` | Module-level `def` other than `main` / `__main__` entry glue |
| `function-local-import` | `import` / `from ... import` inside a function or method |
| `relative-import` | `from .x import y` |
| `try-except-import` | Import wrapped in `try`/`except` |
| `private-class` | Class named `_Foo` |
| `generic-helper-class` | Class named `Helper`, `Utils`, `Utility`, `Common`, `Misc`, `Tools`, or a name ending in one of those |
| `underscore-package` | Package directory whose name contains `_` |

Judgment-based rules from the standard (cohesion, naming quality,
inheritance-for-reuse, class size) are not mechanical errors and stay with
standards review.

## Exemptions

- Entry glue: `main`, and `def` inside `if __name__ == "__main__":`.
- Test modules: `test_*` functions, `pytest_*` hooks, `setup_*`/`teardown_*`
  hooks, `@pytest.fixture`, and `Test*` collector classes.
- Data structures: `@dataclass`, `NamedTuple`, `Enum` variants.
- Interfaces: `typing.Protocol`, `abc.ABC`.
- Framework-required inheritance: `torch.nn.Module`,
  `monai.transforms.Transform`, `diffusers.ModelMixin`, `unittest.TestCase`.
- Type aliases, module-level constants, and `typing.overload` stubs.

Class exemptions apply to the class naming rules (`private-class`,
`generic-helper-class`).

## Incremental baseline

Pre-existing violations are recorded in `scripts/python_standards_baseline.json`
as `{"file", "line", "rule", "symbol"}`. Occurrences are matched by
`(file, rule, symbol)` with multiplicity; the line is informational and may
drift.

- A violation not covered by a baseline entry fails.
- A baseline entry with no matching violation in a scanned file fails; remove
  the entry when the violation is fixed. The baseline may only shrink.
- A baseline entry that was not in the baseline at `--base` fails. New
  violations must be fixed rather than baselined.
- Only Python files changed relative to `--base` (default `HEAD`; in CI the PR
  base) are scanned. With no Python changes the check is skipped.

## Error format

```
path/to/file.py:LINE: rule-id: symbol: message
```

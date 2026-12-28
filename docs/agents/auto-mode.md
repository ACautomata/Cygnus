# Auto mode soft deny

`~/.claude/rules/` 的规则分两层落地：能从 AST 或目录结构确定性判定的部分由 `.githooks/lib/lint_python.py`（配置见 `python-rules.toml`）和 `make lint-python` / `make lint-python-staged` 检查；剩余无法确定性化的判断性规则（接口参数类型、类职责拆分、数据类里的业务逻辑、架构内外层划分与富领域模型、任务逻辑放代码而非 Makefile 内联、子代理模型档位等）可用 Claude Code auto mode 分类器的 `autoMode.soft_deny` 约束。

## 规则源文件与同步

- 唯一来源是仓库根的 `auto-mode.toml`（`[auto_mode].soft_deny`），条目按对应条款（`python.md`、`architecture.md`、`pstack-models.md`）注释。
- 分类器只读用户级 `~/.claude/settings.json`（或 `$CLAUDE_CONFIG_DIR/settings.json`）、managed settings 与 `--settings`，不读项目 `.claude/settings.json` / `.claude/settings.local.json`。
- **Cygnus 默认不在 SessionStart 自动同步**：与 Ordo 模板仓库不同，Cygnus `.claude/settings.json` 未接入 `.claude/hooks/bootstrap.sh`，因此打开会话不会自动运行 `make bootstrap-auto`、不会自动改写 `~/.claude/settings.json`，也不会自动修改远端 rulesets、labels、secrets 或安装插件。
- 需要同步时由维护者显式执行：
  - `make auto-mode`：只把 `auto-mode.toml` 的 soft deny 条目幂等合并进用户级 `settings.json`。
  - `make bootstrap-dry-run`：先以 dry-run 预览远端设置、标签、rulesets 等差异；未经维护者确认不要运行非 dry-run 的 `make bootstrap`。
- 合并幂等且只增不删：没有 `autoMode.soft_deny` 时写入 `"$defaults"` 加全部规则；已有列表时按原顺序只追加缺失条目，不重复、不擅自补 `"$defaults"`。从 `auto-mode.toml` 删除条目不会移除用户 settings 的已有条目，需要手动清理。
- 数组里的字面量 `"$defaults"` 表示拼接内置 soft deny 规则；缺少它时整个数组会替换内置规则。若用户原有列表故意不含 `"$defaults"`，同步时尊重其替换语义。
- 写入是原子的：先写同目录临时文件再替换；`settings.json` 是符号链接时更新链接目标并保留链接与原文件权限。
- 同步后可用 `claude auto-mode config` 确认生效配置。

## 约束性质

- soft deny 是软约束：分类器阻断匹配的工具调用，但用户明确的意图（或 `autoMode.allow` 条目）可以解除；需要不可解除的硬边界时用 `permissions.deny` 或 hook。
- 规则文本会被分类器读取，Claude 也可读，不要写入敏感信息。
- 确定性 lint 已覆盖的规则不在此重复；整体设计是否合理、命名是否贴切、领域规则是否正确等仍由代码审查、测试与 issue 验收把关。

## Python lint 在 Cygnus 的适用范围

- `python-rules.toml` 保持严格（`exclude = []`），仅在 `allowed_bases` 中额外允许 `"str"` / `"builtins.str"`（用于 `class X(str, Enum)` 字符串值枚举，保持运行时枚举语义不变）。`allowed_bases` 中另有框架基类与 `unittest.TestCase`。
- 在 `develop` 存量 Python 测试与部分旧脚本完成 `PY101` 等规则的并行清理之前，全仓 `make lint-python` 仍会报告存量违规；CI 的 `git-flow-lint.yml` 保留全量 `make lint-python` 检查（不缩小范围、不加目录豁免），待清理线落地后归零。
- Cygnus 既有的 `python-standards` 门禁（`scripts/python_standards.py`）继续按增量基线约束 `cygnus/`、`scripts/`、`tests/`；`.github/` 与 `.githooks/` 下 vendored 的 Ordo 治理模块及其自测（`.github/tests/`）由 `lint_python.py` 与 `python-rules.toml` 约束。

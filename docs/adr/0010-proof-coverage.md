# 独立盘点证明目标并按提交复核变更

已采纳（外部审批部分于 2026-12-31 起被取代，独立策略与盘点层于 2027-01-01 起被取代，见下方 superseded 说明）

> **Superseded（2027-01-01，#276 / #280）**：本文「选择」与「备选与代价」中关于自建独立目标策略清单与盘点治理层的部分——`cygnus/cli/proof_policy.json` 独立策略、`cygnus/cli/proof_policy.py` 策略分类器、`cygnus/cli/proof_inventory.py` 目标盘点器、`proofs/theorem-classification.json` 与全部 9 个 `tests/audit/test_frontier_*.py` Lean pytest 审计测试——自 2027-01-01 起废止（superseded），这些文件已删除。`@check` 装饰器成为 Python—Lean 关系唯一来源，由 Microscopium `SpecRegistry` 收集全部绑定；`proof` 检查只表示 `lake build` 编译门禁，`reward-identity` 以 Microscopium 原生 `CheckRunner`、严格 `Manifest` 与 `@check` 声明的 pytest 证据裁决。下方 2026-12-31 取代说明中「`proof` 状态检查直接由确定性 Lean `proof` 与 `reward-identity` 验证结果决定」仍然成立。2026-12-31 取代说明中「独立目标盘点、`cygnus/cli/proof_policy.json` 独立策略、装饰器作为关系唯一来源、稳定 relation ID 与可执行一致性测试证据、独立构建与实验实测边界的决策继续有效」里，前两项（独立目标盘点与 `proof_policy.json` 独立策略）已被本 2027-01-01 取代说明覆盖、不再有效；装饰器作为关系唯一来源、稳定 relation ID 与可执行一致性测试证据、独立构建与实验实测边界的决策仍然有效。下文保留原始历史文本不改写。

> **Superseded（2026-12-31，#266 / #267）**：本文「选择」与「备选与代价」中关于外部 proof 审批与变更复核门控的部分——包括作者逐项写 `Proof-review:` 说明、`gate.*` 变更 ID 审批、独立人工评审者（`APPROVED` / `CHANGES_REQUESTED`）作为 proof 通过条件、PR Agent 工作流与 `pr-agent-review-gate` 制品及 `review-gate.json` / gate 日志 / `REVIEW` 字段核验、PR Agent 工作流变更须人工批准——自 2026-12-31 起全部废止（superseded）。相关运行时实现（`cygnus/cli/proof_approval.py`、`cygnus/cli/proof_review.py`、PR-Agent workflow 与外部 `proof` 聚合 job）已删除，按用户决定不迁移到 Sagittarius Review Ledger，也不接入任何 AI gate。此后必需的 `proof` 状态检查直接由 `.github/workflows/validate.yml` 中针对 PR head 运行的确定性 Lean `proof` 与 `reward-identity` 验证结果决定，不再消费外部审批证据。下文保留原始历史文本不改写；其中独立目标盘点、`cygnus/cli/proof_policy.json` 独立策略、装饰器作为关系唯一来源、稳定 relation ID 与可执行一致性测试证据、独立构建与实验实测边界的决策继续有效。

## 背景

仅遍历已注册的绑定会漏掉删绑和新实现。同一定理可以约束多个实现，同一函数也可能在不同前提下具有不同性质。

## 选择

分别从 Python 和 Lean 源码发现目标，用独立策略声明必需范围和排除理由。装饰器是多对多关系的唯一来源。需求追溯引用稳定 ID，验证时从两个提交生成清单并比较。每条关系要求可执行的一致性证据。

作者逐项说明关系、测试或策略变更并关联证据。当前提交可由独立人工评审者批准，也可由 CI 根据 PR Agent 的结构化评审结果批准。独立人工评审者须为作者以外的 GitHub 用户（`User`），且评审记录中的 `author_association` 须为 `OWNER`、`MEMBER` 或 `COLLABORATOR`。

CI 核验同一仓库、同一 PR 和当前提交的最新匹配工作流。生成评审和校验评审的作业须各有一个，且在同一次运行尝试中均成功。核验产物的 SHA-256 摘要和 `review-gate.json` 中的身份信息后，从校验作业日志读取运行器记录的原始 `REVIEW` 输入。证据缺失、格式错误、截断、过期或来源不可信时，CI 无法批准。

证明复核要求 `key_issues_to_review` 为空数组、`security_concerns` 为 `No`、`relevant_tests` 为 `Yes`，且 `risk_level` 为 `low` 或 `medium`。比较字符串时忽略大小写和首尾空白。`proceed` 仅控制自动深度评审，仍要求低风险。报告分别记录两项决定，只保留判定所需的摘要和证据链接，省略评审原文。

每次推送后重新核验批准来源和证据。当前提交仍有独立人工评审者要求修改时，两种途径均受阻。批准不能豁免覆盖、证明或测试失败。

## 备选与代价

从绑定推导覆盖范围无法检测整体删除。另存完整映射表会引入第二套易漂移的对应关系。独立策略需要维护分类，按测试文件复核也会增加无关改动的审阅量。自动检查不能裁定前提是否恰当或证明生产路径已生效。独立定理仍需全量构建，实验结论仍需实测。

PR Agent 即使发现问题，也可以成功发布评审结果。因此只采信可核验的结构化结论，作业成功或评论都不能充当批准。若变更涉及 PR Agent 工作流或其配置，须由独立人工评审者批准，避免由变更后的规则批准自身。

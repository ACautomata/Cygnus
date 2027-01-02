---
type: report
title: 验收报告：独立核查、读者问答与原型复现
description: 记录 RLCR 论文 Wiki 的三项验收结果：抽样论断由独立脚本对照原文复核、未参与写作的读者仅凭 wiki 的机制问答、数值原型对论文关键数字的复现。
tags: [verification, report, acceptance, prototype]
---

# 验收报告：独立核查、读者问答与原型复现

本报告记录 wiki 交付前的三项验收及其可复跑命令。所有结果由脚本输出到 `docs/wiki/rlcr/data/`。

## 1. 随机抽样论断的独立核查

- **方法**：`scripts/wiki/rlcr/verify_claims.py` 内置 16 条候选论断（覆盖奖励公式、Theorem 1、官方配置、主表数字、prompt 修复、warmup 不一致、代码格式正则等）。脚本只读取原始 LaTeX 源码（`/Users/junran/Documents/rlcr-wiki-corpus/arxiv-src/iclr2026_conference.tex`）、官方代码（`/Users/junran/Documents/rlcr-wiki-corpus/official-code/RLCR/`）与提取出的 `paper-tables.json`，不读取 wiki 文本。固定随机种子 `20261214` 抽取 8 条逐一做确定性核验。
- **命令**：

```bash
uv run python scripts/wiki/rlcr/verify_claims.py \
  /Users/junran/Documents/rlcr-wiki-corpus \
  docs/wiki/rlcr/data/paper-tables.json \
  docs/wiki/rlcr/data/claim-verification.json 20261214
```

- **结果**（`data/claim-verification.json`）：抽样 8/16 条，**通过 8/8**。
  - C03 官方 HotpotQA RLCR 配置 reward_weights 前三项各 0.5 — PASS
  - C05 Math RLCR 分布内 AUROC 0.67 — PASS
  - C06 SFT+RLCR OOD 准确率 43.8 — PASS
  - C02 奖励 Eq. 8 形式 `c − (q−c)²` — PASS
  - C01 Theorem 1 期望奖励在 `q = p_y` 取最大 — PASS
  - C04 HotpotQA RLCR 分布内 ECE 0.03 — PASS
  - C16 官方 `tabc` 格式正则要求 `<think>/<answer>/<analysis>/<confidence>` 顺序 — PASS
  - C13 SFT+RLCR prompt 修复句 — PASS

**局限**：核查者是确定性脚本（独立于写作，不依赖 wiki 文本），不是人工同行评审；它只能验证被列出的可机检论断，不能判断叙述性解读是否合理。

## 2. 未参与写作的读者仅凭 wiki 的机制问答

- **方法**：调用一个全新上下文的子代理作为「未参与写作的独立读者」，限制它**只能读取 `docs/wiki/rlcr/` 下的论文内容页（原 01–11 编号页）与当时的索引页（现 `index.md`）**（不读 data JSON、不读仓库其它文件、不读外部语料），回答 8 道机制/数字/配方问题；由写作方对照原文与代码判分。
- **题目与判定**：
  1. Eq. 8 与官方代码训练奖励的关系 — 正确（给出 `1 + ½·Eq8` 与格式门控）
  2. Theorem 1 两个性质与正确性激励条件 — 正确（给出 `S(p,1) − S(p,0) ≤ λ` 与 Brier/log 代入）
  3. log score 在 toy arm 退化原因与阈值 — 正确（`p = 1/(e+1) ≈ 0.2689`，给 0/0.00 数字）
  4. HotpotQA 训练的 RLCR 与 RLVR 的 ECE/AUROC（分布内与 OOD 平均）— 正确（0.03/0.69 vs 0.37/0.50；OOD 0.21/0.68）
  5. SFT+RLCR OOD 准确率与修复 — 正确（43.8→49.8，附 prompt 原句）
  6. analysis 消融三条结论 — 正确（含 tokens 113 vs 92、ECE 0.09 vs 0.37）
  7. 论文与官方配置不一致至少两个 — 正确（warmup 0.1 vs 0.05/0.20 与 scheduler linear；epoch 1 vs 0.5；另给出 Eq. 8 与代码差异、Long prompt 笔误）
  8. Cygnus 双峰奖励与论文形状的最优置信度差异 — 正确（`q*=p_y` vs 端点判定、`p* ≈ 0.6098`、危害区 q≈0.3530）
- **得分**：**8/8 正确，0 处信息缺失**。
- **读者反馈的唯一含混点**：第 8 题中「最优置信度在端点」与 `p* ≈ 0.6098` 并列表述不够清楚（`p*` 是真实正确率 `p` 的阈值还是置信度阈值）。已在 [gaps-and-hypotheses.md](gaps-and-hypotheses.md) H2 写明：`q = 1` 最优当且仅当 `p > p*`，否则 `q = 0` 最优；`p*` 是 `p` 的阈值。

**局限**：读者是独立子代理而非人类；它只读 wiki 的要求由提示词约束，未做系统级只读隔离；8 题覆盖机制与关键数字，未覆盖全部分数据集数字。

## 3. 数值原型复现论文关键数字

- **方法**：`scripts/wiki/rlcr/prototype_numbers.py` 从 LaTeX 公式与提取表计算关键量并与论文数值比对。
- **结果**（`data/prototype-results.json`）：**17 项检查，0 失败**，容差在每条 `CheckResult.tolerance` 中记录（数值恒等式容差 `1e-9`～`1e-12`，报告数字比对为精确相等或 `1e-4`）。
  - 代码奖励 = `1 + ½·Eq8`：最大误差 `1.11e-16`（101×2 网格）
  - 校准 log-reward 导数在 `p = 1/(e+1)` 为零：误差 `2.22e-16`；`p* ≈ 0.26894` 对 0.269 容差 5e-4
  - 校准 Brier 期望奖励严格递增（0.01 网格最小增量 `1e-4`，对应 `p=0→0.01`）
  - 提取表中的论文数字 vs 论文表注：HotpotQA RLCR ECE 0.03、Brier 0.21、RLVR ECE 0.37、Math RLCR AUROC 0.67、SFT+RLCR OOD Acc 43.8、RLCR w/o Analysis tokens 113、RLCR-Log Acc 59.5、Calibration RL (Full Seq) Acc 0.0、SFT+RLCR tweaked OOD Acc 49.8 全部一致
  - 派生差值：HotpotQA ECE 降幅 0.34、RLCR−RLVR 准确率差 −0.9 个百分点
- **假设优先级原型**：`GapPriorityProbe` 输出（`priority_probe`）：H5 1.0 > H2 0.31 > H1 0.21 > H3 0.087 > H4 0.06。这是可观察差距的度量，不是偏好裁定。

## 总体结论

- 三项验收全部通过：抽样核查 8/8，读者问答 8/8，数值原型 17/17。
- 本库按要求置于 `docs/wiki/rlcr/`，全部页面带 OpenWiki OKF frontmatter（`type/title/description/tags`）；数据与脚本可复跑。
- 未决定事项（偏好类）留给用户：优先推进哪个假设、是否接受双峰臂 Brier/ECE 变差、是否把论文 Theorem 1 另行用 Lean4 形式化（本轮按用户指示未做 Lean 构建）。

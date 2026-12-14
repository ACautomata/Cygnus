---
type: index
title: RLCR 论文 WIKI 库
description: RLCR 论文（Beyond Binary Rewards）的 WIKI 库索引：原始来源、页面导航、复跑校验脚本与约定。
tags: [rlcr, wiki, index]
---

# RLCR 论文 Wiki 库

本库整理论文 **Beyond Binary Rewards: Training LMs to Reason About Their Uncertainty**（arXiv:2507.16806v2，ICLR 2026 投稿版，代码仓库 `damanimehul/RLCR`，固定 commit `be2624b1753d738b9552df4dd6d50ac33b3668ee`），目标是支撑后续的**改进思路与对比试验**，不是论文摘要。每个论断附 provenance（论文节/公式/表/图编号、`iclr2026_conference.tex` 行号、官方代码路径与函数），关键数字由脚本程序化提取并校对。

## 原始语料与固定来源

| 来源 | 位置 | 说明 |
| --- | --- | --- |
| arXiv LaTeX 源码 | 仓库外 `/Users/junran/Documents/rlcr-wiki-corpus/arxiv-src/iclr2026_conference.tex` | arXiv e-print 2507.16806v2，解包自 `arxiv-2507.16806v2.tar.gz` |
| 论文 PDF | `/Users/junran/Documents/rlcr-wiki-corpus/pdf/2507.16806v2.pdf` | 19 页，用于目视核对图表 |
| 官方代码 | `/Users/junran/Documents/rlcr-wiki-corpus/official-code/RLCR` | GitHub main，commit `be2624b1`（2025-08-20）；`eval_outputs/` 与 `data/` 为大数据未入库 |

论文文本中的数字均以 LaTeX 源码为准；表格数字由 `scripts/wiki/rlcr/extract_paper_tables.py` 提取到 `docs/wiki/rlcr/data/paper_tables.json`，再由 `scripts/wiki/rlcr/prototype_numbers.py` 核对到哪里、误差多少写入 `docs/wiki/rlcr/data/prototype_results.json`。

## 页面导航

| 页面 | 内容 |
| --- | --- |
| [01-paper-overview.md](01-paper-overview.md) | 论文问题、方法一句话、核心贡献、章节地图 |
| [02-terminology-map.md](02-terminology-map.md) | 论文术语 ↔ Cygnus `GLOSSARY.md` 对照表（一致/冲突/缺失） |
| [03-reward-and-theory.md](03-reward-and-theory.md) | 奖励公式（Eq. 8）、proper scoring rules、Theorem 1 与证明条件 |
| [04-log-vs-brier-and-toy.md](04-log-vs-brier-and-toy.md) | log score 失效分析、toy arm 实验、Hotpot 上的 Brier vs log 实证 |
| [05-method-and-protocol.md](05-method-and-protocol.md) | 训练配方、系统 prompt、格式协议、评估协议、论文与代码差异 |
| [06-experiments-hotpotqa.md](06-experiments-hotpotqa.md) | HotPotQA 主结果与 OOD 平均、基线对比解读 |
| [07-experiments-math.md](07-experiments-math.md) | Big-Math 主结果、SFT+RLCR、OOD 准确率崩塌与 prompt 修复 |
| [08-test-time-and-consistency.md](08-test-time-and-consistency.md) | 置信度用于 test-time scaling、自洽性分析 |
| [09-ablations-and-baselines.md](09-ablations-and-baselines.md) | analysis 消融、RL-calibration 基线、classifier 分析 |
| [10-generalization-and-distributions.md](10-generalization-and-distributions.md) | OlMo-2/Qwen3 泛化、置信度分布图 |
| [11-gaps-and-hypotheses.md](11-gaps-and-hypotheses.md) | 空白登记、可检验假设、对比试验草案与优先级（原型排序） |
| [12-verification-report.md](12-verification-report.md) | 验收报告：独立事实核查、读者问答、原型复现 |

## 复跑校验

```bash
uv run python scripts/wiki/rlcr/extract_paper_tables.py \
  /Users/junran/Documents/rlcr-wiki-corpus/arxiv-src/iclr2026_conference.tex \
  docs/wiki/rlcr/data/paper_tables.json

uv run python scripts/wiki/rlcr/prototype_numbers.py \
  docs/wiki/rlcr/data/paper_tables.json \
  docs/wiki/rlcr/data/prototype_results.json
```

## 偏好与约定

- 语言：中文正文，保留论文英文术语与代码标识符；术语对照见 02 页。
- 决策记录与约定：位置 `docs/wiki/rlcr/`；按主题分页；不新增 Lean4 模块（论文定理的验证由数值原型与原文证明共同承担，Cygnus 已有 `proofs/Frontier/Mechanism/` 的 L1–L5 可作对照，本库只引用不重建）。

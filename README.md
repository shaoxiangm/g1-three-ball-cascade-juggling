# 科研 / 项目 AI 协作模板（v0.2）

核心原则：**仓库里的 md 文件是唯一真相来源。** Chat 和 Codex 都无状态，每轮靠读文件重建上下文。

## 新项目怎么用

1. 复制整个文件夹，改成项目名，`git init`。
2. 打开 `docs/ai/prompts/chat_bootstrap.md`，连同你的项目想法贴给 AI Chat，得到 00 / 01 / 02 的草稿。你审阅修改后填入对应文件，`git commit -m "init: project docs"`。
3. 让 Codex 读 `docs/ai/prompts/codex_scaffold.md`，按 `01_ARCHITECTURE.md` 搭建骨架（这一轮叫 **R000，只有 report，没有 brief**）。
4. 从 R001 开始进入循环。

## 每轮循环

```
1. Chat：读 00 + 01 + 03 + 上一轮 report → 输出 Rxxx_brief.md 全文
2. 你：把 brief 存成 docs/ai/rounds/Rxxx_brief.md 并 commit（message: "Rxxx: brief"）   ← 不能省
3. Codex：读 AGENTS.md → brief → 执行 → 提交代码 → 跑验证 → 写 report/03_STATE → 提交文档
4. 你：把 report 贴回 Chat
   （新会话用 prompts/chat_round_review.md 开场，并贴 00/01/03 + 本轮 brief + report）
5. Chat：审阅 → 通过 / 返工 / 提议改架构 → 回到 1
```

## 每轮 Chat 需要的材料

`00_PROJECT` + `01_ARCHITECTURE` + `03_STATE` + **本轮 brief** + 本轮 report（按需加 02、04）

## 架构变更流程

Codex 只能在 report 里提议 → Chat 评估 → 你同意 → **你手动修改 `01` 并追加 `02` 的条目**，commit message 用 `D00x: 简述`。

## 文件说明

| 文件 | 谁写 | 更新频率 |
|---|---|---|
| `AGENTS.md` | 你（模板自带） | 很少 |
| `docs/ai/00_PROJECT.md` | Chat 起草，你定稿 | 很少 |
| `docs/ai/01_ARCHITECTURE.md` | Chat 起草，你定稿并维护 | 架构变更时 |
| `docs/ai/02_DECISIONS.md` | 你 / Chat | 每次重要决策 |
| `docs/ai/03_STATE.md`（≤1 页） | Codex 每轮覆盖 | 每轮 |
| `docs/ai/04_EXPERIMENTS.md` | Codex 记录，Chat 审阅结论 | 每次实验 |
| `docs/ai/rounds/` | brief：Chat 起草，你保存；report：Codex | 每轮 |
| `docs/ai/prompts/` | 固定提示词 | 偶尔优化 |
| `data/README.md` | 你 / Codex | 数据变化时 |

## 注意

- 一轮只解决一个主要问题。
- Codex 自标的 `[已验证]` 要看附带的命令输出才算数。
- Chat 看不到仓库，`03_STATE.md` 必须自包含且不超过一页。
- 纯工程项目可删除 `04_EXPERIMENTS.md`。

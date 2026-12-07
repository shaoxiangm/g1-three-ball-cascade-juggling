# AGENTS.md

## 开始工作前，按顺序阅读
1. `docs/ai/00_PROJECT.md`
2. `docs/ai/01_ARCHITECTURE.md`
3. `docs/ai/03_STATE.md`
4. `docs/ai/rounds/` 下编号最大的 `Rxxx_brief.md`（R000 脚手架轮没有 brief，改读 `docs/ai/prompts/codex_scaffold.md`）

开始前运行 `git status` 与 `git rev-parse HEAD`，记下"本轮开始时 HEAD"。若工作区不干净，先在 report 中说明原因，不要在脏工作区上跑实验。

## 规则
- 只做 brief 范围内的事。发现需要超范围改动，写进 report 的"待决问题"，不要自行处理。
- 不得修改 `00_PROJECT.md` 和 `01_ARCHITECTURE.md`。架构变更只能在 report 中提议。
- 不得自行做架构级决策（换框架、改数据流、改目录结构）。
- 所有环境、数据、结果路径用相对路径；不确定运行环境（Windows / WSL）时先写进"待决问题"。
- 不确定时停下来写进"待决问题"，不要猜。

## 信息类型标注（全项目统一四类）
- `[自述]`：用户提供、未核实的信息
- `[已验证]`：实际运行并看到结果，report 中必须附命令与输出摘要
- `[推断]`：由已验证事实推出
- `[假设]`：尚未检验

## 每轮收尾（两次提交，保证 hash 对得上实际运行的代码）
1. **提交代码**：`git commit -m "Rxxx: 简述"`，记下此 commit 的 hash。
2. 在干净工作区上运行验证/实验，记录结果。
3. 写 `rounds/Rxxx_report.md`、覆盖更新 `03_STATE.md`、追加 `04_EXPERIMENTS.md`（hash 用第 1 步的）。
4. **提交文档**：`git commit -m "Rxxx: report"`。

## 没做完或失败时
同样必须写 report 并提交。report 第一行标明状态：`完成` / `部分完成` / `失败`，写清卡在哪、已尝试什么、已有的产出放在哪。不要因为没做完就什么都不留。

## 文档体积
`03_STATE.md` 不超过一页（约 60 行）。历史细节留在各轮 report 里，03 只保留当前状态。

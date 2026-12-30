# 失败尝试记录 02 · evaluate 第二次启动（汇总键名错误，逐例日志已写、汇总未写）

- 现象：三颗种子逐例运行完成（27 s），写出 `episodes.jsonl` 与 `adaptive_selections.jsonl` 后，汇总函数在 `TRUE_LIB['B']` 处 `KeyError`（B/U 无库内真类）。逐例决策由冻结策略/阈值产生，汇总错误不影响任何逐例记录。
- 处置：修正汇总键（B/U 用 `.get`）、补齐 `by_seed` 键为字符串；由于 `run.py` 摘要变化，删除本次 evaluate 目录与旧 `freeze.json`，重新冻结后从头再跑 evaluate。**未依据任何结果调整策略、阈值、种子或对照**；重跑逐例日志由确定性采样器产生，与本次逐例记录一致。

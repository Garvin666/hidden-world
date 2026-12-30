# 失败尝试记录 01 · evaluate 首次启动（技术故障，未产出）

- 时间：2026-12-30（评估前置校验通过后立即失败）
- 命令：`python -B -X utf8 tasks/HW08_01/run.py --stage evaluate`
- 现象：`AttributeError: module 'world' has no attribute 'SHUFFLE_SEED_EVAL_BASE'`（拼写错误，应为 `SHUFFLE_EVAL_BASE`），在 evaluate 阶段创建空目录后、写出任何逐例结果之前抛出。
- 已接触的数据：进程内为 seed 10811 采样了世界数组并计算了拟合量；**没有写出任何逐例记录、汇总或决策，也没有据此查看或调整任何阈值、策略、种子、对照**。`results/evaluate/` 当时为空目录，已移除；`freeze.json` 因 `run.py` 摘要变化而重新生成。
- 处置：修正拼写错误，重新冻结（脚本摘要更新），再执行正式评估。正式评估仍使用预先冻结的种子 10811–10813。

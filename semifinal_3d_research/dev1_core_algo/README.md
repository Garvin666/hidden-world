# dev1_core_algo — 共享证据下的双任务配对决策（公开快照）

本目录是 HIDDEN WORLD 隐界项目开发 1 在 `feat/dev1-core-algo` 分支上的**公开快照**，仅包含可公开的源码、接口适配、测试与脱敏样例。它复现「同一份共享证据、不同任务/目标 → 诊断一致、动作可不同」的最小核心机制，并提供与仓库内开发 3 契约/CV 管线的接口适配。

## 目录（相对路径）

| 路径 | 说明 |
|---|---|
| `paired/physics.py` | 公共动作网格与两类任务（有墙独立轨道 / 无墙滑行轨道）的物理与命中判定 |
| `paired/policies.py` | 仅依赖共享证据的假设诊断层（6 个解释、稳健残差尺度、相容集）与动作层（候选 minimax 及各类基线） |
| `paired/generator.py` | 单个「配对家族」的合成生成器：A/B 两任务共享逐字相同的证据记录 |
| `common_r.py` | IO / 哈希 / 精确二项上界 / 家族聚类 bootstrap 等公共工具（公开副本已去掉内部目录引用） |
| `bridge/harness.py` | 预算/回执/会话账本（probe 仅计费一次、重复回执不入史、同 ID 不同载荷拒绝、锁警拒绝、多帧先归并）与开发 3 CV 适配；路径已改为相对本仓库布局：复用 `semifinal_3d_research/contracts/` 与 `semifinal_3d_research/cv_pipeline/` |
| `tests/test_public.py` | 公开冒烟测试（物理、诊断、脱敏样例回放、账本、三方法接口、真实 CV 单帧定位） |
| `examples/unit_noiseless.json` | 无噪声单元例：常量律 vs 线性阻力命中区间枚举与 ODE 校验 |
| `examples/shared_evidence_pairs.json` | 脱敏配对样例（pair_safe 执行命中 / pair_conflict 暂停），**已去除生成种子、真值与场景标签** |
| `examples/goal_change_pair.json` | 同一证据仅换目标时一个变体执行、一个变体暂停的脱敏样例 |

## 本地运行（在仓库根目录）

```bash
python -m unittest discover -s semifinal_3d_research/dev1_core_algo/tests -t semifinal_3d_research/dev1_core_algo -v
```

依赖：Python 3.12、NumPy、OpenCV（`bridge/harness.py` 调用仓库内的 `cv_pipeline/cv_frontend.py` 与 `cv_pipeline/overhead_renderer.py`，在临时目录渲染匿名帧并调用 `OverheadCVFrontend.localize`）。测试不会写入仓库受版本控制的文件。

## 明确边界（如实声明）

- **不包含**：内部留出/封存数据、私有真值、随机种子与种子映射、配对结果明细表、内部交接/裁决文档、任何已验证的封存成绩。本公开目录不能复现内部封存评测数字。
- **隔离级别**：内部评测仅为进程/逻辑隔离（同一 OS 账号仍可读私有文件），**未达到物理盲测**；公开快照不含私有真值，也不声称物理隔离。
- **开发 2 神经世界模型**：内部未收到真实模型文件，仅用解析替身完成三方法接口（`predict_observation` / `predict_task_outcome` / `feasible_action_probs`）连通性检查；本目录不包含该模型，也不声称真实神经后端或「真实联调通过」。
- **与内部冻结副本的差异**：`paired/physics.py`、`paired/policies.py`、`paired/generator.py` 与内部快照一致；`common_r.py` 仅去掉内部目录常量与改写文档串；`bridge/harness.py` 仅将 `vendor/dev3/...` 路径改为相对仓库的 `semifinal_3d_research/` 布局；样例为脱敏副本（去掉内部回放元数据与评分揭示字段）。
- 本目录不构成任何合并、覆盖或对其他队友分支的修改。

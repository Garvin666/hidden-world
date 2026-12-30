# HIDDEN WORLD · 统一插件接口契约 `interface_v1`（供开发 2 / 开发 3 并行对接）

**版本**：`latent-interface-v1.0`　｜　**依赖**：仅 Python 标准库（零第三方包）  
**目的**：在 3 人开发并行期（`12/31–1/2`）把「CV 视觉感知」「神经世界模型 + 独立评测」「一+二阶段核心算法 + 3D 展示」彻底解耦。三人只需遵守本契约，即可先用 Mock 桩全速并行开发，在 `1/2` 直接热插拔联调。

---

## 一、三端数据流

```text
[开发 3 · CVFrontend]
   FrameMeta (无隐藏物理真值)
        │  localize()
        ▼
   CVObservation (y_hat_m, sigma_cv_m, valid, ...)
        │
        ▼
[开发 1 · DecisionPolicy] ◄───► [开发 2 · WorldModel]
   HistoryStep / TaskSpec          predict_observation()
   ProbeAction                     predict_task_outcome()
        │                          feasible_action_probs()
        │  decide()
        ▼
   AgentDecision (stage1, decision_type, feasible_intervals,
                  next_probe | final_impulse_ns | abstain_reason, rollout)
        ├──► [开发 3 · 3D 交互台] 实时渲染交集/冲突区间、探针与执行/拒答状态
        └──► [开发 2 · 独立评测] 汇总 EpisodeRecord → compute_core_metrics()
```

### 共享坐标与物理符号约定（与 `v0.2.1` 和 `R1–R3` 一致）
- 轨道主轴 `x`（单位 `m`），发射原点 `x = 0.0 m`。
- 倾角 `tilt_deg > 0` 表示 **`+x` 下坡**：正向减速度 `a_+ = g(μ cos θ - sin θ)`，反向减速度 `a_- = g(μ cos θ + sin θ)`。
- 标称常数集中导出于 `DEFAULT_CONSTANTS`（`G=9.81, M0_KG=1.0, MU0=0.25, E0=0.65, L0_M=0.55, J0_NS=3.3, SIG_NOM_M=0.045, TERM_WALL_M=0.90, TERM_TIME_S=1.40, TASK_M_KG=1.05, TASK_MU=0.24, GOAL_M=0.46, TOL_M=0.085, P7_GOAL_M=0.60, P7_TOL_M=0.06`）。
- 无墙直推迁移任务（如 `P7`）：统一传 **`wall_m = None`**。

---

## 二、开发 3 对接清单（CV 前端 + 3D UI）

### 1. CV 定位输出 `CVObservation`（发给开发 1）
```json
{
  "frame_id": "ep001_reg_01",
  "y_hat_m": 0.112,
  "sigma_cv_m": 0.018,
  "valid": true,
  "wall_detected": true,
  "confidence": 0.95,
  "reason": "ok"
}
```
- **必过校验**：`validate_cv_observation(obs)`；`sigma_cv_m > 0`、`confidence ∈ [0, 1]`；若识别失败（遮挡/丢失），置 `valid=false, y_hat_m=null` 并填明 `reason`。
- **禁止字段**：不得传入或回传真值 `mu`, `e`, `tilt_deg`, `bias`, `scale`。

### 2. 决策与执行输出 `AgentDecision`（3D 网页只读消费）
```json
{
  "schema_version": "latent-interface-v1.0",
  "episode_id": "ep_p7",
  "decision_type": "probe",
  "stage1": {
    "status": "suspect",
    "alarm_locked": false,
    "chi2_min": 4.2,
    "chi2_thresh": 12.838,
    "family_probs": {"N": 0.15, "W": 0.10, "S": 0.05, "F": 0.35, "T": 0.35},
    "theta_hat_deg": 4.8,
    "reason": "mock_action_conflict"
  },
  "budget_used": 0,
  "budget_max": 2,
  "max_feas_prob": 0.52,
  "overlap_satisfied": false,
  "feasible_intervals": [
    {"label": "F_cluster", "j_min_ns": 1.65, "j_max_ns": 1.85, "posterior_weight": 0.35},
    {"label": "T_cluster", "j_min_ns": 1.30, "j_max_ns": 1.48, "posterior_weight": 0.35}
  ],
  "stop_reason": "continue_probe_to_resolve_conflict",
  "next_probe": {"probe_id": "fwd_0550", "impulse_ns": 1.6424, "target_x_m": 0.55, "wall_m": null, "cost": 1.0, "description": "long forward free slide"},
  "final_impulse_ns": null,
  "abstain_reason": null,
  "expected_voi": 0.18
}
```
- **3D 渲染约束**：直接按 `feasible_intervals` 画各候选世界簇的可行冲量区间，按 `decision_type`（`"probe" / "execute" / "abstain"`）切换状态徽标；若 `rollout` 非空，按 `times_s / x_mean_m / x_std_m` 绘制预测轨迹与不确定度带。

---

## 三、开发 2 对接清单（神经世界模型 + 独立评测）

### 1. 实现 `WorldModel` 协议
- `predict_observation(history, probe) -> PredictionDist`
- `predict_task_outcome(history, task, impulse_ns) -> (PredictionDist, Optional[RolloutResult])`
- `feasible_action_probs(history, task, candidate_impulses_ns) -> List[float]`（长度须与 `candidate_impulses_ns` 严格一致，取值 `[0, 1]`）。
- **校验函数**：`validate_prediction`、`validate_feasible_probs`。

### 2. 独立复算 4 项最少交互指标
将每局输出写入 `EpisodeRecord` 列表，调用：
```python
metrics = compute_core_metrics(
    records,
    dp_lower_bound=dp_t_star,       # 离线离散信念树 DP 下界（可选）
    fixed_ref_probes=fixed_t_bar,   # 等精度固定探针平均交互（可选）
    lambda_err=1.0,                 # 必须在协议运行前锁定
    probe_cost=0.05,                # 必须在协议运行前锁定
)
```
返回字段完整覆盖：
1. **可靠度与主指标**：`hit_rate`、`hc_err_rate`、`abstain_rate`、`t_bar`、`t_p90`、`zero_probe_rate`
2. **相对理论下界**：`excess_probes`（`t_bar - T*_DP`）、`competitive_ratio_rho`（`t_bar / T*_DP`）、`probe_saving_rate`
3. **净效用**：`u_net_mean`（`I[hit] - lambda_err * I[wrong_exec] - probe_cost * T`）
4. **两类无效交互率**：`wasted_probe_when_overlap_rate`、`wasted_probe_when_alarm_locked_rate`

---

## 四、五条强制不变量（违者直接抛 `ValueError`）

1. **零隐藏参数透传**：`FrameMeta`、`HistoryStep`、`TaskSpec`、`ProbeAction` 均禁止携带 `mu_true / e_true / tilt_true / bias_true`。
2. **锁警即禁探**：`stage1.alarm_locked == True` 时，`decision_type == "probe"` **强制抛错**（根除 `HW-08` 曾查出的 `370/753` 次已锁警仍耗预算漏洞）。
3. **三态互斥与预算硬顶**：`"probe"` / `"execute"` / `"abstain"` 对应字段严格互斥，`budget_used <= budget_max`。
4. **零 `NaN` / `Inf`**：所有 JSON 输出均经 `to_json_str(..., allow_nan=False)` 严格拦截。
5. **独立切分与预登记**：开发 2 神经模型训练/测试必须按**物理世界**严格切分；开发 3 CV 管线须先通过**无接触帧泄漏测试**；`lambda_err` 与 `probe_cost` 必须在看正式评估结果前锁定。

---

## 五、本地自检命令（在本目录运行）

```powershell
python -B -X utf8 -m unittest -v test_interface_v1.py
python -B -X utf8 mock_stubs.py
```

（若机器默认 `python` 缺依赖也无妨，本契约包 100% 仅依赖 Python 标准库，Python 3.10+ 均可直接运行。）

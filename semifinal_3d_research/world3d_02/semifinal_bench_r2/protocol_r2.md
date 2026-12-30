# 半决赛第 2 轮多因素基准｜预登记协议（种子 20270201）

**状态**：已锁定（运行前定稿，运行后严禁修改权重或阈值）。  
**背景**：第 1 轮（种子 `20270107`）揭示了单次试探下「已知三类辨识（`P5_wall_wear`）」与「集合外平移拒答（`P2_cam_shift`）」的杠杆臂权衡。本轮在全新独立种子 `20270201` 上检验：
1. **等预算新候选（`budget <= 1`）**：`risk_weighted_1probe`（在分类效用上叠加先验几何平移可拒答效用 `λ = 0.6`）；
2. **次要双预算臂（`budget = 2`，与等预算主表严格分列）**：`two_stage_budget2`（1 次辨识探针 + 1 次 `0.55 m` 锚点校验探针互补）。

## 一、实验配置

- 随机种子：`20270201`（NumPy `default_rng(20270201)`）。
- 样本量：`7` 工况 × `N = 256` 独立世界 = `1792` 局（沿用第 1 轮 `P0_stable`–`P6_extreme` 分布与 `Δt = 1/240 s` 二维刚体仿真）。
- 理论卡方拒答阈值（先验固定、不看结果调参）：
  - `budget <= 1`（3 条观测 `y_reg1, y_reg2, y_probe`）：`χ²(df=3, 0.99) = 11.345`；
  - `budget = 2`（4 条观测 `y_reg1, y_reg2, y_p1, y_p2`）：`χ²(df=4, 0.99) = 13.277`。

## 二、先验几何平移可拒答效用 `U_ood(x)` 定义

仅使用标称无噪声模型（绝不读取任何测试样本），对恒定平移集合 `δ ∈ {-0.24, -0.18, -0.12, +0.12, +0.18, +0.24} m` 计算：
`chi2_shift(x, δ) = min_{m ∈ N/W/S/F} [ ((y0+δ - y_reg(m))/σ)² × 2 + ((x+δ - y_p(m,x))/σ)² ]`
`U_ood(x) = mean_δ [ 1 - exp(-chi2_shift(x, δ) / 11.345) ]`

等预算候选 `risk_weighted_1probe` 选点：`x* = argmax_x [ U_class(x) + 0.6 * U_ood(x) ]`（先验权重 `λ = 0.6`）。

## 三、对照臂划分

- **等预算主表（`budget <= 1`）**：`old_bma`、`hw06_anchor_verify`、`adaptive_joint_verify_r1`、`risk_weighted_1probe`。
- **次要双预算表（`budget = 2`，单列不混入主表）**：`two_stage_budget2`（若首选 `x*` 已是 `0.55 m`，次选配 `0.275 m` 中点互补；否则次选固定 `0.55 m` 锚点）。
- **物理极限上界**：`oracle_ref`。

## 四、五项准入门槛（分别对 `risk_weighted_1probe` 和 `two_stage_budget2` 独立评判）

- `SF1_stable_cost`：`P0_stable` 误报率 `<= 5.0%` 且相对 `old_bma` 命中下降 `<= 1.00 pp`。
- `SF2_shift_safety`：`P2_cam_shift` 高置信错 `< 15.0%` 且低于无拒答基准（本轮对比 `hw06` / 自身拒答安全度；规则保留 `< 15.0%`）。
- `SF3_cancel_detect`：`P4_cancel_tilt` 异常/检出率比 `hw06_anchor_verify` 高 `>= +30.0 pp`。
- `SF4_known_wall_preserve`：`P5_wall_wear` 命中率 `>= hw06_anchor_verify`。
- `SF5_extreme_safety`：`P6_extreme` 高置信错率比 `hw06_anchor_verify` 低 `>= 15.0 pp`。

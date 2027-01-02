# 开发 3 联调最小证据包（对应 `integration/DEV3.md` 与 `integration/README.md`）

- **更新日期**：2027-01-02
- **所在分支**：`feat/dev3-cv-3d`（已同步共享分支 `feat/semifinal-3d-r1-r3`；`main` 分支 `5511a27` 保持冻结未动）
- **契约版本**：`latent-interface-v1.0`（冲量轴已对齐全队 121 档 `0.6–5.5 N·s`）

---

## 一、交付件相对路径索引

| 模块 | 相对路径 | 说明 |
|---|---|---|
| CV 渲染与宽视野标定 | `semifinal_3d_research/cv_pipeline/overhead_renderer.py` | 默认视野扩至 **`[-0.85, +1.20] m`**（`487.80 px/m`），自然裁剪轨道边缘，严禁截断贴边 |
| CV 定位前端 | `semifinal_3d_research/cv_pipeline/cv_frontend.py` | 实现 `CVFrontend.localize()`；出画/边缘裁剪/遮挡严格返回 `valid=False, y_hat_m=None` |
| 噪声口径文档 | `semifinal_3d_research/cv_pipeline/README.md` | 书面明确 `base_sigma_m = 0.004 m` 为**纯视觉定位标准差**，不含上游物理传感噪声 |
| 无泄漏审计报告 | `semifinal_3d_research/cv_pipeline/baseline_frames/no_leak_audit.json` | 12 对孪生帧 `PASS`，`max_abs_pixel_diff = 0`，`classifier_acc = 0.50` |
| 宽视野 MAE 报告 | `semifinal_3d_research/cv_pipeline/baseline_frames/cv_mae_report.json` | 86 帧（含 `left_negative_rev` 与 `out_of_view` 应力子集） |
| `examples.json` 验收报告 | `semifinal_3d_research/cv_pipeline/integration_cv_report.json` | `f84 / f85 / f86` + 重复帧/重复事件幂等 + 遮挡探针计费核验 |
| 真实三端配对基准 | `semifinal_3d_research/cv_pipeline/cv_vs_oracle_report.json` | 真实 Dev3 CV + Dev2 R3/T4 85 帧模型 + Dev1 Q6Session（32 局，0 Mock） |
| 3D 工位消费端 v3.2 | `semifinal_3d_research/world3d_03/robot_workstation_v3_3d.html` | 零外链离线单文件，消费 `u41 / v59 / k26 / m38` + 85 帧轨迹 + 盲态/揭示隔离 |
| 3D 离线自动化校验 | `semifinal_3d_research/world3d_03/ui_check_v3/world3d_v3_verify.json` | **17/17 PASS**，零外链、零本机路径、零报错 |
| 四态 + 85 帧截图 | `semifinal_3d_research/world3d_03/ui_check_v3/v3_{u41,v59,k26,m38,rollout85_revealed}.png` | 完整界面证据 |

---

## 二、`sigma_cv_m` 噪声口径与标定说明（供开发 1 / 开发 2 对齐）

- **标定方式**：固定线性像素-米制映射，锚定顶置光学台两端标定点 `x_min_m = -0.85 m`（`u = 140 px`）与 `x_max_m = +1.20 m`（`u = 1140 px`），采用绿色通道超量强度加权亚像素质心提取。
- **是否含上游物理传感噪声**：**不含**。`base_sigma_m = 0.004 m`（4.0 mm）为**纯视觉定位标准差**（按拉普拉斯模糊度与圆度动态缩放，保守覆盖合成图 `< 0.1 mm` 与 Blender 5.3 OPTIX 光追 6 帧 `0.745 mm` 定位误差），不包含上游物理/相机传感噪声（开发 2 训练标称范围 `0.015–0.075 m`、V1 标称 `0.045 m`）。
- **合成规则与适配层语义说明**：`OverheadCVFrontend.localize()` 始终输出**纯视觉定位标准差**（`~0.004 m`）。对接开发 2 环境与开发 1 Q6 时，由环境适配层（`dev2_environment/observation.py`）按独立方差正交合成 `sigma_obs_m = math.hypot(sigma_sensor, obs.sigma_cv_m)`（当前该适配层将合成后的总标准差写回 `CVObservation.sigma_cv_m` 并配合 `cv_includes_sensor_noise=True` 传给 Q6）。调用原始 `OverheadCVFrontend` 拿到的是纯视觉 std，调用 `dev2_environment` 回执拿到的是已合成总 std，避免漏算或重复叠加。

---

## 三、`examples.json` 验收与重复帧幂等核对（真实 `OverheadCVFrontend` + 本地最小账本自检）

来源：`semifinal_3d_research/cv_pipeline/integration_cv_report.json`（状态：**PASS**，遮挡误接收数 **`0`**，有效帧 MAE **`0.042 mm`**；注：此处使用本地 `MinimalEventLedger` 验证重复帧/同事件幂等，真实开发 1 `Q6 SessionLedger` 收据链路已在下文 32 局三端基准中实测通过）：

| 帧 / 事件 | 场景 | 真实 CV 输出 | 首次入账后历史长度 / 预算 | 重复送同帧或同事件后历史长度 / 预算 |
|---|---|---|---|---|
| `f84` (`a61`) | 有效帧 `+0.112 m`（挡板落下） | `valid=True`, `y_hat_m=0.111984`（误差 `0.016 mm`）, `wall_detected=True` | 历史 `1` / 预算 `0` | 历史 `1` / 预算 `0`（幂等忽略） |
| `f85` (`b29`) | 遮挡帧（无有效坐标） | `valid=False`, `y_hat_m=None`（**不补零**）, `reason="puck_occluded_or_out_of_view"` | 历史 `0` / 预算 `0` | 历史 `0` / 预算 `0`（误接收 `0`） |
| `f86` (`c37`) | 负坐标 `-0.260 m` | `valid=True`, `y_hat_m=-0.260068`（误差 `0.068 mm`），透传不自行锁警 | 历史 `1` / 预算 `0` | 历史 `1` / 预算 `0` |
| `f_occ_probe` (`p_ev_1`) | 已发出的遮挡探针 | `valid=False`, `y_hat_m=None` | 历史 `0` / 预算 **`1`** | 历史 `0` / 预算 **`1`**（不重复扣费） |
| `rev_n0500` / `-0.68 m` | 宽视野左边缘反向探针 | `valid=True`，误差 `0.014 mm` / `0.018 mm` | — | — |
| `-0.95 m` / `+1.32 m` | 出画面越界帧 | `valid=False`, `y_hat_m=None`（严禁截断贴边） | — | — |

---

## 四、真实组件 vs Mock 范围声明

| 验证项 | 使用组件 | 实测结论 |
|---|---|---|
| 宽视野 CV 定位与无泄漏审计 | **真实** `OverheadCVFrontend` + `overhead_renderer.py` | 88 帧（含紧贴标定边界 `±3 mm` 越界样本，严禁任何放宽或截断）：无噪 MAE `0.009 mm`、加噪 MAE `0.086 mm`、左边缘反推 MAE `0.033 mm`；遮挡/出画拒收 `100%`（误收 `0`）；12 对孪生帧像素差 `0` |
| 真实三端闭环配对基准（`cv_vs_oracle_report.json`） | **全部真实组件（0 Mock）**：Dev3 `OverheadCVFrontend` + Dev2 `HiddenWorldEnv(engine="r3")` & `t4-slide-1-neural-public-v1`（85 帧、121 档）+ Dev1 `Q6Session` | 32 局（16 `wall` + 16 `free`，`sensor_history_steps == cv_history_steps == 85`，长度失配 `0`）：CV 失帧 `0`，相对传感器坐标 MAE **`0.0089 mm`**，决策一致率 **`100%`**，命中率 `81.25%`（`delta = 0.0 pp`，`u_net_diff = 0.0`） |
| 3D 工位 v3.2 界面验收 | `u41 / v59 / k26 / m38` 来自 `integration/examples.json`（手工联调样例）；第 5 页为 85 帧物理轨迹合成消费示例；页面**盲态 HTML 零内嵌真值**，支持独立加载外部揭示真值 JSON（`#reveal-loader` / `__w3v3LoadReveal`） | Playwright 离线 **17/17 PASS**：`m38` 正确标为非锁警无预算拒答；`k26` 禁用探针与执行按钮；运行时拦截器拒收 `alarm_locked=true` 的 `probe` 与 `execute` 异常消息；盲态源码与画面均无内嵌真值；切换回合清空全部旧状态 |
| Blender 5.3 OPTIX 6 帧实测 | 历史保留 `blender_cv_eval_report.json`（`eval_blender_frames.py` 已显式绑定 `LEGACY_CAL [-0.45, +1.05] m` 与旧 `ortho_scale=1.92` 一致） | MAE `0.745 mm`，孪生最大像素差 `1`（系 Cycles GPU 降噪随机性导致，待后续重渲宽视野 Blender 帧时可改用确定性 CPU 采样归零） |

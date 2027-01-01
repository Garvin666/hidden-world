# HIDDEN WORLD · 隐界｜3D 联动与半决赛 R1–R3 研发分支

> 本目录基于 `feat/semifinal-3d-r1-r3`，开发 2 的联调版本在 `shawn's-branch`。`main` 保留初赛 v0.2.1 的冻结证据。

## 开发 1、2、3 联调入口

**[交互环境与独立判分](dev2_environment/README.md)** 已提供 `start_episode()`、`execute_probe(episode_token, event_id, probe_action)` 和 `execute_and_score(episode_token, final_action)`。本目录下用 `python -B -m dev2_environment.demo` 检查一局。只需 NumPy。首次跨分支接入请保留整套依赖，单独复制 `dev2_environment` 会缺少物理引擎和任务定义。

- **开发 1 · 决策和记账**　先跑 [Q6Session 联调](dev2_environment/README.md#开发-1-接入-q6)。接入自己的选动作逻辑后，确认同一试探重试只扣一次，终局真值不会进入历史。
- **开发 3 · 观测和展示**　先跑 [CV 与轨迹核对](dev2_environment/README.md#开发-3-接入-cv-和轨迹)。遮挡不补零，终局揭示后才叠加物理轨迹。

**开发 2 的 T4 轨迹模型**已附带[自训权重](dev2_transfer/kit/world_model_weights.npz)、[公开输入的预测结果](dev2_transfer/kit/sample.json)和[离线演示](dev2_transfer/kit/trajectory.html)。请先看[联调说明](dev2_transfer/HANDOFF.md)。在本目录运行 `python -B -m dev2_transfer.team` 即可检查两个模型和三种视觉输入。仅需 NumPy 和 SciPy。开发 1 的 Q6 分支可另用[三方法联调检查](dev2_transfer/q6_smoke.py)验证已有包装器。

[跨引擎实验与复演说明](dev2_transfer/README.md) · [冻结 V1 模型](dev2_model/README.md) · [独立计分格式](dev2_model/SCORING.md)

[联调与验收卡](integration/README.md) · [开发 2 预测和独立计分](integration/DEV2.md) · [开发 3 视觉与三维交互](integration/DEV3.md)

也可以使用[公开格式样例](integration/examples.json)检查接口，或用[独立评分的人工记录](integration/scoring_only.json)核对计分。上述环境联调使用在线物理仿真和示例策略，正式策略和盲测结果另行验收。

## 开发 3 的 CV 与三维工位 v3

[视觉管线](cv_pipeline/README.md) · [定位接口](cv_pipeline/cv_frontend.py) · [三维工位 v3](world3d_03/robot_workstation_v3_3d.html) · [界面检查记录](world3d_03/ui_check_v3/world3d_v3_verify.json)

下载分支后在浏览器打开工位 HTML。该版展示预设决策，界面检查记录来自开发 3。真实策略接入、时序同步和独立复验另行验收。视觉管线的基准帧需要在本地生成，依赖 NumPy 与 OpenCV。基准标签只用于离线评估，禁止输入推理端。旧版工位与冻结结果保留在下表所列目录。

## 目录导航

| 路径 | 内容 |
|---|---|
| [contracts/INTERFACE_V1.md](contracts/INTERFACE_V1.md) · `contracts/` | **开发 2 / 开发 3 并行对接入口**：`latent-interface-v1.0` 零依赖插件契约、三端 Mock 桩与 9 项单测 |
| [团队项目总览与分工.md](团队项目总览与分工.md) | 独立可分享版项目总览、满配档 `3` 开发 + `2` 路演分工手册与 `1/3` 晚硬闸门 |
| [三维联动试验报告.md](三维联动试验报告.md) · `exp3d_01/` | 离线 3D 双轨联动副本（`index_3d.html`）、Blender 同步误差校验与双轨 60fps 视频（`twin_verify_60fps.mp4`） |
| [三维机械臂工位与多因素压力报告.md](三维机械臂工位与多因素压力报告.md) · `world3d_02/robot_workstation_3d.html` | 5 关节机械臂推件工位、`Δt = 1/240 s` 六类实时环境扰动压力台与静态渲染图 |
| [半决赛多因素基准与机械臂视频报告.md](半决赛多因素基准与机械臂视频报告.md) · `world3d_02/semifinal_bench/` | **R1**（种子 `20270107`，`1792` 局）预登记协议、基准脚本、结果 JSON 与 24fps 机械臂演示视频 |
| [半决赛二轮基准与60帧视频报告.md](半决赛二轮基准与60帧视频报告.md) · `world3d_02/semifinal_bench_r2/` | **R2**（种子 `20270201`，`1792` 局）先验风险加权选点与双预算单列对照、HD 60fps 机械臂视频 |
| [半决赛三轮倾角非对称模型报告.md](半决赛三轮倾角非对称模型报告.md) · `world3d_02/semifinal_bench_r3/` | **R3**（种子 `20270301`，`2048` 局）显式倾角/非对称反弹族 `T(μ, θ)`、离线 3D 页（`robot_workstation_r3_3d.html`）与 60fps 倾角探针视频（`tilt_asym_probe_60fps.mp4`） |
| `video_60fps/LATENT-中文演示-60fps.mp4` | 中文演示视频 60fps 转封装副本（不改动 `main` 分支及原 25fps 交付件） |
| `minimal_validation/hw07_pilot/` | **HW-07** 最小试点（`pilot_protocol.md`、`pilot.py`、`pilot.json`、`HW07探索结果.md`）与 RC1 接入评审门禁（`check_hw07_gate.py`、`hw07_gate_decision.json`、`新算法接入评审_HW07.md`） |
| `minimal_validation/hw08_preview/` | **HW-08** 离线研究预览包（`index.html`、`preview.png`、`SHA256SUMS.txt`、`使用说明.md`；不替换 RC1） |
| `minimal_validation/hw08_experiment/` | **HW-08** 实验源码、单测、视图、判定/验收报告与评估汇总（排除 `30.5 MB` 的原始 `episodes.jsonl` 日志；副本中 `验收.md` 与 `view/check_ui.py` 本机路径已脱敏） |
| `minimal_validation/hw08_independent_audit/` | **HW-08** 独立验收报告、[三维复核对照.html](minimal_validation/hw08_independent_audit/三维复核对照.html)、关键样本图与复核脚本（按报告要求排除禁止外发的 `original/`、`corrected/`、`tmp/` 与 `.log` 文件） |

## 阶段性实测摘要（诚实呈报）

- **R1（种子 `20270107`，`7×256 = 1792` 局，`budget ≤ 1`）**：`3/5` 门槛通过（`SF1`/`SF4`/`SF5`）；`P5_wall_wear` `+35.15 pp`、`P6_extreme` 高置信错 `-16.02 pp`；揭示 `x=0` 平移与缩放的杠杆臂冲突。
- **R2（种子 `20270201`，`7×256 = 1792` 局）**：等预算 `risk_weighted_1probe`（`1/5`）将 `P2` 高置信错从 `42.6%→28.5%`；次要双预算 `two_stage_budget2`（单列，`2/5`）`P5` 达 `85.9%`、`P6` 拒答 `81.2%`，但暴露 `P4` 抵消工况高置信错 `42.2%`。
- **R3（种子 `20270301`，`8×256 = 2048` 局）**：显式加入 `T(μ, θ)`（`7×10 = 70` 网格，`|θ| ≥ 1.2°`）与无墙直推迁移组 `P7_tilt_transfer`；`1P` 与 `B2`（单列）均为 **`3/6`**（`SF1`/`SF4`/`SF5` 过，`P5` `77.3%/87.1%`、`P6` 高置信错 `6.6%/5.1%`、`P7` 高置信错压至 `0.4%`）；根因查明为 `-0.275 m` 反向短探针与强摩擦 `F(μ=0.40)` 仅差 `0.016 m (0.36 σ)` 且 `T` 流形拉低了 `+0.55 m` 的先验 `U_ood`，同时 `S/T` 吸收部分 `P2` 平移。

## 省略项与复现说明

- 本分支未收录体积较大的 `.blend` / `.blend1` 工程二进制、原始逐帧 PNG 渲染序列（仅保留 R3 报告引用的 `frame_0060.png`、`frame_0165.png` 两张关键帧）、`HW08_01/results/evaluate/episodes.jsonl`（约 `30.5 MB`），以及独立验收报告明确禁止外发的 `original/`、`corrected/`、`tmp/` 和 `.log` 文件；三维资源均可通过附带的 Blender Python 脚本（Blender 5.2+）重新生成。
- 内部换机演练、便携应急包、操作手册与冻结源码副本未收录至本公开研究分支。
- `world3d_02/verify_world3d.py`、`world3d_02/verify_world3d_r3.py`、`minimal_validation/hw08_experiment/view/check_ui.py` 的本地路径校验正则以及 `minimal_validation/hw08_experiment/验收.md` 中的本机路径均已脱敏。
- 所有离线 HTML 页面均为零外链、零 WebGL 单文件，可直接双击打开。

# 隐界 · 开发 2 联调说明

需要实际执行试探、获取回执或独立判分时，请从[交互环境接入说明](../dev2_environment/README.md)开始。开发 1 使用 `Q6Session` 同步账本，开发 3 使用 `observation="cv"` 检查视觉输入。下文的 T4 三方法负责预测。

用 T4 接收已付费的有效观测，返回下一次试探的相机读数分布、执行终点和 85 帧轨迹，以及候选推力的命中概率。开发 1 负责选动作、锁警、去重和记账，开发 3 负责观测与绘制。沿用 `latent-interface-v1.0`，不改动已有策略。

## 先跑通一个回合

在仓库的 `semifinal_3d_research` 目录运行。单独拿到联调压缩包时，解压后从包含 `contracts` 和 `dev2_transfer` 的目录运行同一组命令。也可以先双击 [离线轨迹演示](kit/trajectory.html)，网页里的历史、动作和预测均已预计算。

```powershell
# 已有 NumPy、SciPy 可跳过安装。下面是 Python 3.11 的实测版本。
python -m pip install -r dev2_transfer/kit/requirements.txt
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
python -B -m dev2_transfer.team
python -B -m unittest -v dev2_transfer.test_team
```

预期看到两个模型的 `OK`、`CV history lengths [1, 0, 1]`，以及六项测试通过。运行 `python -B -m dev2_transfer.team --out sample-local.json` 可保存自己的结果，输出文件名须未被使用。验收只读取公开的手工样例，检查顺序、重复、拆批、直推、撞墙、改变观测、轨迹末帧和超出支持范围时的处理。无需 PyTorch、MuJoCo、OpenCV、网络或 GPU。

- [模型文件](kit/world_model_weights.npz) 包含 221,888 个自训神经参数与 512 个训练世界的参考表。入口会核验 SHA-256，缺少文件或版本不对时直接报错。不要把它复制进网页静态资源目录。
- [输出样例](kit/sample.json) 中的 `models[0]` 为神经版，`models[1]` 为显式似然版。两者的 `examples.wall` 和 `examples.free` 都包含 `trajectory`、`end` 和候选评分。其中 `impulse_ns` 对应展示轨迹，`selected_ns` 是 121 档估计值最高的推力，两者可能不同。
- [T4 的适用范围](TRAJECTORY_RESULTS.md) 只经仿真验证。输出中的分位数和逐帧标准差不能当作执行保证。T5 的 2 kHz 区间修正对求解步长敏感，未接到联调模型中。

## 给开发 1 的调用示例

```python
from contracts.interface_v1 import HistoryStep, TaskSpec, ProbeAction
from dev2_transfer.team import load_model
from dev2_transfer.adapter import OutsideSupport
from dev2_transfer.rollout_model import AXIS, J_PROBE

model = load_model(method="neural")
history = [HistoryStep(0, "regular", 3.3, .55, .112, .018)]
task = TaskSpec("q17", 1.05, .24, .46, .085, 1.4, .90)
probe = ProbeAction("rev_n0500", J_PROBE[1], -.50)
observation = model.predict_observation(history, probe)
try:
    scores = model.feasible_action_probs(history, task, AXIS)
    end, path = model.predict_task_outcome(history, task, 3.2)
except OutsideSupport as error:
    print(str(error))  # 保留原因，交回决策器
else:
    print(model.model_id, end.mean_m, path.times_s[-1], len(path.times_s), max(scores))
```

### 开发 1 的 Q6 接入

已用[开发 1 的 Q6 包装器](https://github.com/Garvin666/hidden-world/blob/92c2454a5c103976b75bc3c29c691dc5306e853c/semifinal_3d_research/dev1_core_algo/bridge/harness.py)和手工样例检查两种 T4 模型。使用 `ThreeMethodOnlyModel(load_model(method="neural"))` 调用上面的三个方法即可。包装器不暴露额外的 `inspect`。模型查找函数的搜索目录是 `dev2_transfer/kit`，匹配的文件名为 `world_model_weights.npz`。

**墙距需要从实际配置确认。** 该版 `SessionLedger.record_regular` 没有保存常规动作的墙距。若本局所有常规动作确实使用 0.55 m 墙距，可调用 `from dev2_transfer.team import from_ledger`，再取 `history = from_ledger(ledger.history, regular_wall_m=.55)`。此函数只创建预测用副本。墙距未知或不一致时请保留失败原因，不能用任务墙距代填。该账本已处理重复帧、试探费用和总测量误差，使用它时不要再调用下面的 `frame_to_step` 重复处理。

可选的[跨分支自检](q6_smoke.py)需要已有 Q6 的 `bridge/harness.py`、`common_r.py` 以及相应的 CV 依赖。示例假设已切换到包含开发 1 的 `dev1_core_algo` 和开发 2 的 `dev2_transfer` 的同一个 `semifinal_3d_research` 目录。分别存放时，将 `$dev1` 改为 Q6 的实际目录。在本分支运行时，先前已经打开的开发 1 仓库不受影响。

```powershell
$dev1 = (Resolve-Path -LiteralPath ./dev1_core_algo).Path
$before = $env:PYTHONPATH
try {
    $env:PYTHONPATH = $dev1
    python -B -m dev2_transfer.q6_smoke
} finally {
    $env:PYTHONPATH = $before
}
```

这个检查使用两条常规读数和两次不同的试探，覆盖正反顺序的候选、直推、撞墙、重复回执和丢帧计费。不会接触盲测数据或改写 Q6 计分记录。Q6 的 `bridge/dev2_integration.py` 仍固定引用开发 2 的 `820f26a`，验收解析法和旧 MLP。旧版 `dev2_model.check` 会拒绝非空轨迹，T4 应使用上面的新检查。原有解析测试和旧 MLP 的通用历史样例保持不变，不能直接作为 T4 输入。

| 输入 | 旧解析接口检查样例 | T4 联调样例 |
|---|---|---|
| 观测 | 空历史 | 至少 1 条 3.3 N·s、0.55 m 墙距的有效常规读数 |
| 执行质量与摩擦 | 1 kg、0.25 | 1.05 kg、0.24 |
| 候选推力 | 含 0.2、0.5 N·s | `AXIS` 的 121 档均在 0.6 至 5.5 N·s |
| 试探 | 1 N·s、标称 0.4 m | 例如 `J_PROBE[1]`、标称 −0.50 m |

旧样例不能原样替换到 T4。输入不匹配会抛出 `ValueError`，超出目标支持范围会抛出其子类 `OutsideSupport`。分别记录原因，不能偷偷修改物体参数、补假读数或切换模型来完成原有评测。

## 给开发 3 的视觉输入和轨迹

开发 1 按实际动作事件去重后，用一次最终定位结果建立一条历史。下面的遮挡样例返回 `None`，不会产生 0 米伪读数。有效帧请把已经确认的总测量标准差传给 `sigma_obs_m`。只有确定定位误差已经包括全部测量噪声时，才能直接使用 `sigma_cv_m`。

```python
from contracts.interface_v1 import FrameMeta, CVObservation
from dev2_transfer.team import frame_to_step

frame = FrameMeta("f85", "regular", 1.0)
obs = CVObservation("f85", None, .018, False, confidence=0., reason="occluded")
step = frame_to_step(frame, obs, step_idx=0, phase="regular", impulse_ns=3.3,
                     wall_m=.55, sigma_obs_m=None)
assert step is None
```

页面用 `trajectory.times_s` 对齐 `x_mean_m` 和 `x_std_m`。最后一个时间点为 1.40 秒。先画预测，只有揭示后才可叠加实测轨迹。轨迹属于物理坐标，不能直接当作相机读数画在像素平面。

## 如需继续使用冻结的 V1 TabICLv2

本节仅供旧模型复演。T4 的 `world_model_weights.npz` 无法替代旧版两份权重。旧版仍按开发 2 的 `820f26a` 规则把它们保存在仓库外。按[固定版本](https://huggingface.co/jingang/TabICL/tree/4dcd344ece2c00be9e831fdd35bed57b5ad83e19)下载，文件名和 SHA-256 如下。

| 文件 | SHA-256 |
|---|---|
| [tabicl-classifier-v2-20260212.ckpt](https://huggingface.co/jingang/TabICL/resolve/4dcd344ece2c00be9e831fdd35bed57b5ad83e19/tabicl-classifier-v2-20260212.ckpt) | `bdc7dbd5e4ff21f8f0456fcf90c6b7cdf72dbea960f2d05b19bec19f9b3d4ed0` |
| [tabicl-regressor-v2-20260212.ckpt](https://huggingface.co/jingang/TabICL/resolve/4dcd344ece2c00be9e831fdd35bed57b5ad83e19/tabicl-regressor-v2-20260212.ckpt) | `0db9cb538f114e79026bf08f45f41ad8dd7ad2de2aaca9a5ca8cd3bd9748ae7a` |

使用完整仓库和 `dev2_model` 环境，在 `semifinal_3d_research` 运行下面的命令。示例把 `dev2-weights` 和仓库放在同一级。开发 1 的 Q6 代码检查 `R_DIR.parents[1] / "dev2-weights"` 是否存在。若检查位置落在仓库内，建议把开发 1 的本机加载路径指向外部目录并按实际路径校验，避免提交权重。仅检查目录存在无法证明文件可用。单独的 T4 联调包不含 V1 源码和两份第三方权重。

```powershell
python -B -c "from dev2_model.model import weights_path; print([weights_path('../../dev2-weights', k).name for k in ('classifier','regressor')])"
```

## 模型选择与边界

用 `method="likelihood"` 可改为直接按每个观测的误差计算训练候选的权重。一次回合只选择一个版本并记录 `model.model_id`，接口不会替换后端。若两条常规读数的测量标准差不同，优先测试显式似然版。神经版用两者平均值，`inspect` 会标记该限制。

## 输入与输出约定

- 历史按时间递增。需要一至两次有效常规读数，常规冲量 3.3 N·s、墙距 0.55 m。允许零至两次不同的无墙试探，标称位置 0、−0.50、+0.35、+0.55、+0.75 m。标称零位也是实际交互。无效帧不补 0，已发出的动作仍须在策略日志收费。重复帧按事件号去重。
- `HistoryStep.y_obs_m` 和 `TaskSpec.goal_cam_m` 属于相机坐标。测量误差必须为正，网络训练时标称范围为 0.015 至 0.075 m。新试探输出也在相机坐标，包含一次新读数的测量噪声和训练时的异常点分布。不要重复加一次同源噪声。
- 执行物体质量 1.05 kg、摩擦系数 0.24、截止时间 1.40 秒，任务墙 0.90 m 或 `None`。物理目标先验为 0.46 或 0.60 m 上下 0.08 m，容差分别 0.085 与 0.060 m。任务冲量范围为 0.60 至 5.50 N·s。正式候选用 `AXIS`，顺序和重复项都会保留。评分概率是碰墙且在目标内的联合概率。无墙只检查位置。
- `predict_task_outcome` 返回物理坐标的 `PredictionDist` 和 `RolloutResult`。后者每秒 60 帧，含 0 和 1.40 秒。内部以 240 Hz 近似推进每条轨迹。显示平均位置与逐时刻标准差，用末帧分位数画终点范围。下降的均值并不说明每颗球在同一时刻反弹。
- `inspect` 是开发 2 的附加诊断，未更改 v1 数据类。若目标在训练参考库完全没有支持，`goal_supported=False`，对该任务的两个执行预测方法都会抛出 `OutsideSupport`。保留原因并交给决策器。有效参考世界数为权重平方和的倒数，只表示权重集中程度。即使通过输入检查，也不能据此视为可以放行。
- 输出不包含实际物理目标、真实落点、工况、测试世界号和命中真值。带 `reliability.npz` 的 T3 校准只适用于冻结 V1，不可接到 T4。

## 需要双方对接的内容

**开发 1** 负责将原策略的解析模型专用调用适配为公共方法或独立保留，记录最终实际使用的决策后端。请保留每次动作前的锁警、交集、剩余预算、试探回执、终局决策与最高可行概率。正式判分另交匿名同世界映射、物理目标、误差容限、1.40 秒落点和任务挡板接触证据。测试真值不送入预测端。

**开发 3** 可直接消费 85 帧预测，单独叠加揭示后的执行轨迹。反向试探请先检查左侧可视范围。合成图中可先试标定范围 −0.85 至 +1.20 m，同时复查像素分辨率与检测误差。画面外或部分遮挡需返回无效及原因，不能把坐标截到边界。

此包仅用于接口和画面验证。固定回放、旧评分、轨迹精度和完整 R4 决策验收分别记录。

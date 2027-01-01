# 隐界 · 交互式仿真与独立判分

从仓库的 `semifinal_3d_research` 或联调包解压根目录运行。环境按收到的动作逐次进行物理计算。它不会读取模型权重或预先生成的答案。最短路径只需 Python 和 NumPy。

```powershell
python -B -m dev2_environment.demo
```

## 一局怎么接

```python
from dev2_environment import start_episode, execute_probe, execute_and_score, release_episode

ep = start_episode()                    # 默认 R3、sensor、有墙、2 次预算
token = ep.episode_token
history = [r.history_step for r in ep.initial_observations if r.observation.valid]
action = ep.probe_menu[1]               # 示例选反推，正式接入由决策器选
r = execute_probe(token, "p1", action)
if not r.duplicate and r.history_step is not None:
    history.append(r.history_step)
result = execute_and_score(token, ep.candidate_impulses_ns[64])
print(result.hit, result.x_end_m, result.net_utility)
release_episode(token)
```

需要独立实例、无墙任务或真实 CV 代码时用下列形式。模块级函数绑定同一个默认实例，令牌只在创建它的实例内有效。

```python
from dev2_environment import HiddenWorldEnv

env = HiddenWorldEnv(engine="mujoco", observation="cv", budget=2, strict_axis=True)
ep = env.start_episode(kind="free")
token = ep.episode_token
receipt = env.execute_probe(token, "p1", ep.probe_menu[0])
# 示例演示触发安全警报后的拒答，保留静止校准的成本。
env.lock_episode(token)
result = env.end_episode(token, reason="alarm_locked")
assert not result.executed and result.net_utility == -0.05
env.release_episode(token)
```

| 调用 | 约定 |
|---|---|
| `start_episode(kind="wall")` | 返回不可变的开局快照，含令牌、公开 TaskSpec、两条常规回执、五项 ProbeAction 菜单、121 档候选冲量和初始预算。两次常规动作均为 3.3 N·s、墙距 0.55 m，不消耗试探。支持 `free`。 |
| `execute_probe(episode_token, event_id, probe_action)` | 同一局内使用新的非空字符串作为事件编号，避开 `regular-0` 和 `regular-1`。直接传菜单元素。返回 Receipt，含帧、CVObservation、动作、剩余预算和重复标记。重复回执保留原动作发生时的预算快照。 |
| `execute_and_score(episode_token, final_action, *, max_feas_prob=None)` | 传最终冲量标量，单位 N·s。返回 Result，含实际终点、物理目标、绝对误差、容差、碰墙证据、是否命中、已用试探、净效用。提供决策时的最大可行概率才计算高置信错。 |
| `lock_episode(episode_token)` | 开发 1 在触发锁警后传递锁定信号。锁定后只接受拒答。 |
| `end_episode(episode_token, reason="abstain")` | 主动拒答，保留已用预算，不产生虚假终点。 |
| `export_episode(episode_token, path)` | 仅终局后由评估端导出到新文件。保留实际动作、失帧、锁警和评分证据，重复调用或拒绝的动作不重复计入。 |
| `release_episode(episode_token)` | 关闭后释放内存和重试缓存。需要复核时先导出。 |

### 探索、噪声与重试

- 试探标称位移依次为 0、−0.50、+0.35、+0.55、+0.75 m，均无墙，截止 2.5 秒。T4 支持 0 到 2 次不同的试探。静止校准也消耗一次。预算为零仍允许执行或拒答。
- 一局内保持隐藏环境参数，逐次重置小球的运动状态。参考物体使用世界摩擦，终局执行物体使用 TaskSpec 的公开质量和基准摩擦。试探沿用 T2a 的随机数分配，每个顺序位置消耗一份扰动和相机误差。
- 进行中同一事件和动作只执行一次，重试返回 `duplicate=True`。同编号换动作、换编号重复探针、超预算、锁警后执行、跨实例错用令牌等会抛出 ValueError。已终结时仅相同终局请求可重放，概率也必须一致。导出和释放仍可用。
- 预算以环境接受的实际动作为准。CV 遮挡、丢帧、定位失败仍计费，`history_step` 为 None。多次收到同一回执时按事件去重。不要将无效观测补成 0。
- `sensor` 返回带相机偏移、比例、噪声的仿真读数。`cv` 先用同一个相机读数生成合成图像，再调用开发 3 的 OverheadCVFrontend。采用 −0.85 到 1.20 m 的宽视野，帧编号不含令牌。临时 PNG 处理后释放。可用 `occluded_steps=(2,)` 模拟第一张试探帧遮挡，前两张常规帧序号为 0 和 1。
- 回执中的 `observation.sigma_cv_m` 按 Q6 的“含上游噪声”模式给出。传感器采用固定的模型假设 0.045 m，CV 模式再按平方和开根号合并定位误差。接 Q6 必须设 `cv_includes_sensor_noise=True`。环境不会向模型透露每局隐藏的噪声参数。

### 判分边界

默认接受 [0.6, 5.5] N·s 的连续冲量，保留 3.2 等固定动作示例，`on_grid` 标明是否属于团队动作轴。**Q6 请用 strict_axis=True 并直接取候选数组元素**，避免手工截断。终局只打一球，扰动沿用 World.execute 的单次流，不对多个扰动取平均。可用 `seed=123` 在不同引擎或策略实例中按相同的开局次序配对。两次新开局即使同一实例也会创建新世界。

在 1.4 秒检查物理终点误差，落在容差内才可能命中。有墙任务还得实际碰墙。命中 +1，错执 −1，拒答 0，每次实际试探再扣 0.05。高置信错指提交的最大可行概率至少 0.80 且已执行未命中，不重复扣分。执行时省略概率则 `hc_err=None`。模型预测、相机目标和观测误差不会替代物理判分。

## 跨分支接入

**给在其他分支上工作的队友和 Agent**　从自己的仓库根目录运行以下 PowerShell 命令。它会把开发 2 的版本放进一个新的并列目录，保留当前分支和未提交改动。已在 `shawn's-branch` 或已解压联调包时跳过这段。目录名如已占用请另选空路径。

```powershell
$source = (Get-Location).Path
git fetch origin "refs/heads/shawn's-branch"
git worktree add --detach ../hidden-world-env FETCH_HEAD
Set-Location ../hidden-world-env/semifinal_3d_research
git rev-parse HEAD
python -B -m dev2_environment.demo
```

下面的命令均在包含 `dev2_environment` 和 `contracts` 的目录运行。回报结果时请附上开发 2 的提交号、运行命令、是否有跳过的测试，以及第一个失败步骤。无需附带私有评分文件。

### 开发 1 接入 Q6

完整依赖见 [requirements.txt](requirements.txt)，测试环境为 CPython 3.11。T4 另需 SciPy 和所附权重，CV 需 OpenCV，MuJoCo 后端需 MuJoCo。Q6 的原始账本模块本身也导入 OpenCV。包内 `dev1_core_algo` 仅含联调依赖。使用源码树时将下方路径改为开发 1 分支的实际目录。

```powershell
python -m pip install -r dev2_environment/requirements.txt
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
# 联调包自带账本。跨分支时，$source 指向上面保存的开发 1 仓库根目录。
$dev1 = if (Test-Path ./dev1_core_algo/bridge/harness.py) {
    "./dev1_core_algo"
} else {
    Join-Path $source "semifinal_3d_research/dev1_core_algo"
}
$env:PYTHONPATH = (Resolve-Path -LiteralPath $dev1).Path
python -B -m unittest discover -s dev2_environment/tests -t . -v
python -B -m dev2_environment.demo --engine r3 --kind free --t4
python -B -m dev2_environment.q6 --engine mujoco --observation cv --kind wall --seed 4
```

在开发 1 的 `92c2454` 账本上，以上 20 项测试应全部通过且无跳过。最后一条命令的预期输出含 `history 4 probes 2 executed True hit True utility 0.9`。这是固定种子的连通性检查。

[Q6Session](q6.py) 把环境接受的动作同步到开发 1 的 SessionLedger。不要再手动调用一次 issue_probe。账本只收到实际帧，历史从本局常规回执恢复 0.55 m 墙距。终局单独写入 record_score_output，不会进入 T4 历史。Q6Session 由单个调用方驱动。

[demo](demo.py) 固定按反推、正推检查接口。[Q6 示例](q6.py) 调用 T4 的三个公开方法，在最高预估命中率低于 0.80 且仍有预算时，选择未试过且预测读数标准差最大的探针，随后重新评分。执行时取首个最高分动作。锁警、没有有效常规观测或目标超支持范围时拒答。该示例仅验证联调。开发 1 的正式自主探索策略仍待接入。

### 开发 3 接入 CV 和轨迹

本段不依赖开发 1 的分支。安装上面的依赖后运行。当前环境内置的渲染和定位代码与开发 3 提交 `692df5e` 一致。若只核对图像和终局，可以直接用下面的命令。

```powershell
New-Item -ItemType Directory -Force private | Out-Null
python -B -m dev2_environment.demo --engine r3 --observation cv --seed 123 --archive private/cv-check.json
python -B -m dev2_environment.replay private/cv-check.json --trajectory private/cv-trace.json
python -B -m unittest -v dev2_environment.tests.test_replay.ReplayTest.test_occlusion
```

开发 3 的界面按 `receipt.event_id` 关联动作，按 `receipt.frame.frame_id` 匹配定位结果。显示观测时用 `receipt.observation.y_hat_m`，若 `valid=False` 则显示失帧。揭示后只提取轨迹的 `times_s` 和 `x_m` 给展示端。两列各 85 个值，最后一个时间点为 1.4 秒，末帧位置应与 `result.x_end_m` 一致。不要把相机位置和物理位置混用，也不要把完整归档传给页面。

### 仅评估端运行

```powershell
New-Item -ItemType Directory -Force private | Out-Null
python -B -m dev2_environment.q6 --seed 4 --archive private/episode.json
python -B -m dev2_environment.replay private/episode.json --trajectory private/trace.json
```

日志默认保存在宿主内存，文件导出由评估端显式调用，示例命令不会覆盖已有文件。[回放](replay.py) 重建该局世界，按顺序复跑每个实际动作，核对观测和终局，并独立复算命中、误差、高置信错和净效用。临时 CV 异常无法事后证明，回放保留缺帧并发出警告。拒答不生成轨迹。成功执行后可导出从 0 到 1.4 秒的 85 个物理位置，R3 每 4 个仿真步取一帧，MuJoCo 在 2 kHz 轨迹上插值。

若开发 1 已另存真实逐步决策日志，可用 `audit_policy(archive_path, log)` 或 `--policy-log` 传 [开发 2 计分说明](../dev2_model/SCORING.md) 中的单局对象，episode_id 与本局令牌相同。既有独立计分器只支持预算 1、2 和轴内执行。普通回放支持零预算与连续动作。演示程序不会补造交集、锁警或策略置信度。

**判分数据留在评估端。** 不把归档、物理轨迹、回合种子或宿主对象传给模型。公开 API 隔离了返回字段，同进程 Python 无法阻止任意代码读取私有属性。正式盲测仍须采用独立受控进程、隐藏种子和冻结的策略记录。这里使用合成相机与仿真物理，未涉及真机或正式盲测。

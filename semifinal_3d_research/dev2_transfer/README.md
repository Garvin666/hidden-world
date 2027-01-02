# 开发 2 · 跨引擎验证与主动试探

**联调从[这份说明](HANDOFF.md)开始。** [模型权重](kit/world_model_weights.npz)、[预测样例](kit/sample.json)、[离线演示](kit/trajectory.html)均随分支提供。在 `semifinal_3d_research` 下运行 `python -B -m dev2_transfer.team`，只需 [NumPy 和 SciPy](kit/requirements.txt)。完整实验环境另列在下方。

本目录与 `820f26a` 的 V1 并存。没有替换 `dev2_model`、团队 R3 模拟器、既有评分器、初赛演示或开发 1 的决策实现。本目录的案例和汇总来自开发 2 自建的可复演仿真。所有“实际”字样仅指仿真执行。团队正式测试回合、逐题评分真值和原始复核包均不在此分支。

- [T1 验证计划](PROTOCOL.md) 让冻结模型分别观察两个引擎，选择推力后在两个引擎独立判分。
- [T2 试探方案](PROBES.md) 和 [T2a 目标范围修正](PROBES-A.md) 用相同的参考库对比试探决策。该实验的额外仿真预算单列。
- [结果与限制](RESULTS.md) 说明哪些结论获得支持，哪些需要补测。
- [试探复验结果](PROBE_RESULTS.md) 对比同一参考库的十种策略与按题分配预算的收益。
- [等预算强对照](PRIORITY.md) 检查何时停止与选择试探方向各自的影响。[视觉复核](VISION.md) 还原反向试探丢帧。
- [T3 结果](T3_RESULTS.md) 对比更强的相机平移假设，并检查冻结 V1 的出手置信度。
- [T4、T5 结果](TRAJECTORY_RESULTS.md) 汇总轨迹误差、落点区间、加倍频率下的敏感性。[联调说明](HANDOFF.md) 介绍只含 T4 的轻量推理包。
- [后续复演步骤](REPLAY.md) 接续下面的 T1、T2 命令。完整复核包的根目录提供直接验算已有记录的步骤。

## 复演

在 `semifinal_3d_research` 下运行。使用 Python 3.11 和 [V1 规定的两份权重](../dev2_model/README.md)，两份外部权重存放在仓库外。依赖版本见 [requirements.txt](requirements.txt)。先创建独立 Python 虚拟环境，再用该环境的 Python 运行 `-m pip install -r dev2_transfer/requirements.txt`。无需系统级 MuJoCo、CUDA、显示器或网络推理。

下面的命令用新的空输出目录，所有 Python 命令均使用同一个虚拟环境。Windows 下从终端运行，进程池需要操作系统允许创建本地管道。工作量较大，包括冻结模型的 9,216 次神经选动作请求、每次请求的固定位置预测，以及多轮接触仿真。

```powershell
$py = (Get-Command python).Source
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$out = "../../replay-transfer"
New-Item -ItemType Directory -Path $out -ErrorAction Stop
& $py -B -m dev2_transfer.bench "$out/bench.json"
& $py -B -m dev2_transfer.cases "$out/T1-main"
& $py -B -m dev2_transfer.predict "$out/T1-main" --weights ../../dev2-weights
& $py -B -m dev2_transfer.execute "$out/T1-main"
& $py -B -m dev2_transfer.execute "$out/T1-main" --sensitivity
& $py -B -m dev2_transfer.metrics "$out/T1-main"
& $py -B -m dev2_transfer.audit "$out/T1-main"
& $py -B -m dev2_transfer.diagnostics "$out/T1-main"
& $py -B -m dev2_transfer.risk "$out/T1-main" "$out/T1-main" --mode residual
```

`predict` 也可分开运行 `--modes analytic smooth fixed`、`--modes residual` 和 `--modes direct`。每种方案每 16 个世界保存一个分片。中断时，保留完整分片，将上次未完成的 `.partial` 另存为 `.interrupted`，再以**相同配置**单独重跑未完成的方案。不要将未完成的文件直接改成正式后缀。已有完整结果不会被覆盖。

```powershell
& $py -B -m dev2_transfer.bank "$out/T2"
& $py -B -m dev2_transfer.probe_inputs "$out/T1-main" "$out/T2"
& $py -B -m dev2_transfer.probe_decisions "$out/T1-main" "$out/T2"
& $py -B -m dev2_transfer.probe_score "$out/T1-main" "$out/T2"
& $py -B -m dev2_transfer.matched "$out/T2"
& $py -B -m dev2_transfer.verify_probes "$out/T1-main" "$out/T2"
& $py -B -m dev2_transfer.risk "$out/T1-main" "$out/T2"
& $py -B -m dev2_transfer.holdout "$out"
& $py -B -m dev2_transfer.probe_score "$out/holdout-worlds" "$out/holdout"
& $py -B -m dev2_transfer.matched "$out/holdout"
& $py -B -m dev2_transfer.verify_probes "$out/holdout-worlds" "$out/holdout"
& $py -B -m dev2_transfer.risk "$out/holdout-worlds" "$out/holdout"
```

只有单球回放需要旧开发验证集 `dev2-run02`。没有这份记录时，可按 V1 的 `--seed 31013 --validation 61` 复演。旧样本文件摘要和引擎源码字节必须一致，跨平台注意 Git 行尾转换。

```powershell
& $py -B -m dev2_transfer.legacy ../../dev2-run02 "$out/legacy.json"
& $py -B -m dev2_transfer.report "$out" "$out/first.html" --first-only
& $py -B -m unittest discover -s contracts
& $py -B -m unittest discover -s dev2_model -t .
& $py -B -m unittest discover -s dev2_transfer -t .
```

## 为什么这个引擎能用于交叉验证

[engine.py](engine.py) 为每个世界创建 MuJoCo 模型。滑块只有 x、y、z 三个平移自由度，球形碰撞体提供单点接触，不能滚动。只在初始时刻写入冲量除以质量得到的速度。桌面摩擦、挡板、侧轨和端部都由 MuJoCo 接触求解器推进。挡板放在额定墙距加半径处，测量球心位置。触墙标记来自挡板与滑块的接触传感器，仅统计截止前已求解的接触。进入端部挡墙不算触碰任务挡板。判分使用截止帧状态，完全不按相机窗口判定。

MuJoCo 使用软接触，其刚度和阻尼参数不直接等于恢复系数。依照 [MuJoCo 的接触建模说明](https://mujoco.readthedocs.io/en/stable/modeling.html#restitution)，用无重力独立碰撞架拟合材料阻尼。入射速度 2.5 m/s，每个标称系数取 8 个撞击相位，随后更换质量、速度、相位和部分系数复验。两倍频率检查使用相同的材料参数，不重新拟合。没有根据测试命中率调参。3D 引擎在这里依旧是受约束的滑动任务。

两个引擎都用同样的质量、摩擦、坡度、风力与推力误差。MuJoCo 使用原生摩擦、柔性墙和侧轨，R3 使用步进、截断和瞬时反弹。MuJoCo 的任务墙只管法向，未模拟 R3 的切向速度乘 0.85。轨道端部为高阻尼软接触，和 R3 硬截断不等价。斜桌上的微小滑移、接触耗时和挡板压入量都会影响毫米级判断。当前工况都没有空间摩擦斑块，碰到这类输入会报错。

## 数据边界与核验

- `design.json` 记录世界参数摘要、版本和当时的代码摘要。`public.jsonl` 分开保存两套历史和相同相机任务。模型只接收当前档已付费的公开历史和任务对象。观测仍用 R3 的标量相机噪声模型，未接入渲染或真实 CV。
- T1 冻结分类头在 121 档上直接估计命中率，位置残差回归头用于独立的固定冲量位置预测。不要将选动作的差异单独归因于残差回归。两个分类头与估计器数量均沿用 V1。
- `trials.jsonl` 是只供判分端读取的物理落点与接触证据。相同世界、动作、重复编号跨策略共用实际扰动和一次执行。T1 额外交换两引擎选出的动作，区分“执行物理变了”和“观察后改了主意”。`double_hz.jsonl` 只复跑指定的三个主要策略，保持已选动作不变。
- [audit.py](audit.py) 不调用模型、物理引擎和主计分函数。它从随机流重新构造目标，检查分片、摘要、动作选择、世界覆盖、接触与重复次数，再比对两引擎共 26 行 × 6 个指标。它不复验引擎本身的真实性。单元测试中的六世界模拟夹具仅检验流程，不进入任何研究结果。
- T2a 的 `private.jsonl` 包含未选动作的潜在读数，只有环境读取，策略每次只能取得所选动作的一条读数。每题的所用动作、读数、预期净收益和停止原因可查 `choices.jsonl`。T2a 的所有策略共享同一参考库，其额外监督不属于冻结 V1。
- [留出实验](HOLDOUT.md) 在读取首批执行汇总前固定同一参考库与策略，用新种子生成另外 384 个世界。两批记录分别通过 [verify_probes.py](verify_probes.py) 从物理目标与原始试次复算。它检查每一笔已付费读数、预算和各策略结果，并用每个世界在抽样中出现的次数复算区间。
- [同平均开销](MATCHED.md) 在每次重采样时重算等额随机分配的期望命中率。首批和留出批分别报告，也保留直接比较原始预算的结果。
- [风险诊断](RISK.md) 单列事后回看的几种出手门槛，拒答视为未命中且保留试探费用。它不会改变主实验的强制执行口径。
- [diagnostics.py](diagnostics.py) 用另一种加权实现复核 T1 的配对区间。它额外回看仅靠八成置信度提前停止的简单策略，按历史顺序取第一个满足条件的动作，没有选择最优历史长度。该对照属于事后分析。
- 这里不读取 R4 真值，不对接拒答或机器人控制。试探开销只统计新增试探，不含两次固定常规读数。T2a 的停止条件依赖约定成本，不能称为最优停时或最低交互次数证明。

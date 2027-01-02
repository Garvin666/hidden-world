# 开发 2 · 前向世界模型与独立评测

基于半决赛 `49db50e` 的 [对接卡](../integration/DEV2.md)。[开发结果和反例](RESULTS.md) · [独立计分器与日志格式](SCORING.md)。当前只做固定历史预测与强制执行选择。开发 1 的探针策略、拒答和五个解析专用方法未接入，R4 正式评测待交付。

## 本地复演

在 `semifinal_3d_research` 下运行。首次安装用独立虚拟环境，已有环境可跳过前两步。权重放在 Git 仓库外。使用 [官方固定版本](https://huggingface.co/jingang/TabICL/tree/4dcd344ece2c00be9e831fdd35bed57b5ad83e19) 的 `tabicl-classifier-v2-20260212.ckpt` 和 `tabicl-regressor-v2-20260212.ckpt`。加载前核对 [SHA-256](model.py)，关闭自动下载，文件缺失或不匹配直接报错。

```powershell
python -m venv ../../.venv-dev2
../../.venv-dev2/Scripts/python.exe -m pip install -r dev2_model/requirements.txt
$py = "../../.venv-dev2/Scripts/python.exe"
& $py -B -m unittest discover -s dev2_model -t .
& $py -m dev2_model.scoring
& $py -u -m dev2_model.experiment --weights ../../dev2-weights --seed 31013 --validation 61 --out ../../replay-dev2
& $py -m dev2_model.compare ../../replay-dev2
```

每次指定新目录。仅跑解析和纯 MLP 可用 `--models analytic mlp`，无需权重，配对汇总命令要求四组齐全。每组结果含交接卡实测输出、各档分数、十分箱可靠性和耗时。`*-rows.json` 保留逐任务真值与 121 项概率，仅供离线判分。`manifest.json` 记录模拟器摘要和世界划分。开发数据可按种子重建。不可向前端分发这些日志或将其读回模型。

## 接入

```python
import torch
from dev2_model.context import make_model
from dev2_model.simulation import split_worlds
from dev2_model.check import check

torch.set_num_threads(4)
splits = split_worlds(seed=31013, validation=61)
model = make_model(splits, "residual", weights="../../dev2-weights")
print(check(model))  # integration/examples.json，仅调用公开字段
```

初始化一次后复用缓存。离线建表时才需要仿真器标签。实际请求只用 v1 的历史、探针、任务和候选冲量。记录 `model.model_id`、种子、示例数和权重摘要。无效帧由上游剔除并保留扣费日志，历史上限为两次常规读数和两次探针，零位读数用掩码与缺失区分。上游合并同一动作的重复帧。未用任务名、探针 ID、组别、种子或真实物理参数作为特征。

- `predict_observation(history, probe)` 返回相机读数分布，含一次测量噪声。支持交接卡五个无墙探针。历史用输入总标准差，新增仿真读数按 R3 生成。真实 CV 噪声迁移未验。
- `predict_task_outcome(history, task, impulse_ns)` 返回截止时刻物理横坐标分布和 `None`，无虚构轨迹。开发样本仅覆盖 1.40 s、1.05 kg、基准摩擦 0.24、墙距 0.90 m 或无墙。未验证其他设置。
- `feasible_action_probs(history, task, candidate_impulses_ns)` 还原原序和重复动作。有墙分类为未触墙、触墙未中、触墙命中，后两项相加得碰墙概率，最后一项即命中概率。无墙单独二分类，碰墙概率为零。分类与回归分别拟合，未强制完整分布一致。严禁用相机窗口直接判命中。

## 划分与对照

1. 用 R3 参数生成器和 240 Hz 有符号模拟器。先按独立随机流划分训练、验证、校准、预留测试，展开动作前对完整参数元组做跨集查重。P0 只有一种参数组合，仅在验证放一个。P1 至 P6 循环采样，P7 与 P4 共享物理世界。预留测试不参与拟合和指标计算，正式盲测另需开发 1 的未见世界。
2. 每个训练世界采一条探针记录和有墙、无墙各一条执行记录。随机取 0 至 2 个历史探针，20% 只保留一条常规读数。物理目标随机偏移 ±0.08 m 后转为相机目标。冲量一半全轴均匀，一半在预设区间均匀（有墙 2.6–4.2、无墙 1.2–2.1）。验证恢复固定目标，P4 额外评无墙。任务字段仍可能暗示工况，不能推断新物理泛化。
3. 解析基线按 R3 的正常、墙损、相机、摩擦、倾角五族等先验，用公开历史高斯似然更新网格权重，按假设反解物理目标、检查接触并求和。未建模全部复合扰动。它与开发 1 完整策略有区别。
4. 纯 MLP 用两层 64 单元，从头拟合，回归区间用独立校准集的经验误差分位数。冻结 TabICLv2 使用一个估计器、四张独立上下文表。直接版用原始公开特征。残差版加入解析特征，回归学习实测减解析均值，均值与 5%、95% 分位点加回基准，标准差取方差平方根。分类用解析概率等特征直接预测事件。比较的是整体方案，无法分离预训练、特征和残差标签各自的因果贡献。
5. 开发验证统一读两次常规观测，再按 −0.50、+0.75 m 固定顺序追加 0、1、2 探针。各档预测的下一探针分别为 −0.50、+0.75、0 m，仅用于预测检验，第三次不计入执行历史。冲量候选 0.6–5.5 等距 121 点，最大成功概率并列取小冲量，全部执行。每世界同一执行扰动。固定落点诊断用有墙 3.2、无墙 1.7 N·s，碰墙分数仅反映这两个点，另需接触边缘测试。探针按世界去重，命中率按任务平均。配对净效用按世界等权、工况内重采样 2,000 次。
6. 微调前先看新世界的高置信错误、选中动作 Brier、同覆盖净效用、延迟和稳定性。若冻结版存在可重复的系统误差，再用独立世界验证集比较微调版，不用默认随机行拆分。多峰诊断保留 TabDPT，离线微调备选 Mitra-v2，推理加速备选 TabM。均未引入依赖。

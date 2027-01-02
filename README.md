# HIDDEN WORLD · 隐界

**A World Model That Knows When to Question, Explore, and Act Reliably**

**一个知道何时质疑认知、主动设计实验，并只在可靠时才精准执行任务的世界模型**

**质疑 → 探索 → 停时 → 可靠执行与复验**

> HIDDEN WORLD 研究 AI 如何在有限交互下完成未知物理任务。AI 先判断哪些观测、知识或规律值得怀疑，再选择能改变决策的实验。若不同可信解释支持同一可靠动作，可以不做试探。若继续探索无益、执行风险仍然过高，就停止并拒绝执行。最终用独立任务检验预测和行动。以上是研究目标，已验证能力以各版本实验记录为准。

[团队定位与四问](semifinal_3d_research/团队项目总览与分工.md) · [半决赛研发入口](semifinal_3d_research/README.md)

## 初赛 v0.2.1 冻结演示

> **冻结范围说明**：以下为初赛 `v0.2.1` 冻结演示的使用、证据、版本与许可说明。根目录 `MANIFEST.json` 与 `SHA256SUMS.txt` 针对初赛冻结包（其中 `README.md` 是冻结时的包内原文）；本分支根首页作为项目导航页已更新，**不属于初赛冻结包，也不满足旧清单中 `README.md` 的摘要**。冻结原件可在修改前提交 [`e9f9fdf`](https://github.com/Garvin666/hidden-world/blob/e9f9fdf2a6e757e5dd8a07d6793eb8d57e081f4e/README.md) 查看；`main` 分支、`demo_v021/`、`MANIFEST.json`、`SHA256SUMS.txt`、历史提交、标签与初赛 ZIP 均保持原样。

**Team LATENT · Hackbridge × neXus 2027 大学生赛区 · Track 01 World Model AI**

### 30 秒开始（免安装、免联网）

1. 双击打开 **[demo_v021/index.html](demo_v021/index.html)**（现代浏览器，离线单文件，无需 Python 或服务器）。
2. 第三幕 →「① 机制演示」→ 点「配对 F：摩擦 μ=0.35」→ 1) 封存 → 2) 揭示同一自由观测 → 3) 读取下一次常规碰撞；再点「配对 B：相机平移」重复。两次封存预测与第一个自由读数相同，但 B 的下一次常规读数复验失败并暂停行动。
3. 第三幕 →「② 正式记录回放」查看冻结日志的六条案例（#512 #515 #519 #640 #143 #190）与双口径结果表。

### 版本与许可

- 版本 **0.2.1**；状态：**公开研究原型**（由本地零泄露验收版 v0.2.1 同步至 GitHub，用于 Hackbridge × neXus 2027 检查点 1 开工提交；尚未执行官方终版作品上传）。
- 许可：Team LATENT 原创研究原型；包内无第三方数据集、预训练权重或他人代码。对外使用/再分发以团队授权为准。
- 校验：`MANIFEST.json` 列出全部业务文件（路径/字节/SHA-256），`SHA256SUMS.txt` 为对应校验和；最终 ZIP 自身的 SHA-256 记录在包外 sidecar 文件，避免自引用。

### 证据边界（必读）

- 全部实验为**一维合成动力学**（虚拟推件工位），**不是实物实测**，未验证真实桌面器材、二维多体接触或像素端到端输入。
- 第一幕仅使用冻结的 HW-02 NumPy 权重（`results/nn01/`）做实时神经预测；第二、三幕为解析仿真/贝叶斯推断，未接入神经网络。
- 第三幕的「机制演示」只展示共同预测、独立复验、简化评分与暂停/修正，不冒充完整线上策略；正式结论只来自 `results/hw06_01/actions.jsonl` 的冻结日志与 `results/v021_01/audit.json` 的逐行导出。
- 冻结单次盲测（`budget=1`，768 序列）关键结果与负结果：
  - 质疑门通过：已知组全序列误报最高 4.69%（wall_change 6/128）；`ref_friction` 严格检出 **103/128**（旧口径 103/128），`fixed_probe` 摩擦组旧口径 22/128、严格 19/128、提前 3 条。
  - 摩擦组首 5 步失败率 49.22% → 21.09%（+28.13pp），但 **恢复门未通过**：唯一探针占用导致已知组总命中下降 6.87pp（超 1pp 限）；对 `fixed_probe` 与 `pre_expanded_bma` 的 95% 区间均跨 0，不能宣称普遍领先。
  - 相机平移反例：本方法严格检出并拒答 117/128（首窗 640 步：拒答 435、执行 205、命中 23，高置信错 176/195），误归因 0；预扩展 BMA 仍高置信错 516/555。本方法在已知挡板组曾发生 3 次错误归因为摩擦（#143 即一例），该代价如实保留。
- 双口径审计：261120 行 / 30 个方法×组单元 / 完整性违规 0；旧口径 705 字段对账不符 0、最大绝对差 0.0；严格检出 = 首个 `ood_event_now` 落在 `[tau, tau+5)`，旧口径 = 窗口内持续标志为真（会把提前触发带入窗口）。
- 本包**不含** 135 MB 的逐步日志 `results/hw06_01/actions.jsonl`（SHA-256 `9fb0a2b34860945c5517829d77504989b718299d3db646a3bda455363fedb21f`）：因此「打开页面、从包内输入重建页面、全量重跑审计」是三种不同能力——本包支持前两种；全量重算审计需在内部工作区对原始日志运行 `tools_v021/audit.py`。
- 内部记忆、交接书、旧交付包（v0.1/v0.2）、`demo_v02/`、虚拟环境与缓存不收录；历史研究裁决副本已脱敏（主机路径与跨项目引用替换为中性说明，原件未改）。

### 包内导航

| 路径 | 内容 |
|---|---|
| [demo_v021/index.html](demo_v021/index.html) | 单文件三幕离线实验台（v0.2.1） |
| [demo_v021/README.md](demo_v021/README.md) | 第三幕机制、配对预设、与 v0.2 差异、六条回放来源 |
| [tools_v021/build.py](tools_v021/build.py) | 从包内派生证据重建同一页面 |
| [tools_v021/check_ui.py](tools_v021/check_ui.py) | 离线浏览器断言（Playwright + Chromium，可选） |
| [tools_v021/audit.py](tools_v021/audit.py) | 双口径日志审计（全量复算需外部原始 actions.jsonl） |
| [results/v021_01/audit.json](results/v021_01/audit.json) | 双口径指标 + 六条案例逐行导出（重建输入） |
| [研究/HW06复核_v021_01.md](研究/HW06复核_v021_01.md) | 双口径独立复核报告 |
| [研究/HW06裁决_01.md](研究/HW06裁决_01.md) · [研究/HW05R裁决_02.md](研究/HW05R裁决_02.md) | 历史裁决（脱敏副本） |
| [results/hw06_01/metrics.json](results/hw06_01/metrics.json) 等 | HW-06 冻结摘要与回放 |
| `results/nn01/task{0,1}_probe{0,1}.npz` | HW-02 冻结权重（第一幕神经预测） |
| [results/hw05r_02/metrics.json](results/hw05r_02/metrics.json) · [results/hw05r_02/replay.json](results/hw05r_02/replay.json) | HW-05R 冻结指标与回放 |
| `hw06/` · `hw05/` · `hw05r/` · `hw04/` | 算法、协议与只读依赖源码 |
| [requirements.txt](requirements.txt) · [requirements-lock.txt](requirements-lock.txt) | 重建依赖与实测版本 |

### 重建与离线验收

在解压根目录执行（重建输出用新文件名，工具拒绝覆盖已有产物）：

```powershell
python -B -X utf8 tools_v021/build.py --out demo_v021/rebuilt.html
python -B -X utf8 tools_v021/check_ui.py --html demo_v021/index.html --offline
```

- 重建只读取包内文件（`results/v021_01/audit.json`、`results/hw06_01/` 摘要、`results/nn01/*.npz`、`results/twins01/summary.json`、`results/hw05r_02/`），不访问网络、不访问原工作区、不读取 `actions.jsonl`。
- 干净解包后重建的页面与包内原件字节一致；离线 UI 断言覆盖三幕交互、配对 F/B、封存作废、双击单预算、重置、同种子重放、六条回放、窄屏与零网络请求。
- 无 Playwright/Chromium 时页面仍可直接双击使用；自动化 UI 检查记为未验证。
- 开发/复建实测环境：Python 3.12.4 + NumPy 2.5.2（重建必需）；Playwright 1.61.0 + Chromium 149 仅用于可选 UI 检查。

### 材料存放约定

带视频与 PPT 的参赛材料单独存放于交付目录（与代码 ZIP 分开）；本 ZIP 只含可离线打开、可重建、可追溯的证据与代码。

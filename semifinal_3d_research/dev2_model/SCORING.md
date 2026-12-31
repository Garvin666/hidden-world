# 开发 2 独立计分

在 `semifinal_3d_research` 下运行，Python 3.10+ 标准库即可。此模块仅由评测端在决策冻结后加载。推理端不应读入评分文件、物理世界标识或真值。

```shell
python -B -m dev2_model.scoring
python -B -m unittest -v dev2_model.test_scoring
```

无参数命令读取联调卡的四局人工记录，先用终局最大可行概率重算高置信错，再与原始记录、共享函数和样例期望交叉检查。平均试探为 0.75，命中率与高置信错率各 25%，全部错执占 50%，执行条件下错率为 2/3，平均净效用为 −0.2875。以上仅验证计分逻辑。

## 接收逐步日志

以下为本地评测适配格式，等开发 1 提供实际日志后再核对字段。每次评一个预算、一个候选策略和可选的一个参照策略。每份文件都是 JSON 数组。每局有独立匿名 `episode_id`，两份文件按此键一一连接。示例演示一次花费预算的零位探测，之后在目标内但未碰墙。

`logs.json` 来自冻结的决策。记录实际决定动作的模型及版本，旁路预测另存。每步按顺序记录动作前的剩余次数、锁警和交集。一次已发出的试探占一行，即使定位失败也收费。未发出的尝试、重复帧不计入该数组。最后一行必须执行或拒答。拒答时冲量为空。

```json
[{"episode_id":"a","policy_id":"learn","model_id":"analytic-v1","budget":2,"steps":[
  {"remaining":2,"locked":false,"overlap":false,"decision_type":"probe","impulse_ns":0},
  {"remaining":1,"locked":false,"overlap":true,"decision_type":"execute","max_feas_prob":0.8,"final_impulse_ns":3.05}
]}]
```

`truth.json` 由独立评分端提供。相同物理世界共享 `world_id`，同一世界下的相同任务与扰动共享 `case_id`。每个物理世界只能属于一个工况层。目标和终局位置使用物理坐标，终局取 1.40 秒。执行时核对实际冲量，有墙必须提供真实接触布尔值。无墙时 `wall_m` 为空，拒答时 `x_end_m` 和 `final_impulse_ns` 为空。

```json
[{"episode_id":"a","world_id":"w","case_id":"c","group":"g","goal_m":0.46,"tol_m":0.085,"wall_m":0.9,"x_end_m":0.45,"contact":false,"final_impulse_ns":3.05}]
```

```shell
python -B -m dev2_model.scoring --logs logs.json --truth truth.json --candidate learn
```

示例输出行应为 `hit=false`、`hc_err=true`、`u_net=-1.05`。两份日志都加上同一世界、同一案例的参照策略行后，命令末尾追加 `--reference base` 即可配对。禁止把含真值的输出交回预测端。

## 统计范围

- 每局效用为命中指示减全部错执指示，再减 0.05 倍已发出的试探数。高置信错要求执行失败且终局最大成功概率至少 0.80，不重复扣分。各项率默认分母为全局数，`given_execution` 分母为执行数。零探拒答和零探命中分列。
- `metrics` 内两项浪费率沿用 v1 回合口径，以初始状态满足条件的局数为分母。`predecision` 另按每个决策前状态统计，分母含满足条件的停止步，分子为该状态下实际发出的试探。第一次合法试探之后锁警停手，不算锁警后白探。菜单外探针、非 121 轴执行（容差 1e-6 N·s）、违规试探、锁警执行会保留原始计分并列入 `violations`，`protocol_violations` 非零时不得用作合规验收。
- `metrics` 按局平均，配对效用差先按同一世界内的案例平均，再按世界等权。按工况分层，每层保持观测世界数，有放回重采样 2,000 次，随机种子 42，取最近秩 2.5% 与 97.5%。少量世界下区间可能退化。不同世界的案例数不同时，世界平均差可能与两组按局平均值之差不同。
- 重复、缺失单侧配对、分层或任务冲突会报错并停止。两边都缺失的案例仍需对照外部预登记清单。此工具不能证明真值来源、噪声配对或策略日志完整。未提供的参照、零分母保留空值。只有在可靠度约束匹配后才应将外部 DP 或固定策略探测次数传给 `summarize`，它不证明下界。

# HW-08 三维交互离线验收报告（自动生成）

- 时间（UTC）：2026-12-30T02:39:50Z
- 结论：**PASS**（561 / 561 项检查通过，耗时 208.9 s）
- 页面：`交付/HW08研究预览_01/index.html`（186684 bytes，SHA-256 `c7507a1c6a8c4d1df195acfb9d9d069d3f48f9c6fc8b79da1fe569ffe3e33d9b`）
- 预览图：`交付/HW08研究预览_01/preview.png`；录屏：`tasks/HW08_01/results/ui/demo_frozen_replay_35s.webm`（31.6 s，WebM，预计算回放+教学演示，非实时推断）
- 环境：Python 3.12.4，NumPy 2.5.2，Playwright 1.61.0

## 浏览器矩阵

| 浏览器 | 版本 | 视口 | WebGL2 渲染器 | 引擎 | 请求数（外部） | 错误数 |
|---|---|---|---|---|---|---|
| chrome | 159.0.8154.113 | 1366x768 | WebKit WebGL | webgl2 | 1 (0) | 0 |
| chrome | 159.0.8154.113 | 1920x1080 | WebKit WebGL | webgl2 | 1 (0) | 0 |
| edge | 159.0.4402.78 | 1366x768 | WebKit WebGL | webgl2 | 1 (0) | 0 |
| edge | 159.0.4402.78 | 1920x1080 | WebKit WebGL | webgl2 | 1 (0) | 0 |

## 关键实测

- 固定配对：JS 自由读数 F=0.392857、B=0.392857；常规读数 F=0.112355、B=-0.312795；最大误差 5.55e-17 m（门槛 1e-3）。
- 20 个不同种子开发样本：位置最大误差 5.55e-17 m，读数最大误差 5.55e-17 m，决策不一致 0 个，终局不一致 0 个（均 ≤1e-3 门槛）。
- 静止漂移 / 30-60-120 Hz 一致性 / 撞墙无穿透：见 report.json 的 `selected_details`。
- WebGL 关闭：渲染引擎 `canvas2d`，降级说明见 `chrome_1366_webgl_off_reveal.png`。

## 失败项

- 无。

## 产物

- 截图：`chrome_1366x768_*` / `chrome_1920x1080_*` / `edge_1366x768_*` / `edge_1920x1080_*`、`chrome_1366_webgl_off_*.png`
- 录屏：`tasks/HW08_01/results/ui/demo_frozen_replay_35s.webm`（31.6 s，3359541 bytes，1366x768）
- 完整检查明细：`report.json`（561 项检查）

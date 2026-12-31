# 在全新目录重做后续批次

以下为完整重演的后半段。若只想确认已有数字，请用复核包根目录的只读命令。完整重演接续 [README.md](README.md) 中的 T1、T2、留出批次和旧例回放，保留相同工作目录、`$out`、`$py`、单线程环境变量和外部 V1 权重。每个命令成功后再运行下一个。已封存的结果不接受覆盖。

## 既有记录的诊断与视觉复核

`$pyCV` 指向安装了 NumPy 和 OpenCV 的 Python。本次图像复核使用 OpenCV 4.10.0。下例在已激活该环境的终端中获取其路径，`$py` 仍指向研究环境。

```powershell
$pyCV = (Get-Command python).Source
& $py -B -m dev2_transfer.effects "$out/T1-main"
& $py -B -m dev2_transfer.priority "$out/T1-main" "$out/T2"
& $py -B -m dev2_transfer.priority "$out/holdout-worlds" "$out/holdout"
& $pyCV -B -m dev2_transfer.vision_check "$out" "$out/vision.json" --workers 3
```

## T3 · 置信度、相机平移和停止试探

```powershell
& $py -B -m dev2_transfer.t3_prepare "$out/T1-main" "$out/T3"
& $py -B -m dev2_transfer.predict "$out/T3" --weights ../../dev2-weights --modes residual --threads 4
& $py -B -m dev2_transfer.shift "$out/T3"
& $py -B -m dev2_transfer.calibrate "$out/T1-main" "$out/T3" --fit
& $py -B -m dev2_transfer.calibrate "$out/T1-main" "$out/T3"
& $py -B -m dev2_transfer.t3_score "$out/T1-main" "$out/T3" --workers 4
& $py -B -m dev2_transfer.verify_t3 "$out/T1-main" "$out/T3"
& $py -B -m dev2_transfer.effects "$out/T3" --t3
```

## T4 · 训练、预测、封存与联调

```powershell
& $py -B -m dev2_transfer.train_rollout "$out/T2" "$out/T4" --threads 2
& $py -B -m dev2_transfer.cases "$out/T4-worlds" --seed 621906 --size 384
& $py -B -m dev2_transfer.t4_predict "$out/T4-worlds" "$out/T4"
& $py -B -m dev2_transfer.t4_trials "$out/T4-worlds" "$out/T4" --workers 4
& $py -B -m dev2_transfer.t4_metrics "$out/T4-worlds" "$out/T4"
& $py -B -m dev2_transfer.verify_t4 "$out/T4-worlds" "$out/T4"
& $py -B -m dev2_transfer.check_handoff "$out/T4/model.npz" --out "$out/T4/handoff.json" --benchmark
& $py -B -m dev2_transfer.public_demo "$out/T4"
& $py -B -m dev2_transfer.public_demo "$out/T4" --html "$out/trajectory.html"
```

## T5 · 预测区间和步长敏感性

```powershell
& $py -B -m dev2_transfer.cases "$out/T5-worlds" --seed 621907 --size 384
& $py -B -m dev2_transfer.t5_predict "$out"
& $py -B -m dev2_transfer.t5_trials "$out" --workers 4
& $py -B -m dev2_transfer.t5_metrics "$out"
& $py -B -m dev2_transfer.t5_double "$out" --workers 4
& $py -B -m dev2_transfer.verify_t5 "$out" --save
& $py -B -m dev2_transfer.report "$out" "$out/report.html"
```

`--save` 仅在第一次生成数值复核表时使用。后续去掉该选项即可只读比对。复演时保留源文件行尾。不同 CPU、线程和库版本可能造成重训的浮点差异。已封存的原始试次可直接核对，重训不保证二进制文件逐字节相同。

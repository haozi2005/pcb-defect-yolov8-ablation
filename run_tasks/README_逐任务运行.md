# PCB 正式重跑：逐任务启动说明

这组脚本用于在**现有独立环境** `课程报告/06_环境搭建/pcb_venv` 中，从原始 VOC_PCB 数据开始，重新生成数据、重新训练 E0–E5、重新测试与测速，并在真实任务窗口里自动保存屏幕截图。**不读取也不混用上次的归档指标或诊断产物。**

正式运行的固定标记为 `formal_20261228`，即使跨过午夜也不变。解释器固定为 `pcb_venv\Scripts\python.exe`（Python 3.12.14 / PyTorch 2.8.0+cu128 / Ultralytics 8.4.152）。

## 怎样点

1. 关闭游戏、视频剪辑、大型浏览器标签等占内存/显存程序，插好电源，尽量不要让机器进入睡眠。
2. 在此文件夹按文件名顺序**双击一个 .cmd**；等窗口出现绿色 `[成功]` 和下一步提示后，再双击下一个。每一步参考耗时见下表。
3. 训练期间**保持该可见窗口在前台、不要最小化或关闭**。窗口自动每 5 分钟截取一张真实画面；若它被别的窗口盖住或你切到别处，周期截图会跳过，等回到前台后继续。开始、成功、失败时的截图仍会尝试保存。
4. 想查看进度，可另开 `show_status.cmd`；训练具体 epoch 还可看 `runs\<run>\results.csv`。同一任务不要重复并行启动。
5. 某个任务若红色 `[失败]`：先停止，不要继续下一个训练；阅读屏幕与对应日志。排除故障（最常见是后台占内存导致 OOM）后**重新双击同一任务**即可。脚本不会静默覆盖成功产物。

每个任务都有状态文件：已完成的任务再次双击通常只显示“已完成”，不会重训/覆盖；失败留下的部分训练目录会在重试时自动移到 `runs\_incomplete_attempts`，保留现场但不冒充正式结果。**唯一例外是 `02_make_splits.cmd`：它被有意设为可随时重复双击。** 即使状态为 `completed` 也会真实重跑；现有非空 `data\pcb\splits` 被视为有效输出，不会移走或删除，脚本会用当前新 `data\pcb` 原地重新计算并覆盖同名文件。适合自行重拍干净的划分成功画面。重跑后十份划分/YAML/统计应与重跑前逐字节相同（已实测），状态重新写为 `completed`，不会启动训练或改动模型结果。

## 顺序、内容与本次实测耗时

RTX 4060 Laptop 8 GB、表 3 正式配置 `epochs=100, imgsz=640, batch=16, workers=2`（SGD，lr0=0.01，lrf=0.01，momentum=0.937，weight_decay=0.0005，warmup=3，close_mosaic=10）。**2026-12-29—30 本次正式重跑已全部完成**：六组训练 CSV 计时合计 46,326.67 s（约 12.87 小时，不含 E5 暂停间隔和人工等待）。下表为各任务本次实测值（状态文件记录或训练 CSV）；重新运行会随散热、功耗与后台占用略有变化。脚本**不会**因为慢或内存不足而自行改小 batch/epoch。

| 双击脚本 | 做什么 | 本次实测 |
|---|---|---:|
| `00_preflight.cmd` | 检查 pcb_venv/GPU/内存；把上次诊断的 data/pcb、runs、results、figures 整体移到 `课程报告/09_归档/previous_diagnostics_before_formal_20261228/`；数值校验 Shape-IoU | 19 秒 |
| `01_prepare_dataset.cmd` | 只从原始 VOC_PCB 重新生成新 `data/pcb`（10668 图 / 21664 框 / 六类统计） | 62.4 秒 |
| `02_make_splits.cmd` | 从新标签重新生成 group/random 两套清单、yaml、统计；可重复运行 | 18.1 秒（首次成功、干净重跑与用户再次运行均成功） |
| `03_train_E0.cmd` | E0 基线 YOLOv8n，group，seed=0 | CSV 6,017.18 s（约 1.67 h；best epoch 41） |
| `04_train_E1.cmd` | E1 +P2，group，seed=0 | CSV 9,440.68 s（约 2.62 h；best epoch 41） |
| `05_train_E2.cmd` | E2 +Shape-IoU，group，seed=0 | CSV 5,873.27 s（约 1.63 h；best epoch 24） |
| `06_train_E3.cmd` | E3 +P2+Shape-IoU，group，seed=0（本次 E3 训练/评估真实窗口截图用于报告） | CSV 9,461.47 s（约 2.63 h；best epoch 37） |
| `07_train_E4.cmd` | E4 基线 YOLOv8n，**random** 划分对照，seed=0 | CSV 6,022.41 s（约 1.67 h；best epoch 100） |
| `08_train_E5.cmd` | E5 +P2+Shape-IoU，group，**seed=1**；本次完成 52 epoch 后暂停，由 `08R_resume_E5.cmd` 原生续训至 100 | CSV 累计 9,511.66 s（约 2.64 h；4,960.88 + 4,550.78；best epoch 31） |
| `09_eval_E0.cmd` … `14_eval_E5.cmd` | 用**本次训练出的** best.pt 在测试集复评，写新 JSON/逐类指标/混淆矩阵。E4 自动用 random yaml；E3 额外保存 PR/曲线图 | 每组约 17–20 秒（状态记录） |
| `15_benchmark.cmd` | 六组新权重的参数量、GFLOPs、权重大小、200 图推理延迟/FPS | 17.8 秒 |
| `16_build_formal_assets.cmd` | 用本次新数据/新权重/新评估/新截图生成图2、图9–13候选、形式化汇总与新截图清单 | 17.1 秒（首次成功） |

**本次六组训练 CSV 合计 46,326.67 s（约 12.87 小时；逐次点击，不是一次启动全部）。** CSV 计时不含 E5 暂停间隔，与启动器墙钟略有差异（含启动、校验、保存等开销）。机器忙时训练会变慢；请尽量给它空闲环境，不要用诊断时的 `batch=4` 或 `epochs=1` 代替正式配置。

脚本使用的训练目录名：`E0_base_group`、`E1_p2_group`、`E2_shapeiou_group`、`E3_p2_shapeiou_group`、`E4_base_random`、`E5_p2_shapeiou_s1`；评估 JSON 为 `results\<上述目录名>_test.json`；benchmark 为 `results\benchmark.json`。

## 产物与证据在哪里

- 新原始训练/评估数据：`05_实验与代码\data\pcb`、`runs\`、`results\`。
- 新终端日志（真实 stdout/stderr）：`05_实验与代码\logs\formal_20261228\logs\<任务>.log`。
- 成功/失败/耗时/关键指标的状态记录：`logs\formal_20261228\status\<任务>.json`。
- **本次真实截图**：`logs\formal_20261228\screenshots\*.png`。由 `capture_screen.ps1` 对实际可见窗口做屏幕截图，仅保存 PNG，没有重绘、拼接、文字叠加或裁剪；捕获日志 `_capture.log` 记录每次成功/跳过及屏幕坐标。文件名中的 `_start_`、`_periodic_`、`_complete_`、`_failed_` 表示时机。
- 截图属本次真实运行证据，位于被 Git 忽略的日志目录，不提交公开仓库。旧诊断证据已由 00 移入课程归档，不会被新截图混入。最终报告已整体更新为本次正式重跑版（仅本地，不提交公开仓库）。截至 2026-12-31 目录实际 190 张：任务16首次完成时 187 张；22:09 助手干净重跑 02 新增 1 张并重建 manifest 登记 188 张；22:14–15 用户再次运行 02 又新增 start/complete 2 张，尚未纳入 22:10 生成的 manifest。

## 暂停与断点续训（E5）

2026-12-30 实际使用：E5 在完成 **52/100 epoch** 后按用户要求暂停；随后用户于 19:06 双击 `08R_resume_E5.cmd` 成功原生续训，20:23 完成余下至 100 epoch，状态已为 `completed`，09–16 全部跑通，最终报告也已更新为正式重跑版。训练进程树已停止并释放显存，完整 checkpoint 保存在 `runs/E5_p2_shapeiou_s1/weights/last.pt`，并以 `paused_20261230_173615_epoch52.pt` 备份（SHA-256 `84d7bef9216e11b518ae1a76f7955525ca1c2ccd88acd117954528e697fa0512`）。暂停前训练段 CSV 时间 4,960.88 s 记在 `runs/E5_p2_shapeiou_s1/pause_history.json`。

- **继续时双击 `08R_resume_E5.cmd`，不要再次点击 `08_train_E5.cmd`。** 原脚本检测到 `paused` 会拒绝从头开始，避免覆盖已有 52 个 epoch。
- 续训使用 Ultralytics 8.4.152 原生 resume：从 `last.pt` 恢复 EMA 权重、优化器动量/状态、AMP scaler、已完成的 epoch、学习率调度与 `best_fitness`；同时仍会先打上 Shape-IoU 补丁，并核对 checkpoint 确认是 P2 架构、训练参数为 `seed=1, epochs=100, imgsz=640, batch=16` 等。日志会打印 `RESUME_CHECKPOINT ... completed_epochs 52`、`RESUME_STATE optimizer=True ema=True scaler=True`、`Resuming training ... from epoch 53 to 100`。
- 本次续训段从第 53 个 epoch 重新开始至 100，CSV 为 4,550.78 s（约 1.26 小时；19:06 启动、20:23 完成），与暂停前 4,960.88 s 合计 **9,511.66 s**。原训练进程停止时正在第 53 个 epoch 前半段，该未完成 epoch 不保存、恢复时重新开始，符合 Ultralytics 逐 epoch 保存机制。
- 如果续训后再次中断，仍双击 `08R_resume_E5.cmd`，会使用当时最新的 `last.pt`。全部到达 100 epoch 并通过校验后，状态文件仍写回 `08_train_E5` 的 `completed`，下一步照常是 `09_eval_E0.cmd`。
- **报告时间口径：** 原生 resume 会把新一段的 CSV `time` 从零计；因此 E5 总训练时间应为 `pause_history.json` 中的暂停前 4,960.88 s 加续训段最终 CSV 4,550.78 s。`code/build_formal_assets.py` 已自动做此累计，续训记录也分别保留两段。由于原生 resume 不保存数据加载器的 Python 随机数状态，剩余 epoch 的随机增强顺序不会与“从未中断”严格逐样本相同；网络/优化器/EMA 状态连续，结果仍属于本次正式 E5（seed=1）。

## 跑完之后：新资产与报告口径

任务 16 只负责**生成新资产**，输出在 `05_实验与代码\figures\formal\formal_20261228\`：

- `fig02_dataset_stats.png`（新数据统计）、`fig09_training_curves.png`、`fig10_test_bars.png`、`fig11_confusion_e3.png`、`fig12_pr_e3.png`、`fig13_qualitative.png`（新 E0/E3 权重的定性对比）；
- `formal_results.md`：新训练/测试/benchmark 数值汇总；`manifest.json`：机器可读指标、图表哈希、已登记截图的尺寸与 SHA-256、定性预测记录。

**脚本不会自动改写最终 Word/PDF，也不会用旧解释冒充新数据结论。** 本次正式重跑完成后，报告已按新结果整体更新为正式重跑版（仅本地）。如果以后再次重跑，阈值、表7–11、图9–13及相应文字解读仍须按新结果逐项核对后再替换报告，不能把不同 run 的数字或旧归档结果混在一起。请保留整个 `logs/formal_20261228` 和 `figures/formal/formal_20261228`；图1的 draw.io 重绘版与本次重跑无关，保持不变。

## 技术备注

- `.cmd` 仅启动可见 Windows PowerShell；实际逻辑在 `run_task.ps1`。窗口保持打开以便查看结果和截图。
- 训练期间脚本调用 Windows `SetThreadExecutionState` 防止空闲睡眠，任务结束恢复；仍建议电源接电并关闭会主动锁屏/睡眠的策略。
- 如果机器内存紧张，先关闭后台程序再重试，不要改脚本里的 `batch=16`/`workers=2`。只有完整 100 epoch 且退出码 0、权重与 `results.csv` 校验通过才写 `completed`。
- `00_preflight` 不删除旧诊断，只移动归档；公开仓库权重 `weights\yolov8n.pt` 保留，它是预训练初始化而非任何旧 run 的结果。
- **2026-12-30 全部正式任务完成。** 用户实际跑完 00–15，首次 16 报“前置任务 9_eval_E0 尚未完成”，是检查循环把补零状态名 `09_eval_E0` 拼成了 `9_eval_E0`，并非评估缺失。已改用 `'{0:D2}_eval_E{1}' -f $i, ($i-9)` 生成补零编号；修复后 16 真实成功（退出码 0、17.1 秒），生成六张新图、`manifest.json`、`formal_results.md`；任务16首次成功时共 187 张真实截图，后续 02 重跑使实际目录达到 190 张（见上文截图清单说明）。六组测试/benchmark 全部完成，最终报告已整体更新为正式重跑版（仅本地）。
- **2026-12-29 实际运行修复：** 首次 `02_make_splits` 失败是因启动器把 `prepare_dataset.py` 新建的空 `splits` 目录误当成旧残留移走，且在成功写入后又错误地把 `split_summary.json` 校验到数据根目录。现已改为仅隔离非空的失败残留、保留/创建 `splits` 目录，并把校验路径改为实际位置 `data/pcb/splits/split_summary.json`；`make_splits.py` 也自行 `mkdir(splits)`。已在真实 pcb_venv 重跑成功并写 `completed`，最近一次用户重跑耗时 18.1 秒；输出为 group 8536/1064/1068 图、random 8534/1067/1067 图，十份产物逐字节一致。
- 可选只读自检（不写完成状态、不产出正式结果）：`powershell -ExecutionPolicy Bypass -File run_task.ps1 -Task 00_preflight -SelfTest`。已于交付前在真实 pcb_venv 验证环境读取与屏幕捕获；没有启动正式训练任务。

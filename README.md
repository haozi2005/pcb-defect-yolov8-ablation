# 面向小目标的 PCB 缺陷检测改进——YOLOv8 的 P2 检测头与 Shape-IoU 消融实验

课程《机器学习与深度学习》期末报告（G6 改进型）的**可复现代码与说明**。模型以 YOLOv8n 为基线，在 600×600 的 VOC_PCB 数据上比较 P2 小目标检测头、Shape-IoU 边界框损失、二者组合及随机划分对照。

仓库地址：<https://github.com/haozi2005/pcb-defect-yolov8-ablation>

> **当前状态（2026-12-31 更新）：本 README 的表格、耗时与结论已全部更新为 `formal_20261228` 正式重跑结果。**
>
> - **正式重跑全部完成。** 2026-12-29 18:57 至 12-30 20:29（北京时间），在原有独立 `pcb_venv` 中，从原始 VOC_PCB 重新生成 `data/pcb`、重新划分、六组 E0–E5 各训练 100 epoch、用本次新 `best.pt` 做测试集评估与 benchmark，并生成新图表与清单；任务 00–16 全部退出码 0。
> - **E5 为原生断点续训。** E5 完成 52/100 epoch 后暂停，随后经 `run_tasks/08R_resume_E5.cmd` 调用 `code/train_yolo.py --resume-from` 从 `last.pt` 恢复优化器/EMA/AMP scaler/epoch/best_fitness 并续训至 100 epoch；其余五组一次连续完成 100 epoch。E5 的累计 CSV 训练时间为暂停前 4,960.88 s + 续训段 4,550.78 s = **9,511.66 s**。
> - **旧归档与诊断数据不再作为最终结果。** 本 README 的最终数值、耗时、曲线与错误分析均来自本次新 `runs/`、`results/`、`logs/formal_20261228/` 和新 manifest；原实验归档数字、2026-12-27 的诊断性冒烟及归档权重复评仅保留为历史过程材料，不进入下列最终表格，也不用于结论。
> - **报告已同步更新为正式重跑版（仅本地）。** 截至 2026-12-31 只读核对：最终 Word/PDF 为 26 个物理页、14 张表、13 个 inline 图片；表格表头不含蓝色底纹；封面、评分摘要表和目录共 4 个物理页不显示页脚页码，正文自“1 任务概述”所在页起页脚显示第 1–22 页，目录已按新页码更新。报告中的测试结果与下方一致。课程报告、个人材料、数据、权重、日志不随公开仓库上传。

## 最新正式结果（formal_20261228）

数据：VOC_PCB 全量 10,668 张图、21,664 个框、6 类。测试集 group 为 1,068 图 / 2,204 框（E0–E3、E5）；random 为 1,067 图 / 2,191 框（E4）。所有数值取自本次新训练权重和新测试评估，源文件为 `results/*_test.json`、`results/benchmark.json` 及重新汇总的本地 `figures/formal/formal_20261228/manifest.json`。

### 测试集总体结果（新 best.pt）

| Run | 配置 | 划分 | P (%) | R (%) | mAP@0.5 (%) | mAP@0.5:0.95 (%) | ΔmAP50 / 百分点 | ΔmAP50-95 / 百分点 |
|---|---|---|---:|---:|---:|---:|---:|---:|
| E0 | YOLOv8n 基线 | group | 97.65 | 97.41 | 97.76 | 50.86 | — | — |
| E1 | +P2 | group | 96.56 | 97.43 | 97.54 | 51.15 | -0.22 | +0.30 |
| E2 | +Shape-IoU | group | 97.03 | 95.83 | 97.27 | 50.91 | -0.49 | +0.05 |
| E3 | +P2+Shape-IoU | group | 96.78 | 96.72 | 97.49 | **51.71** | -0.27 | +0.86 |
| E4 | YOLOv8n 基线（泄漏对照） | random，seed 0 | 98.35 | 99.18 | 98.93 | 64.73 | — | — |
| E5 | +P2+Shape-IoU（敏感性） | group，seed 1 | 96.68 | 96.26 | 96.90 | 49.78 | -0.86 | -1.08 |

注：Δ 为相对**同划分基线**的百分点；E0–E3、E5 相对 E0，E4 自身即随机划分基线，不与 group 基线混算。四舍五入到 4 位小数（mAP50 / mAP50-95）：E0 `0.9776 / 0.5086`；E1 `0.9754 / 0.5115`；E2 `0.9727 / 0.5091`；E3 `0.9749 / 0.5171`；E4 `0.9893 / 0.6473`；E5 `0.9690 / 0.4978`。

**应如实报告的结论：**

- **模块收益不稳定，不能宣称组合稳定优胜。** E3 的 mAP50-95 为 0.5171（51.71%），在 group 五组中最高，较 E0 高 0.86 个百分点；但 mAP50 为 0.9749（97.49%），较 E0 低 0.27 个百分点。单独加 P2 的 E1（0.9754 / 0.5115）和单独换 Shape-IoU 的 E2（0.9727 / 0.5091）相对 E0 的 mAP50-95 仅 +0.30 / +0.05 个百分点，mAP50 分别下降 0.22 / 0.49 个百分点。
- **换种子带来的波动可与模块增益同量级甚至更大。** E5 与 E3 配置相同，仅数据顺序 seed 1：mAP50-95 降至 0.4978（49.78%），较 E3 低 1.94 个百分点、较 E0 低 1.08 个百分点；mAP50 为 0.9690（96.90%），较 E3 低 0.59 个百分点，也低于 E0。仅凭单次 seed 的 E3 结果不足以证明模块显著有效。
- **数据划分与同板泄漏是本次最强的信号。** E4 与 E0 的结构、超参数、seed 相同，仅把 group 换为 random：mAP50-95 从 0.5086 升至 0.6473，**高 13.87 个百分点**；mAP50 也高 1.17 个百分点。随机划分让同一 PCB 板的不同版本跨训练/测试出现，指标偏高属于泄漏，不能当作泛化提升；随机划分只是对照。
- **P2 的计算代价明显，但测试 AP50 未稳定上升。** 基线三组均值约 1.83 ms、545.9 FPS；P2 版三组均值约 3.39 ms、295.3 FPS：GFLOPs 均值由 8.197 增至 12.363（约 +50.8%），单图推理延迟约 +84.9%，FPS 约 −45.9%。参数量由 3,012,018 降至 2,927,352（约 −2.8%），说明只看参数量会低估实际计算成本。

### 训练与验证（新 runs）

| Run | best epoch | 训练计时 CSV elapsed / s | 约合小时 | best 时 val mAP50 | best 时 val mAP50-95 |
|---|---:|---:|---:|---:|---:|
| E0 基线 group | 41 | 6,017.18 | 1.67 | 0.98105 | 0.51686 |
| E1 +P2 group | 41 | 9,440.68 | 2.62 | 0.98179 | 0.51507 |
| E2 +Shape-IoU group | 24 | 5,873.27 | 1.63 | 0.97760 | 0.51990 |
| E3 +P2+Shape-IoU group | 37 | 9,461.47 | 2.63 | 0.97899 | 0.51392 |
| E4 基线 random（对照） | 100 | 6,022.41 | 1.67 | 0.99116 | 0.65208 |
| E5 E3 seed=1 group | 31 | 9,511.66（4,960.88 + 4,550.78） | 2.64 | 0.97733 | 0.51349 |
| **合计** | | **46,326.67** | **12.87** | | |

注：计时为 Ultralytics 写入各 run `results.csv` 的 `time` 末值；E5 因中途暂停并原生 resume，续训段 CSV 从零计，这里按 `pause_history.json` 累加两段。该合计不含 E5 暂停间隔、人工等待和启动器开销，不能当作端到端墙钟时间。best epoch 由验证集 fitness 选出；验证最优不替代测试集评估——例如 E2 的 best 验证 mAP50-95（0.51990）高于 E3（0.51392），但测试集上 E3 的 mAP50-95（0.5171）高于 E2（0.5091）。

### E3（+P2+Shape-IoU）逐类测试与错误分析

| 类别 | AP@0.5 | AP@0.5:0.95 | 召回率（TP/GT） | 漏检为背景数 | 背景误报为该类数 |
|---|---:|---:|---:|---:|---:|
| missing_hole 缺孔 | 0.9556 | 0.5583 | 98.42%（374/380） | 6 | 14 |
| mouse_bite 鼠咬 | 0.9943 | 0.5268 | 98.31%（350/356） | 4 | 4 |
| open_circuit 开路 | 0.9723 | 0.4886 | 95.60%（348/364） | 14 | 7 |
| short 短路 | 0.9541 | 0.5101 | 96.60%（313/324） | 11 | 14 |
| spur 毛刺 | 0.9818 | 0.5113 | 94.09%（350/372） | 20 | 7 |
| spurious_copper 假铜 | 0.9912 | 0.5077 | 97.30%（397/408） | 11 | 8 |

E3 测试集真实缺陷实例共 2,204 个。按本次修正后的口径：漏检为背景共 66 个，类间误判共 6 个（mouse_bite→open_circuit 1、mouse_bite→spur 1、open_circuit→mouse_bite 2、spur→spurious_copper 2），背景被误报为某缺陷类共 54 个。其余五组的逐类 `P/R/AP50/AP50_95` 也保存在各 `results/*_test.json` 的 `per_class` 字段。

**混淆矩阵方向说明（已修正历史错误）：** Ultralytics 原始 `confusion_matrix.matrix` 为 `[行=预测, 列=真实]`；`code/build_formal_assets.py` 在出图前将其转置为 `[行=真实, 列=预测]`，并按真实类归一（对角线即召回率）。不要再按原始矩阵的行做“按预测归一”解读，旧报告/旧图中的方向与召回结论已废弃。

### 新 benchmark（新权重）

| Run | 参数量 | GFLOPs | 权重 / MB | 单图推理 / ms | FPS |
|---|---:|---:|---:|---:|---:|
| E0 基线 group | 3,012,018 | 8.197 | 5.99 | 1.89 | 530.3 |
| E1 +P2 group | 2,927,352 | 12.363 | 6.02 | 3.39 | 295.4 |
| E2 +Shape-IoU group | 3,012,018 | 8.197 | 5.99 | 1.81 | 551.5 |
| E3 +P2+Shape-IoU group | 2,927,352 | 12.363 | 6.02 | 3.40 | 294.6 |
| E4 基线 random | 3,012,018 | 8.197 | 5.99 | 1.80 | 555.9 |
| E5 +P2+Shape-IoU seed=1 | 2,927,352 | 12.363 | 6.02 | 3.38 | 295.9 |
| **基线均值（E0/E2/E4）** | **3,012,018** | **8.197** | **5.99** | **1.83** | **545.9** |
| **P2 版均值（E1/E3/E5）** | **2,927,352** | **12.363** | **6.02** | **3.39** | **295.3** |

测量条件：RTX 4060 Laptop 8 GB，batch=1，imgsz=640，`--limit 200`，Ultralytics 计时；延迟和 FPS 随驱动、功耗、后台负载波动，属正常现象。参数与 GFLOPs 由结构决定，逐组实测与上表一致。

## 实验设计

| Run | 训练目录名 | 划分 | P2 检测头 | Shape-IoU | 主要用途 |
|---|---|---|---|---|---|
| E0 | `E0_base_group` | group | 否 | 否 | 分组划分基线 |
| E1 | `E1_p2_group` | group | 是 | 否 | P2 单独增益 |
| E2 | `E2_shapeiou_group` | group | 否 | 是 | Shape-IoU 单独增益/代价 |
| E3 | `E3_p2_shapeiou_group` | group | 是 | 是 | 组合方案 |
| E4 | `E4_base_random` | random（seed 0） | 否 | 否 | 同板多版本泄漏对照 |
| E5 | `E5_p2_shapeiou_s1` | group | 是 | 是 | E3 换数据顺序 seed=1 的敏感性 |

- 模型：YOLOv8n 基线（`code/yolov8n-base.yaml`）对比加入 stride-4 P2 分支的 `code/yolov8n-p2.yaml`；两者都加载随仓库提供的官方 COCO 预训练 `weights/yolov8n.pt` 后微调。
- Shape-IoU：训练时将 `ultralytics.utils.loss.bbox_iou` 替换为 `code/shape_iou_loss.py` 的 `shape_iou`（作者默认 `scale=0.0`）；实现与官方参考逐点数值一致。
- 输入 640×640，batch 16，SGD（`lr0=0.01`、`lrf=0.01`、`momentum=0.937`、`weight-decay=0.0005`），`warmup_epochs=3`，`epochs=100`，`patience=100`，`close_mosaic=10`，AMP=True，deterministic=True，workers=2；E0–E4 使用 `seed=0`，E5 使用 `seed=1`。
- 预训练初始化权重：`weights/yolov8n.pt`，6,549,796 字节，SHA-256 `f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36`。它只是初始化权重，不是任何一组训练后的 `best.pt`。
- E4 的随机划分是故意保留的泄漏对照：同一 PCB 板的不同版本会同时出现在训练与测试中，指标明显偏高，不能与 group 结果直接横比或当作更好的泛化。

## 目录结构

~~~text
05_实验与代码/                    # 本仓库根目录，也是可移植工程根目录
├─ code/
│  ├─ pcb_paths.py               # 自动定位 ROOT / DATA_DIR / 原始 VOC 数据，不依赖盘符
│  ├─ env_report.py              # 打印系统、Python、torch、CUDA、GPU 与工作目录
│  ├─ prepare_dataset.py         # VOC XML -> YOLO txt，生成 data/pcb
│  ├─ make_splits.py             # 按板号分组 + 固定种子随机划分；写 yaml 和 splits
│  ├─ data_stats.py              # 数据集图像/框/类别统计
│  ├─ verify_shapeiou.py         # Shape-IoU 与官方参考实现数值对照
│  ├─ shape_iou_loss.py          # Shape-IoU 纯 PyTorch 实现
│  ├─ train_yolo.py              # 训练入口（--p2 / --shape-iou / --resume-from 等）
│  ├─ eval_test.py               # 测试集指标、逐类指标与混淆矩阵 JSON（--plots 另存曲线）
│  ├─ benchmark.py               # 参数量 / GFLOPs / 权重大小 / 推理延迟与 FPS
│  ├─ build_formal_assets.py     # 只读本次新输出，生成图2/图9–13、manifest 与结果清单
│  └─ yolov8n-{base,p2}.yaml     # 基线 3 尺度与 P2 4 尺度结构
├─ docs/figures/                 # 报告图1可编辑源码：build_fig1_drawio.py、fig1_yolov8n_p2.{drawio,png,svg,pdf}
├─ run_tasks/                    # 正式重跑逐任务启动器、真实窗口截图助手、状态面板与中文说明
├─ data/pcb/                     # 生成物，Git 忽略；随课程附件提供
│  ├─ images/  labels/           # 10,668 对 YOLO 图像与标签
│  ├─ pcb_group.yaml  pcb_random.yaml
│  ├─ splits/                    # group|random × train|val|test 清单、split_summary.json、group_assignments.txt
│  └─ prepare_summary.json
├─ weights/yolov8n.pt            # 仅初始化权重，不是训练后的 best.pt
├─ refs/                         # Shape-IoU 官方参考文本/论文
├─ runs/                         # 本地生成，Git 忽略；本次六组 weights、results.csv、曲线
├─ results/                      # 本地生成，Git 忽略；本次 *_test.json、benchmark.json、val_runs
├─ logs/formal_20261228/         # 本地生成，Git 忽略；本次逐任务 status、日志、真实窗口截图
├─ figures/formal/formal_20261228/  # 本地生成，Git 忽略；本次新图、manifest.json、formal_results.md
├─ requirements.txt              # 当前 pcb_venv 的完整锁定依赖
├─ NOTICE.md                     # 第三方组件与数据归属
├─ LICENSE                       # GNU AGPL v3（见 NOTICE.md）
└─ README.md
~~~

完整课程附件工作区的外层还有 `01_课程要求`、`02_参考文献`、`03_数据集`、`04_最终报告`、`06_环境搭建/pcb_venv`、`09_归档`。公开仓库只包含源代码、配置、初始化权重、图1源文件、启动器与说明；不包含原始 VOC 数据、生成的图像/标签、虚拟环境、课程报告或个人材料，也不包含本次训练权重、评估日志、截图或归档 zip。

## 1. 环境搭建

实测环境：Windows 11，Python 3.12.14，PyTorch 2.8.0+cu128，torchvision 0.23.0+cu128，Ultralytics 8.4.152，NVIDIA GeForce RTX 4060 Laptop GPU（8 GiB 显存，CUDA 可用）。也需要 [uv](https://docs.astral.sh/uv/)（本机实际使用 0.12.15）与 NVIDIA CUDA 驱动。以下为 Windows cmd 语法。

### 1.1 课程附件已带 pcb_venv：直接使用

~~~bat
cd /d "D:\Machine Learning\课程报告\05_实验与代码"
set "PY=..\06_环境搭建\pcb_venv\Scripts\python.exe"
%PY% --version
%PY% code\env_report.py
~~~

`%PY% --version` 应显示 Python 3.12.14；`env_report.py` 应显示 PyTorch 2.8.0+cu128、Ultralytics 8.4.152、CUDA True、GPU NVIDIA GeForce RTX 4060 Laptop GPU、VRAM 8.00 GiB。若路径不同，把 PY 改成自己的 python.exe；也可在 `06_环境搭建` 用 `..\06_环境搭建\pcb_venv\Scripts\activate.bat` 激活。不要用系统 Python 代替，系统 Python 未安装 torch/ultralytics。课程序号目录含中文，请保留引号。

### 1.2 从零重建 pcb_venv（与报告 §6 一致）

在 `06_环境搭建` 目录执行：先建虚拟环境，再显式 `--python` 指向它；否则 `uv pip install` 可能报 No virtual environment found。

~~~bat
cd /d "D:\Machine Learning\课程报告\06_环境搭建"
uv venv --python 3.12.14 pcb_venv
uv pip install --python .\pcb_venv\Scripts\python.exe torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .\pcb_venv\Scripts\python.exe ultralytics==8.4.152 matplotlib pillow pyyaml
~~~

随后从 `05_实验与代码` 按 1.1 验证。全部传递依赖的精确版本见 `requirements.txt`；本工作区 `pcb_venv` 已用 `uv pip freeze` 导出并离线 dry-run 核对（Checked 42 packages, Would make no changes）。公开仓库没有附带虚拟环境；外部克隆可在仓库根目录建 `.venv`，然后把 PY 改为 `.venv\Scripts\python.exe`。按锁定文件安装时，PyTorch cu128 版本可能还需额外索引：

~~~bat
uv venv --python 3.12.14 .venv
uv pip install --python .\.venv\Scripts\python.exe -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128
~~~

不同显卡/系统应选择与驱动兼容的 PyTorch；本文仅对上述实测环境负责。

## 2. 数据准备（已在现有 pcb_venv 中重做并通过）

### 2.1 原始数据来源和放置

VOC_PCB 是 TDD-Net 作者发布的 PKU-Market-PCB 数据经数据增强扩展的公开版本，6 类缺陷、600×600 JPG 与 VOC XML。课程附件已解压在 `03_数据集/VOC_PCB/VOC_PCB`（含 `JPEGImages`、`Annotations`）；原始压缩包不随 GitHub 分发。外部复现请从论文/作者公开渠道获取 VOC_PCB，并解压到 `data/pcb/raw/VOC_PCB/VOC_PCB`（或 `data/VOC_PCB/VOC_PCB`），目录下直接包含 `JPEGImages` 与 `Annotations`。也可显式 `--src` 或环境变量 `PCB_VOC_DIR` 指定位置。数据版权归原作者，使用请引用 TDD-Net（Ding R, Dai L, Li G, et al. CAAI Transactions on Intelligence Technology, 2019, 4(2):110–116）。

### 2.2 转换与统计

保持从 `05_实验与代码`（仓库根目录）运行；脚本通过自身位置定位工程根，不要求 `D:\...\pcb_work` junction，也不依赖盘符。

~~~bat
%PY% code\prepare_dataset.py
%PY% code\data_stats.py
~~~

- `prepare_dataset.py`：读取 `JPEGImages` 与同名 XML；VOC 的 1-based inclusive 角点坐标转 YOLO 归一化 `cx/cy/w/h`（左上角减 1，右下角不变，裁剪至图像内，6 位小数）；只保留 6 类有效缺陷。输出 `data/pcb/images`（优先硬链接，失败则复制）、`labels`、`prepare_summary.json` 以及 `data/pcb/pcb_group.yaml`、`pcb_random.yaml`。它不预写 splits，划分统一由下一步覆盖。
- 本次正式重跑实测输出：Images 10,668，Annotations 10,668，Boxes 21,664，bad names 0，missing ann 0；各类框数 missing_hole 3,612、mouse_bite 3,684、open_circuit 3,548、short 3,508、spur 3,636、spurious_copper 3,676；20 块板、120 个「类别×板号」组；`max(w,h)<32` 的小框约占 38.6%。
- `data_stats.py`：读生成的 labels 统计并输出 DATA 路径、Images 10,668、Annotations 10,668、Boxes 21,664 及各类统计。若报 VOC_PCB not found，检查目录层级或传 `--src`。

### 2.3 划分

~~~bat
%PY% code\make_splits.py
~~~

- group：按缺陷类别与板号（01–20）分组，整个组只能落在一个 split；每类穷举 val 选 2 块板、test 选 2 块板，使该类别 val/test 框数之和最接近总量 10%，再拼成全类 split。写 `group_assignments.txt`。
- random：Python `random.Random(0)` 全样本 shuffle，前 8,534 train、接着 1,067 val、余下 1,067 test；与 group 共用同一样本池，用来复现泄漏对照。
- 两套划分写入 `data/pcb/splits/{group,random}_{train,val,test}.txt`（每行用绝对路径指向转换后图像，便于 Ultralytics 定位同名标签）、更新 YAML 的 `path/train/val/test/nc/names`，生成 `split_summary.json` 和 `splits/*_stats.txt`。
- 本次实测：group 为 train 8,536 图 / 17,284 框，val 1,064 图 / 2,176 框，test 1,068 图 / 2,204 框；random 为 train 8,534 图 / 17,339 框，val 1,067 图 / 2,134 框，test 1,067 图 / 2,191 框。
- **`02_make_splits.cmd` 被有意设为可随时重复双击。** 即使状态为 `completed` 也会真实重跑；现有非空 `data/pcb/splits` 被视为有效输出，不会移走或删除，脚本原地重新计算并覆盖同名文件。干净重跑与用户 2026-12-30 22:14–22:15 的再次运行均退出码 0（后者 18.1 s）；十份划分/YAML/统计的 SHA-256 重跑前后逐字节一致，不会启动训练或改变模型结果。其余训练/评估启动器仍防止覆盖已完成产物。
- 不同机器若把仓库移到其他路径，请重新运行 `make_splits.py`，使 split 清单指向新位置；不要把本机的 splits/data YAML 直接搬走。生成物含绝对路径，因此不提交 Git。

## 3. 训练前自检

~~~bat
%PY% code\verify_shapeiou.py
~~~

实测 `scale=0.0/0.5/1.0` 时与官方参考实现的最大绝对误差均为 0.0；xyxy 与 xywh 输入转换差为 1e-5 量级，输出有限，最终打印 `IDENTICAL`。详见 `code/shape_iou_loss.py` 文件头的官方出处说明与 `refs/`。

## 4. 六组训练

以下均从仓库根目录 `05_实验与代码` 执行，且先完成第 2 步。脚本默认值已与报告一致；这里把关键超参显式写出。每组会生成 `runs/<目录名>/weights/best.pt`（验证集 fitness 最优）、`last.pt`、`results.csv`、训练曲线与混淆矩阵等。**随课程附件的本地 `runs/` 已含本次正式六组结果；重新执行同名训练会因 `exist_ok=False` 拒绝覆盖。** 若要从头复现，请先备份移走自己的旧 run，或改用新的 `--run` 名称。

~~~bat
rem E0 基线，group，seed0
%PY% code\train_yolo.py --run E0_base_group --epochs 100 --batch 16 --workers 2 --seed 0
rem E1 +P2，group，seed0
%PY% code\train_yolo.py --run E1_p2_group --p2 --epochs 100 --batch 16 --workers 2 --seed 0
rem E2 +Shape-IoU，group，seed0
%PY% code\train_yolo.py --run E2_shapeiou_group --shape-iou --epochs 100 --batch 16 --workers 2 --seed 0
rem E3 P2+Shape-IoU，group，seed0
%PY% code\train_yolo.py --run E3_p2_shapeiou_group --p2 --shape-iou --epochs 100 --batch 16 --workers 2 --seed 0
rem E4 随机划分基线，泄漏对照，seed0
%PY% code\train_yolo.py --run E4_base_random --data data/pcb/pcb_random.yaml --epochs 100 --batch 16 --workers 2 --seed 0
rem E5 与 E3 相同配置，仅改种子为 1
%PY% code\train_yolo.py --run E5_p2_shapeiou_s1 --p2 --shape-iou --epochs 100 --batch 16 --workers 2 --seed 1
~~~

`train_yolo.py` 内部：默认读取随仓库 `weights/yolov8n.pt`；`--p2` 用 `code/yolov8n-p2.yaml` 建模型并加载预训练权重，否则直接 `YOLO(预训练权重)`；`--shape-iou` 在训练前把 `ultralytics.utils.loss.bbox_iou` 单目标替换为 `shape_iou_loss.shape_iou`；SGD、AMP、deterministic=True、cos_lr=False、val=True、save=True、plots=True、exist_ok=False；project 为根目录 `runs`。Windows 下将进程优先级设为 High，避免后台启动被降速。可用 `--pretrained` 指定其他初始化权重；不建议关闭 deterministic/amp，否则不保证与报告设置一致。

### 4.1 E5 暂停与原生续训（本次实际过程）

E5 在完成 **52/100 epoch** 后暂停，完整 checkpoint 为 `runs/E5_p2_shapeiou_s1/weights/last.pt`，并以 `paused_20261230_173615_epoch52.pt` 备份（SHA-256 `84d7bef9216e11b518ae1a76f7955525ca1c2ccd88acd117954528e697fa0512`）；暂停前 CSV 训练计时为 4,960.88 s，记录在 `pause_history.json`。2026-12-30 19:06 起通过 `08R_resume_E5.cmd` 续训，20:23 完成到 100 epoch（状态仍归入 `08_train_E5` 的 `completed`）。

`train_yolo.py --resume-from <last.pt>` 的流程：先校验 checkpoint 含 optimizer / EMA / scaler / epoch / best_fitness 且未完成全部 epoch，核对保存的训练参数与 `--p2` 架构一致；先打 Shape-IoU 补丁，再执行 `YOLO(last.pt).train(resume=True)`，由 Ultralytics 原生恢复优化器动量/状态、EMA、AMP scaler、已完成 epoch、学习率调度与 best_fitness。等价的直接命令为：

~~~bat
%PY% code\train_yolo.py --run E5_p2_shapeiou_s1 --p2 --shape-iou --seed 1 --resume-from runs\E5_p2_shapeiou_s1\weights\last.pt
~~~

两点口径：① 原生 resume 的续训段 CSV `time` 从零开始，故 E5 累计训练时间 = 暂停前 4,960.88 s + 续训段最终 CSV 4,550.78 s = **9,511.66 s**，`build_formal_assets.py` 会自动累加 `prior_resumed_segments_elapsed_seconds`；② 原生 resume 不保存数据加载器的 Python 随机数状态，剩余 epoch 的随机增强顺序不保证与“从未中断”逐样本相同，但网络/优化器/EMA 状态连续，结果仍属于本次正式 E5（seed=1）。

## 5. 测试集评估

每条训练结束后，用对应权重评估。E0–E3、E5 使用默认 `data/pcb/pcb_group.yaml`；E4 必须显式传自己的随机划分。`--out` 必填；`--name` 控制 `results/val_runs/<name>` 下的评估目录名；本次正式 E3 另加 `--plots` 保存 PR/F1 曲线。

~~~bat
%PY% code\eval_test.py --weights runs\E0_base_group\weights\best.pt --out results\E0_base_group_test.json --name E0_test
%PY% code\eval_test.py --weights runs\E1_p2_group\weights\best.pt --out results\E1_p2_group_test.json --name E1_test
%PY% code\eval_test.py --weights runs\E2_shapeiou_group\weights\best.pt --out results\E2_shapeiou_group_test.json --name E2_test
%PY% code\eval_test.py --weights runs\E3_p2_shapeiou_group\weights\best.pt --out results\E3_p2_shapeiou_group_test.json --name E3_test --plots
%PY% code\eval_test.py --weights runs\E4_base_random\weights\best.pt --data data/pcb/pcb_random.yaml --out results\E4_base_random_test.json --name E4_test
%PY% code\eval_test.py --weights runs\E5_p2_shapeiou_s1\weights\best.pt --out results\E5_p2_shapeiou_s1_test.json --name E5_test
~~~

`eval_test.py` 用 `YOLO(weights).val(split=test, imgsz=640, batch=16, device=0, workers=0, plots=False/True)` 调用 Ultralytics 官方验证器；JSON 包含 `weights`、`data`、`split`、`imgsz`、`mAP50`、`mAP50_95`、`mp`（宏平均 P）、`mr`（宏平均 R）、`per_class` 的 `P/R/AP50/AP50_95`，以及混淆矩阵原始值（`[预测,真实]`，解读前须转置）。终端以 `WROTE <out> mAP50 ... mAP50_95 ...` 结束；评测过程不修改权重。本次六组评估均可由上述命令独立复跑，表值以本次新 JSON 为准。

## 6. 模型复杂度与速度基准

六组权重准备好后运行：

~~~bat
%PY% code\benchmark.py --device 0 --imgsz 640 --limit 200
~~~

`benchmark.py` 默认依次测 E0–E5（`--runs` 可指定名单）；仅读取 group test 清单前 `--limit` 张图；对每个 run 取 `YOLO(weights)`，统计 `get_flops` 的 GFLOPs、参数量、权重文件 MB，并在 GPU 预热后测推理单图平均毫秒数与 FPS；结果写 `results/benchmark.json`。**本次最新实测**见上方“新 benchmark”表：基线均值约 1.83 ms / 545.9 FPS，P2 版均值约 3.39 ms / 295.3 FPS；与旧归档数字接近的是结构固有的 GFLOPs/参数量，延迟与 FPS 允许有小幅波动。

## 7. 常见问题

- **uv 报 No virtual environment found**：`uv pip install` 缺少 `--python`；用 `--python .\pcb_venv\Scripts\python.exe` 或先激活，不要误装 `--system`。安装成功但日志有 `Failed to hardlink files; falling back to full copy` 只是缓存硬链接回退，不影响功能。
- **`eval_test.py` 报 the following arguments are required: --out**：评估必须给输出 JSON 路径，例如 `--out results\E3_p2_shapeiou_group_test.json`；训练权重路径必须确实存在，清理后的工作区或新克隆仓库没有训练好的 `best.pt`，需先训练。
- **数据路径含中文**：新脚本用 `pathlib` 和 `__file__` 定位，已在含中文的课程路径下完成本次全部正式重跑。旧版硬编码 `pcb_work` 的脚本仅是历史实验过程，不再作为入口。Ultralytics 读取 txt 路径列表要求绝对路径，因此 `make_splits.py` 写绝对路径清单；移动工程后需重跑它。
- **Windows DataLoader / shared memory 或内存报错**：不要用 `workers=8`（曾遇子进程 import torch 时 `shm.dll` WinError 1114）；本次正式六组均以 `workers=2` 完成。若同时开有较多程序导致可用内存不足，可能出现 CUDA OOM / cv2 Insufficient memory，请先释放内存；不要把为诊断临时降低 batch/workers/epochs 的数值混入正式指标。
- **任务启动器**：常规任务再次双击只显示已完成，不重训/覆盖；**例外是 `02_make_splits.cmd` 可重复真实运行**（见 2.3）。E5 若再次中断，双击 `08R_resume_E5.cmd` 从最新 `last.pt` 继续；不要点 `08_train_E5.cmd` 从头开始。详细顺序与产物说明见 [`run_tasks/README_逐任务运行.md`](run_tasks/README_逐任务运行.md)。
- **想核对环境、类别统计或损失实现**：分别运行 `code\env_report.py`、`code\data_stats.py`、`code\verify_shapeiou.py`。

## 8. 正式重跑实测记录与证据（formal_20261228）

| 项目 | 本次正式结果 |
|---|---|
| `00_preflight` | 退出码 0；pcb_venv 环境校验与 Shape-IoU 三种 scale 数值对照通过；旧诊断已移入归档 |
| `01_prepare_dataset` | 退出码 0；从原始 VOC 重新生成 10,668 图 / 21,664 框 / 6 类，0 异常名称、0 缺失标注 |
| `02_make_splits` | 首次成功输出 group 8,536/1,064/1,068 图、random 8,534/1,067/1,067 图；后续干净重跑及用户再次运行均 exit 0，十份输出逐字节一致 |
| `verify_shapeiou.py` | exit 0；scale 0/0.5/1.0 对官方参考最大误差 0.0，`IDENTICAL` |
| `03–08` 六组正式训练 | 六组均完成 100 epoch；best epoch 依次 41 / 41 / 24 / 37 / 100 / 31；E5 由 52 epoch 原生续训至 100；六组 CSV 计时合计 46,326.67 s（约 12.87 h，不含暂停间隔） |
| `09–14` 六组测试评估 | 六组均 exit 0，用本次训练的新 `best.pt`；P/R/mAP50/mAP50-95、逐类 AP 与混淆矩阵见 `results/*_test.json`；总体结果见上表 |
| `15_benchmark` | exit 0（17.8 s）；六组新权重参数量、GFLOPs、权重大小、200 图延迟/FPS 写入 `results/benchmark.json`，见上表 |
| `16_build_formal_assets` | 2026-12-30 20:29:43 成功（exit 0）；生成 `fig02_dataset_stats.png`、`fig09_training_curves.png`、`fig10_test_bars.png`、`fig11_confusion_e3.png`、`fig12_pr_e3.png`、`fig13_qualitative.png`、`manifest.json` 与 `formal_results.md` |
| 真实窗口截图 | `logs/formal_20261228/screenshots/*.png` 由可见窗口屏幕像素直接捕获，未裁剪/绘制/拼接；任务16首次完成时 187 张，22:09 干净重跑 02 新增 1 张后重建 manifest，登记 **188 张**；22:14–15 用户再次运行 02 又新增 start/complete 2 张，截至 2026-12-31 目录实际为 **190 张**（最新 2 张尚未纳入 22:10 生成的 manifest） |
| 最终报告（仅本地，2026-12-31 只读核对） | 26 个物理页、14 张表、13 个 inline 图片；表头无蓝色底纹；前置 4 页不显示页码，正文自“1 任务概述”所在页页脚显示第 1–22 页，目录已更新；测试数值为本次正式重跑结果 |

**结果与证据所在（均在本地课程附件，公开仓库不含）：**

- 原始新输出：`runs/<run>/results.csv`、`runs/<run>/weights/best.pt`、`results/<run>_test.json`、`results/benchmark.json`。
- 本次汇总：`figures/formal/formal_20261228/manifest.json`（`built_at` 2026-12-30 22:10:17，含训练、测试、逐类、混淆矩阵、benchmark、图表哈希与已登记截图 SHA-256）和 `formal_results.md`。
- 过程证据：`logs/formal_20261228/status/*.json`（各任务状态、耗时、退出码）、`logs/formal_20261228/logs/*.log`（终端输出）与 `logs/formal_20261228/screenshots/`（真实截图与 `_capture.log`）。
- 报告图件素材口径：图1为 draw.io 可编辑重绘版；本次正式素材包括新数据统计图、正式任务真实窗口截图、新训练曲线、六组测试柱图、修正方向后的 E3 混淆矩阵、PR 曲线与 E0/E3 定性对比。定性图仅两幅各含 3 个 open_circuit 的样例，E0 与 E3 均检出 3/3，置信度互有高低，不能据此称 E3 全面更优。报告由用户在本地继续维护，具体图号、选图与版式以最终文件为准。

本说明的最终数值以 2026-12-30 正式重跑 `formal_20261228` 的新输出为准；此前旧归档、旧诊断冒烟和归档权重复评不再作为当前结果。公开仓库仅托管适合公开的源代码、配置、初始化权重、图1源文件、启动器与说明。

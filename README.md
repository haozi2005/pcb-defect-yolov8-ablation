# 面向小目标的 PCB 缺陷检测改进——YOLOv8 的 P2 检测头与 Shape-IoU 消融实验

课程《机器学习与深度学习》期末报告（G6 改进型）的**可复现代码与说明**。模型以 YOLOv8n 为基线，在 600×600 的 VOC_PCB 数据上比较 P2 小目标检测头、Shape-IoU 边界框损失、二者组合及随机划分对照。

仓库地址：<https://github.com/haozi2005/pcb-defect-yolov8-ablation>

> **复现范围和结果来源（请先读）**
>
> 截至 2026-12-28，报告表 7–表 11 的六组完整 100-epoch 测试指标和图 9–图 13 的结果图仍取自**原实验的归档记录**；2026-12-27 的冒烟只是诊断，不进入最终指标。六组正式 100-epoch **尚未**在新建 pcb_venv 中全部重训；没有把旧结果改写成新环境重训所得。若需要全部最终指标与图均由当前环境从头生成，可按下方 2026-12-28 新增的逐任务脚本重跑六组（RTX 4060 Laptop 8 GB 上预计合计约 19 小时）。
>
> **2026-12-28 更新：** (1) 报告图 1 已改为用 draw.io 32.8 制作的可编辑原生图，源码与导出件在 [docs/figures/](docs/figures/)，生成器为 `docs/figures/build_fig1_drawio.py`；新图按实际宽度缩放后的通道列出 P2–P5、新增 L16–18 红色支路、Detect 输入 [18,21,24,27] 与 34,000 anchor 点。(2) 新增 [run_tasks/](run_tasks/)：17 个双击启动的 `.cmd`、带状态/日志/防止误覆盖的 `run_task.ps1`、真实窗口截图助手 `capture_screen.ps1` 和中文说明 `README_逐任务运行.md`。正式脚本只使用 pcb_venv 从原始 VOC 数据重新生成新 data、六个新 run、新测试与 benchmark，并把真实窗口截图存入本地 logs；不会读取归档指标，亦不会自动改写报告。完整说明见该目录 README。(3) `code/eval_test.py` 新增可选 `--plots`，用于正式 E3 评估同时保存 PR/F1 曲线；`code/build_formal_assets.py` 仅从本次新输出生成图 2、图 9–13 候选和 `manifest.json` / `formal_results.md`。截至 2026-12-30 20:45，正式重跑 00–16 已全部完成，最终报告已整体更新为**本次正式重跑版**：六组均完成100 epoch（E5在52 epoch暂停后经 `08R_resume_E5.cmd` 原生续训）；六份新测试评估、benchmark、6张新图、manifest与187张真实窗口截图已生成在 `figures/formal/formal_20261228/`（E5总训练时间=暂停前4960.88s+续训段4550.78s=9511.66s）。最终 Word/PDF 为24页、§1–§8为第5–21页共17页；图1仍为 draw.io 可编辑重绘，图2–图13全部替换为本次新数据图表/真实任务截图，表2/7–11、附录A、摘要结论与§2–9中的旧指标及归因均已按新 manifest 重写。新测试：E0 97.76/50.86、E1 97.54/51.15、E2 97.27/50.91、E3 97.49/51.71、E4随机98.93/64.73、E5 96.90/49.78（mAP50/mAP50-95，%）。实际结果必须如实报告：E3仅mAP50-95较基线+0.86pt但mAP50略降，E5 seed=1降至49.78，模块提升不稳定；不能沿用旧归档的E1显著提升或最高结论。`build_formal_assets.py` 已修正混淆矩阵方向（Ultralytics原始为[预测,真实]，显示时转置为[真实,预测]并按真实类归一）、补充E4训练汇总及E5暂停前后累计时间。

## 实验设计

| Run | 训练目录名 | 划分 | P2 检测头 | Shape-IoU | 主要用途 |
|---|---|---|---|---|---|
| E0 | E0_base_group | group | 否 | 否 | 分组划分基线 |
| E1 | E1_p2_group | group | 是 | 否 | P2 单独增益 |
| E2 | E2_shapeiou_group | group | 否 | 是 | Shape-IoU 单独增益/代价 |
| E3 | E3_p2_shapeiou_group | group | 是 | 是 | 组合方案 |
| E4 | E4_base_random | random（seed 0） | 否 | 否 | 同板多版本泄漏对照 |
| E5 | E5_p2_shapeiou_s1 | group | 是 | 是 | E3 换数据顺序 seed=1 的敏感性 |

- 模型：YOLOv8n 基线 vs 加入 stride-4 的 P2 分支（配置文件 code/yolov8n-base.yaml、code/yolov8n-p2.yaml）。
- Shape-IoU：训练时将 ultralytics.utils.loss.bbox_iou 替换为 code/shape_iou_loss.py 的 shape_iou（scale=0.0）；实现与官方参考数值一致。
- 输入 640×640，batch 16，SGD（lr0=0.01、lrf=0.01、momentum=0.937、weight-decay=0.0005），warmup_epochs=3，最多 100 epochs，patience=100，close_mosaic=10，AMP=True，deterministic=True，workers=2。
- 预训练初始化权重：随仓库提供的官方 YOLOv8n（weights/yolov8n.pt，6,549,796 字节；SHA-256 f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36）。
- 重要：E4 的随机划分会让同一 PCB 板的不同版本同时出现在训练与测试中，指标明显偏高，只用于说明数据泄漏，不代表更好的泛化。

## 已归档的最终结果（原实验，非本次重训）

VOC_PCB 全量：10,668 张图、21,664 个框，6 类：missing_hole、mouse_bite、open_circuit、short、spur、spurious_copper。划分按类别和各缺陷所属板号分组；随机划分仅作对照。测试集 group 为 1,068 图 / 2,204 框（E0–E3、E5），random 为 1,067 图 / 2,191 框（E4）。

| Run | 测试 mAP@0.5 (%) | mAP@0.5:0.95 (%) |
|---|---:|---:|
| E0 基线 / group | 97.20 | 50.56 |
| E1 +P2 / group | 98.09 | 50.57 |
| E2 +Shape-IoU / group | 97.44 | 49.55 |
| E3 +P2+Shape-IoU / group | 97.45 | 51.13 |
| E4 基线 / random（泄漏对照） | 99.18 | 70.49 |
| E5 E3 / group，seed=1 | 97.30 | 50.87 |

新环境对归档 E3 best.pt 的复评得到 mAP50=0.9745295424、mAP50:0.95=0.5113240726，与原评估一致。这证明归档权重在当前环境可加载并复算，不等同于重新训练。归档训练权重、日志和图未全部放入公开仓库，可在课程备份 zip 的 05_实验与代码/runs、results、figures、logs 中查阅；运行本节命令会在本地重新生成自己的产物。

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
│  ├─ train_yolo.py              # 训练入口（--p2 / --shape-iou / --data / --seed 等）
│  ├─ eval_test.py               # 测试集指标、逐类指标与混淆矩阵 JSON（--plots 可另存曲线）
│  ├─ benchmark.py               # 参数量 / GFLOPs / 权重大小 / 推理延迟与 FPS
│  ├─ build_formal_assets.py     # 只读本次新输出，生成新图2/图9–13候选、manifest与结果清单
│  └─ yolov8n-{base,p2}.yaml     # 基线（3 个检测尺度）与 P2（4 个检测尺度）结构
├─ docs/figures/                 # 报告图1可编辑源码：build_fig1_drawio.py、fig1_yolov8n_p2.{drawio,png,svg,pdf}
├─ run_tasks/                    # 正式重跑逐任务启动器、真实窗口截图助手、状态面板与中文说明
├─ data/pcb/                     # 生成物，被 .gitignore 排除；随课程附件提供
│  ├─ images/  labels/           # 10,668 对 YOLO 图像与标签
│  ├─ pcb_group.yaml  pcb_random.yaml
│  ├─ splits/                    # group|random × train|val|test 清单、split_summary.json、group_assignments.txt
│  └─ prepare_summary.json
├─ weights/yolov8n.pt            # 仅初始化权重，不是训练后的 best.pt
├─ refs/                         # Shape-IoU 官方参考文本/论文
├─ runs/                         # 本地生成（Git 忽略）；每个 run 的 weights、results.csv、曲线
├─ results/                      # 本地生成（Git 忽略）；评估 JSON、benchmark.json、val_runs
├─ logs/                         # 本地生成（Git 忽略）；逐任务状态、stdout/stderr、真实窗口截图
├─ figures/formal/<tag>/         # 本地新正式资产与截图清单（Git 忽略），不混用旧归档
├─ requirements.txt              # 当前 pcb_venv 的完整锁定依赖（42 行）
├─ NOTICE.md                     # 第三方组件与数据归属
├─ LICENSE                       # GNU AGPL v3（见 NOTICE.md）
└─ README.md
~~~

完整课程附件工作区的外层还有 01_课程要求、02_参考文献、03_数据集、04_最终报告、06_环境搭建/pcb_venv、09_归档。公开仓库不包含原始 VOC 数据、生成图像/标签、虚拟环境和课程报告等大文件或个人材料。

## 1. 环境搭建

实测环境：Windows 11，Python 3.12.14，PyTorch 2.8.0+cu128，torchvision 0.23.0+cu128，Ultralytics 8.4.152，NVIDIA GeForce RTX 4060 Laptop GPU（8 GiB 显存，CUDA 可用）。也需要 [uv](https://docs.astral.sh/uv/)（实际使用 0.12.15）与 NVIDIA CUDA 驱动。以下为 Windows cmd 语法。

### 1.1 课程附件已带 pcb_venv：直接使用

~~~bat
cd /d "D:\Machine Learning\课程报告\05_实验与代码"
set "PY=..\06_环境搭建\pcb_venv\Scripts\python.exe"
%PY% --version
%PY% code\env_report.py
~~~

%PY% --version 应显示 Python 3.12.14；env_report.py 应显示 PyTorch 2.8.0+cu128、Ultraly 8.4.152、CUDA True、GPU NVIDIA GeForce RTX 4060 Laptop GPU、VRAM 8.00 GiB。若路径不同，把 PY 改成自己的 python.exe；也可从 06_环境搭建 用 ..\06_环境搭建\pcb_venv\Scripts\activate.bat 激活。不要用系统 python 代替，系统 Python 未安装 torch/ultralytics。课程序号目录含中文，请保留引号。

### 1.2 从零重建 pcb_venv（与报告 §6 一致）

在 06_环境搭建 目录执行：先建虚拟环境，再显式 --python 指向它；否则 uv pip install 可能报 No virtual environment found。

~~~bat
cd /d "D:\Machine Learning\课程报告\06_环境搭建"
uv venv --python 3.12.14 pcb_venv
uv pip install --python .\pcb_venv\Scripts\python.exe torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .\pcb_venv\Scripts\python.exe ultralytics==8.4.152 matplotlib pillow pyyaml
~~~

随后从 05_实验与代码 按 1.1 验证。全部传递依赖的精确版本见 requirements.txt；本工作区 pcb_venv 已用 uv pip freeze 导出并离线 dry-run 核对（Checked 42 packages, Would make no changes）。公开仓库没有附带虚拟环境；外部克隆可在仓库根目录建 .venv，然后把 PY 改为 .venv\Scripts\python.exe。按锁定文件安装时，PyTorch cu128 版本可能还需额外索引：

~~~bat
uv venv --python 3.12.14 .venv
uv pip install --python .\.venv\Scripts\python.exe -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128
~~~

不同显卡/系统应选择与驱动兼容的 PyTorch；本文仅对上述实测环境负责。

## 2. 数据准备（在新环境独立重做并通过）

### 2.1 原始数据来源和放置

VOC_PCB 是 TDD-Net 作者发布的 PKU-Market-PCB 数据经数据增强扩展的公开版本，6 类缺陷、600×600 JPG 与 VOC XML。课程附件已解压在 03_数据集/VOC_PCB/VOC_PCB（含 JPEGImages、Annotations）；原始压缩包不随 GitHub 分发。外部复现请从论文/作者公开渠道获取 VOC_PCB 并解压到 data/pcb/raw/VOC_PCB/VOC_PCB（或 data/VOC_PCB/VOC_PCB），目录下直接包含 JPEGImages 与 Annotations。也可显式 --src 或环境变量 PCB_VOC_DIR 指定位置。数据版权归原作者，使用请引用 TDD-Net（Ding R, Dai L, Li G, et al. CAAI Transactions on Intelligence Technology, 2019, 4(2):110–116）。

### 2.2 转换与统计

保持从 05_实验与代码（仓库根目录）运行；脚本通过自身位置定位工程根，不要求 D:\...\pcb_work junction，也不依赖盘符。

~~~bat
%PY% code\prepare_dataset.py
%PY% code\data_stats.py
~~~

- prepare_dataset.py：读取 JPEGImages 与同名 XML；VOC 的 1-based inclusive 角点坐标转 YOLO 归一化 cx/cy/w/h（左上角减 1，右下角不变，裁剪至图像内，6 位小数）；只保留 6 类有效缺陷。输出 data/pcb/images（优先硬链接，失败则复制）、labels、prepare_summary.json 以及 data/pcb/pcb_group.yaml、pcb_random.yaml。它不再预写 splits，划分统一由下一步覆盖。
- 实测输出：Images 10668，Annotations 10668，Boxes 21664，bad names 0，missing ann 0；各类框数 missing_hole 3612、mouse_bite 3684、open_circuit 3548、short 3508、spur 3636、spurious_copper 3676；20 块板、120 个「类别×板号」组；max(w,h)<32 的小框约占 38.6%。
- data_stats.py：读生成的 labels 统计并输出 DATA 路径、Images 10668、Annotations 10668、Boxes 21664 及上表。若报 VOC_PCB not found，检查目录层级或传 --src。

### 2.3 划分

~~~bat
%PY% code\make_splits.py
~~~

- group：按缺陷类别与板号（01–20）分组，整个组只能落在一个 split；每类穷举 val 选 2 块板、test 选 2 块板，使该类别 val/test 框数之和最接近总量 10%，再拼成全类 split。写 group_assignments.txt。
- random：Python random.Random(0) 全样本 shuffle，前 8534 train、接着 1067 val、余下 1067 test；与 group 共用同一样本池，用来复现泄漏对照。
- 两套划分写入 data/pcb/splits/{group,random}_{train,val,test}.txt（每行用绝对路径指向转换后图像，便于 Ultralytics 定位同名标签）、update yaml 的 path/train/val/test/nc/names，生成 split_summary.json 和 splits/*_stats.txt。
- 实测组划分：train 8536 图/17284 框，val 1064 图/2176 框，test 1068 图/2204 框；随机划分：train 8534 图/17339 框，val 1067 图/2134 框，test 1067 图/2191 框。重做后的两套 split 文件名清单、顺序及 group 分配、全部 10668 份标签与原实验归档逐项一致。
- 不同机器若把仓库移到其他路径，请重新运行 make_splits.py，使 split 清单指向新位置；不要把本机的 splits/data yaml 直接搬走。生成物含绝对路径，因此不提交 Git。

## 3. 训练前自检

~~~bat
%PY% code\verify_shapeiou.py
~~~

实测 scale=0.0/0.5/1.0 时与官方参考实现的最大绝对误差均为 0.0；xyxy 与 xywh 输入转换差为 1e-5 量级，输出有限，最终打印 IDENTICAL。详见 code/shape_iou_loss.py 文件头的官方出处说明与 refs。

## 4. 六组实验命令

以下均从仓库根目录 05_实验与代码 执行，且先完成第 2 步。脚本默认值已与表一致；这里把关键超参显式写出。每组会生成 runs/<目录名>/weights/best.pt（验证集 fitness 最优）、last.pt、results.csv、训练曲线与混淆矩阵等。若目录已存在，请先备份移走或改用新 --run 名称，避免覆盖自己的结果。建议先跑一条 1-epoch 冒烟确认 GPU，再重跑正式实验（冒烟用独立 --run 名，且不计入最终指标）。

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

train_yolo.py 内部：默认读取随仓库 weights/yolov8n.pt；--p2 用 code/yolov8n-p2.yaml 建模型并 load 预训练权重，否则直接 YOLO(预训练)；--shape-iou 在训练前将 ultralytics.utils.loss.bbox_iou 单目标替换为 shape_iou_loss.shape_iou；SGD、AMP、deterministic=True、cos_lr=False、val=True、save=True、plots=True、exist_ok=False；project 为根目录 runs。Windows 下将进程优先级设为 High，避免本机后台运行被降速。可用 --pretrained 指定其他初始化权重；不建议关闭 deterministic/amp，否则不保证与报告设置一致。

训练冒烟实测：在新 pcb_venv 中 E3 配置（--p2 --shape-iou --epochs 1 --batch 16 --workers 2 --seed 0）端到端完成，耗时约 200.7 秒并正常保存输出；日志中 P2 融合模型约 2.92M 参数。该次训练仅用于验证链路，已从交付工作区清理，不代表报告最终六组结果。

**2026-12-27 本机 PowerShell 实拍补充记录。** 为给课程报告提供真实本机终端画面，重新在可见的 Windows Terminal（PowerShell 5.1，1734×927）中用新 pcb_venv 运行并直接抓取窗口，未绘制、拼接或重排任何终端内容。截图的逐张 SHA-256、时间和对应命令见课程附件 05_实验与代码/figures/powershell_real/README.md；这些 PNG 与 runs/、results/ 属本地产物，不提交 GitHub。

- make_splits.py 真实完整输出：stems 10668，每类板号分配及 group/random 三个 split 的图片数、框数、每类框数、DONE 与 2026-12-24 归档一致；实际截图 SHA-256 aeab1397…。
- 训练冒烟（--run repro_live_smoke_20261227_b4w0 --p2 --shape-iou --epochs 1 --batch 4 --workers 0 --seed 0）：本次主机后台程序较多、可用内存较低，先用 batch=16 时触发 CUDA OOM 自动降 batch 后主机 MemoryError，再用 batch=8、workers=2 时 OpenCV 增广内存不足；两次失败产物已清理。改用 batch=4、workers=0 后真实完成 1 epoch：2134/2134 batch，训练 9:39；results.csv 记 time=617.367s，终端 TRAIN_DONE seconds 682.2（含验证和保存）。训练末 box/cls/dfl=2.615/3.892/2.446，模型对 val 的自身验证 P=0.684、R=0.680、mAP50=0.721、mAP50-95=0.294，并保存 weights/best.pt、last.pt（各约6.3MB）。这是单 epoch、缩小批量的诊断，不是正式 E3；不得将它的指标填入表8或与正式结果比较。产物保留在 runs/repro_live_smoke_20261227_b4w0/，Git 忽略。
- 归档 E3 best.pt 仅恢复到 runs/E3_archived_eval/weights/best.pt，SHA-256 c2916e3293486faea419c5633fb7043136537fa72a10e952751188a5e48fac4d。用新环境真实复评（test，1068图2204框，640）输出 results/E3_archive_reeval_20261227.json：mAP50=0.9745295424、mAP50-95=0.5113240726、mp=0.9654339157、mr=0.9685634067；界面四舍五入为0.965/0.969/0.975/0.511（P/R/mAP50/mAP50-95）。这只是归档权重复算，不是新训练。
- 依赖的 Ultralytics 首次 AMP 自检需要下载辅助 yolo26n.pt（不用于训练）；本次网络重试后成功，之后已从 weights/ 移走该辅助文件，只保留初始化 yolov8n.pt。网络错误和上述两次失败不属于实验最终结果。

## 5. 测试集评估

每条训练结束后，用对应权重评估。E0–E3、E5 使用默认 data/pcb/pcb_group.yaml；E4 必须显式传自己的随机划分。--out 必填；--name 只控制 results/val_runs 下的临时评估目录名。

~~~bat
%PY% code\eval_test.py --weights runs\E0_base_group\weights\best.pt --out results\E0_base_group_test.json --name E0_test
%PY% code\eval_test.py --weights runs\E1_p2_group\weights\best.pt --out results\E1_p2_group_test.json --name E1_test
%PY% code\eval_test.py --weights runs\E2_shapeiou_group\weights\best.pt --out results\E2_shapeiou_group_test.json --name E2_test
%PY% code\eval_test.py --weights runs\E3_p2_shapeiou_group\weights\best.pt --out results\E3_p2_shapeiou_group_test.json --name E3_test
%PY% code\eval_test.py --weights runs\E4_base_random\weights\best.pt --data data/pcb/pcb_random.yaml --out results\E4_base_random_test.json --name E4_test
%PY% code\eval_test.py --weights runs\E5_p2_shapeiou_s1\weights\best.pt --out results\E5_p2_shapeiou_s1_test.json --name E5_test
~~~

eval_test.py 用 YOLO(weights).val(split=test, imgsz=640, batch=16, device=0, workers=0, plots=False) 调用 Ultralytics 官方验证器；JSON 包含 weights、data、split、imgsz、mAP50、mAP50_95、mp（宏平均 P）、mr（宏平均 R）、per_class 的 P/R/AP50/AP50_95，以及混淆矩阵。终端以 WROTE <out> mAP50 ... mAP50_95 ... 结束；耗时取决于 GPU。评测过程不修改权重。

## 6. 模型复杂度与速度基准

六组权重准备好后运行：

~~~bat
%PY% code\benchmark.py --device 0 --imgsz 640 --limit 200
~~~

benchmark.py 默认依次测 E0–E5（--runs 可指定名单）；仅读取 group test 清单前 --limit 张图；对每个 run 取 YOLO(weights)，统计 get_flops 的 GFLOPs、参数量、权重文件 MB，并在 GPU 预热后测推理单图平均毫秒数与 FPS；结果写 results/benchmark.json。报告归档值：基线 3,012,018 参数、8.197 GFLOPs、5.99 MB、1.83 ms、548 FPS；P2 结构 2,927,352 参数、12.363 GFLOPs、6.02 MB、3.40 ms、294 FPS（RTX 4060 Laptop 8GB，batch1、640，Ultralytics 计时；见报告 §10 表与归档 benchmark.json）。延迟和 FPS 随驱动、功耗、后台负载变化，重测允许有小幅波动。

## 7. 常见问题

- **uv 报 No virtual environment found**：uv pip install 缺少 --python；用 --python .\pcb_venv\Scripts\python.exe 或先激活，不要误装 --system。安装成功但日志有 Failed to hardlink files; falling back to full copy 只是缓存硬链接回退，不影响功能。
- **eval_test.py 报 the following arguments are required: --out**：评估必须给输出 JSON 路径，例如 --out results\E3_p2_shapeiou_group_test.json；训练权重路径必须确实存在，清理后的工作区或新克隆仓库没有训练好的 best.pt，需先训练。
- **数据路径含中文**：新脚本用 pathlib 和 __file__ 定位，已在含中文的课程路径实测。旧版硬编码 pcb_work 的脚本仅是历史实验过程，不再作为入口；若历史上出现过路径兼容问题，可设置环境变量 PCB_ROOT 指向仓库的纯 ASCII 副本/联接，或直接用当前版本。
- **Windows DataLoader / shared memory 或内存报错**：16 GB 机器空闲时 8 GB 显存 batch=16、imgsz=640、workers=2 曾实测可运行；不要用 workers=8，曾遇 shm.dll WinError 1114。若同时开有较多其他程序导致可用内存不足，可出现 CUDA OOM / cv2 Insufficient memory；正式六组仍应以表3配置在空闲主机重跑，不要拿为冒烟临时降低 batch/workers 的数值充当正式指标。
- **想核对环境或类别统计**：分别运行 code\env_report.py、code\data_stats.py；想确认 Shape-IoU 未写错，运行 code\verify_shapeiou.py。

## 8. 复现实验记录（2026-12-24，student-local）

| 项目 | 结果 |
|---|---|
| pcb_venv 依赖冻结和离线核对 | 42 个包完全匹配，Would make no changes |
| env_report.py | Python 3.12.14 / torch 2.8.0+cu128 / Ultralytics 8.4.152 / CUDA True / RTX 4060 Laptop 8 GiB |
| prepare_dataset.py | exit 0；10668 图、21664 框、0 异常名称；与归档标签逐文件对照 10668 份一致 |
| make_splits.py | exit 0；group 8536/1064/1068，random 8534/1067/1067；清单与顺序及组分配与归档一致 |
| verify_shapeiou.py | exit 0；scale 0/0.5/1.0 对官方参考最大误差 0.0，IDENTICAL |
| 1-epoch E3 冒烟 | exit 0；P2+Shape-IoU 链路真实完成，仅诊断，不计最终指标 |
| 归档 E3 best.pt 测试复评 | mAP50 0.9745295424，mAP50:0.95 0.5113240726，与原评估一致；验证加载和评估接口 |
| 六组 100-epoch 在新 venv 全量重训 | 未执行；报告最终表格与曲线仍标注为归档记录，须重跑才可称为新环境重训结果 |

本说明与报告中的数值按归档结果和上述实测如实区分。完整实验环境、数据、代码与报告均随课程附件提交；公开仓库仅托管适合公开的源代码、配置和说明。

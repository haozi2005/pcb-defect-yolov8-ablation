# 第三方组件、数据与许可说明

本项目是课程实验的源码与复现说明，不是 Ultralytics 官方发布。除本说明列出的第三方部分外，仓库内为课程实验编写的脚本、配置修改与文档以 GNU Affero General Public License v3.0（AGPL-3.0）提供，全文见 LICENSE。选择该许可与所依赖的 Ultralytics YOLOv8 的 AGPL-3.0 条件保持一致；如再分发或提供网络服务，请自行遵守 AGPL 及下列第三方条款。原始作者保留各自权利，本说明不改变任何第三方许可。

## Ultralytics YOLOv8

- 组件：ultralytics==8.4.152；YOLOv8n 预训练初始化权重 weights/yolov8n.pt；code/yolov8n-base.yaml、code/yolov8n-p2.yaml 基于 Ultralytics 提供的 YOLOv8 配置修改（P2 版本加入 stride-4 检测分支，nc=6）。
- 许可：AGPL-3.0，见 LICENSE 与 https://github.com/ultralytics/ultralytics/blob/main/LICENSE 。官网 https://ultralytics.com/license 。官方仓库 https://github.com/ultralytics/ultralytics 。
- 用途：作为训练、验证、模型结构构建与指标计算框架；预训练权重仅用于初始化。对于 AGPL 或其他适用许可，请以其官方发布为准。若用于闭源或商业分发，请咨询权利方关于商用许可的要求。
- 文档引用：Jocher G, Chaurasia A, Qiu J. Ultralytics YOLOv8. https://github.com/ultralytics/ultralytics .

## Shape-IoU

- 论文：Zhang H, Zhang S. Shape-IoU: More accurate metric considering bounding box shape and scale. arXiv:2312.17663, 2023. https://arxiv.org/abs/2312.17663 。
- 参考实现：https://github.com/malagoutou/Shape-IoU/blob/main/shapeiou.py ；code/shape_iou_loss.py 是按论文/官方参考移植的 PyTorch 损失函数，参数 scale=0.0、theta=4、权重 omega=0.5，用于替换 ultralytics.utils.loss.bbox_iou。其算法与参考代码权利归原作者；仓库不另行声称拥有这些算法或参考代码，也不对参考仓库的许可作额外保证。refs/ 中的论文/参考文本仅供学术引用与核验，版权归原作者或出版方。

## PyTorch、torchvision 及其他依赖

- PyTorch 2.8.0+cu128、torchvision 0.23.0+cu128 及 requirements.txt 列出的依赖由各自项目按各自许可发布（例如 PyTorch 采用 BSD 风格许可；其余包请查阅安装发行版中的 license 元数据）。本仓库不重分发虚拟环境或这些软件包，仅给出固定版本清单以利于复现。
- 完整第三方许可文本通常位于对应发行包的 .dist-info/licenses/ 或网站；本仓库仅直接包含 Ultralytics 的 AGPL-3.0 全文，不将其他项目的代码冒充本作者原创。

## 数据集

- 本仓库不分发 VOC_PCB 原始图像、标注或由它们生成的图像/标签/划分文件。数据集为 PKU-Market-PCB 的公开衍生版本，涉及 TDD-Net：Ding R, Dai L, Li G, et al. TDD-Net: A tiny defect detection network for printed circuit boards. CAAI Transactions on Intelligence Technology, 2019, 4(2):110–116. DOI:10.1049/trit.2019.0019 。
- 实验使用课程材料 VOC_PCB.zip 中的 10,668 张 600×600 图像与对应 VOC XML。请通过作者/课程等合法渠道取得原始数据并遵守其使用条款；引用论文不表示原作者认可本实验结论。报告指标来自原作者课程作业的归档实验记录，非官方基准榜单成绩。
- 论文、老师要求等课程参考文献不随公开代码仓分发，仅保留于个人课程附件，引用时应注明来源。

## 隐私与提交范围

公开仓库不包含课程报告、学生姓名与学号等个人材料、私有原始数据、虚拟环境、历史训练日志或归档训练权重。Git 提交身份使用 GitHub 用户名对应的 noreply 地址，避免公开个人邮箱。课程电子版报告与完整附件另行按学校要求提交。

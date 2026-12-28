# -*- coding: utf-8 -*-
"""Build the editable draw.io source for Figure 1 (YOLOv8n + P2 head).
Run: python docs/figures/build_fig1_drawio.py
Then export with D:/draw.io/draw.io.exe (see README.md).
"""
from pathlib import Path
import xml.etree.ElementTree as ET

def escape(value, quote=True):
    # ElementTree performs the single XML attribute escape on serialization.
    return value

OUT = Path(__file__).resolve().with_name("fig1_yolov8n_p2.drawio")
W, H = 1780, 1010
FONT = "Microsoft YaHei"
BLUE_F, BLUE_S, BLUE_T = "#E8F2FC", "#2F6FB0", "#163A5F"
GREEN_F, GREEN_S, GREEN_T = "#E8F6EF", "#2E8B67", "#14533C"
GOLD_F, GOLD_S, GOLD_T = "#FFF4D6", "#C98A16", "#6B4700"
RED_F, RED_S, RED_T = "#FDE8E7", "#C0392B", "#7F1D1D"
GRAY_F, GRAY_S, GRAY_T = "#F2F4F7", "#667085", "#1D2939"

mxfile = ET.Element("mxfile", host="Electron", modified="2026-12-28T20:30:00.000+08:00", agent="draw.io 32.8.0", version="32.8.0", type="device", pages="1")
diag = ET.SubElement(mxfile, "diagram", id="yolov8n-p2-fig1", name="图1 YOLOv8n + P2 检测层")
model = ET.SubElement(diag, "mxGraphModel", dx="1780", dy="1010", grid="1", gridSize="10", guides="1", tooltips="1", connect="1", arrows="1", fold="1", page="1", pageScale="1", pageWidth="1780", pageHeight="1010", background="#FFFFFF", math="0", shadow="0")
root = ET.SubElement(model, "root")
ET.SubElement(root, "mxCell", id="0")
ET.SubElement(root, "mxCell", id="1", parent="0")
_counter = [0]

def _geom(cell, x, y, w, h):
    g = ET.SubElement(cell, "mxGeometry", x=str(x), y=str(y), width=str(w), height=str(h))
    g.set("as", "geometry")

def node(cid, x, y, w, h, value, fill, stroke, font, fs=15, bold=False, shape="rounded=1;arcSize=16;", extra=""):
    style = (shape + "whiteSpace=wrap;html=1;fillColor=%s;strokeColor=%s;strokeWidth=2;fontColor=%s;"
             "fontFamily=%s;fontSize=%d;fontStyle=%d;align=center;verticalAlign=middle;spacing=6;shadow=0;%s" % (fill, stroke, font, FONT, fs, 1 if bold else 0, extra))
    c = ET.SubElement(root, "mxCell", id=cid, value=escape(value, quote=True), style=style, vertex="1", parent="1")
    _geom(c, x, y, w, h)

def text(cid, x, y, w, h, value, color="#172B4D", fs=16, bold=True, align="left"):
    style = ("text;html=1;strokeColor=none;fillColor=none;whiteSpace=wrap;rounded=0;fontFamily=%s;fontSize=%d;fontStyle=%d;fontColor=%s;align=%s;verticalAlign=middle;spacing=0;"
             % (FONT, fs, 1 if bold else 0, color, align))
    c = ET.SubElement(root, "mxCell", id=cid, value=escape(value, quote=True), style=style, vertex="1", parent="1")
    _geom(c, x, y, w, h)

def card(cid, x, y, w, h, value, fill="#FFFFFF", stroke="#AAB7C4", fs=14, valign="top", spacing=12):
    style = ("rounded=1;arcSize=10;whiteSpace=wrap;html=1;fillColor=%s;strokeColor=%s;strokeWidth=1.4;fontColor=#243447;fontFamily=%s;fontSize=%d;fontStyle=0;align=left;verticalAlign=%s;spacing=%d;shadow=0;"
             % (fill, stroke, FONT, fs, valign, spacing))
    c = ET.SubElement(root, "mxCell", id=cid, value=escape(value, quote=True), style=style, vertex="1", parent="1")
    _geom(c, x, y, w, h)

def edge(cid, src, dst, color, ex, ey, nx, ny, width=2.2, label="", dashed=False, label_color=None):
    style = ("edgeStyle=orthogonalEdgeStyle;rounded=1;orthogonalLoop=1;jettySize=auto;html=1;strokeColor=%s;strokeWidth=%s;endArrow=block;endFill=1;endSize=8;"
             "exitX=%s;exitY=%s;exitDx=0;exitDy=0;entryX=%s;entryY=%s;entryDx=0;entryDy=0;%s"
             % (color, width, ex, ey, nx, ny, "dashed=1;dashPattern=6 4;" if dashed else ""))
    if label:
        style += "fontFamily=%s;fontSize=13;fontStyle=1;fontColor=%s;labelBackgroundColor=#FFFFFF;" % (FONT, label_color or color)
    c = ET.SubElement(root, "mxCell", id=cid, value=label, style=style, edge="1", parent="1", source=src, target=dst)
    g = ET.SubElement(c, "mxGeometry", relative="1")
    g.set("as", "geometry")

# ---- soft stage bands ------------------------------------------------------
node("bg_backbone", 20, 20, 1340, 235, "", "#F5F9FE", "#B8CCE4", "#163A5F", shape="rounded=1;arcSize=5;", extra="dashed=1;dashPattern=7 5;strokeWidth=1.5;")
node("bg_neck", 20, 270, 1340, 395, "", "#F3FAF7", "#B5D9C8", "#14533C", shape="rounded=1;arcSize=5;", extra="dashed=1;dashPattern=7 5;strokeWidth=1.5;")
node("bg_head", 20, 680, 1340, 315, "", "#FFFBF2", "#EAD6A8", "#6B4700", shape="rounded=1;arcSize=5;", extra="dashed=1;dashPattern=7 5;strokeWidth=1.5;")
text("t_backbone", 38, 28, 820, 26, "① Backbone 主干网络｜逐级下采样，提取 P2–P5 多尺度特征", "#1F4E79", 16, True)
text("t_neck", 36, 277, 250, 26, "② Neck 颈部网络｜FPN + PAN", "#14533C", 16, True)
text("t_head", 36, 688, 420, 26, "③ Head 检测头｜四尺度密集预测", "#6B4700", 16, True)

# ---- backbone nodes --------------------------------------------------------
node("inp", 40, 98, 128, 116, "<b>输入图像</b><br>640 × 640 × 3", GRAY_F, GRAY_S, GRAY_T)
node("l0", 206, 98, 138, 116, "<b>L0 · Conv</b><br>3→16，k3，s2<br>320×320×16", BLUE_F, BLUE_S, BLUE_T)
node("l12", 382, 92, 186, 126, "<b>L1–2 · P2 特征</b><br>Conv 16→32，s2<br>C2f 32<br>160×160×32", BLUE_F, BLUE_S, BLUE_T)
node("l34", 606, 92, 186, 126, "<b>L3–4 · P3 特征</b><br>Conv 32→64，s2<br>C2f 64<br>80×80×64", BLUE_F, BLUE_S, BLUE_T)
node("l56", 830, 92, 186, 126, "<b>L5–6 · P4 特征</b><br>Conv 64→128，s2<br>C2f 128<br>40×40×128", BLUE_F, BLUE_S, BLUE_T)
node("l79", 1054, 92, 228, 126, "<b>L7–9 · P5 特征</b><br>Conv 128→256，s2<br>C2f 256 + SPPF<br>20×20×256", BLUE_F, BLUE_S, BLUE_T)

# ---- FPN top-down (right -> left) -----------------------------------------
node("f1", 850, 312, 260, 120, "<b>L10–12 · FPN-P4 融合</b><br>Upsample ×2 + Concat(P4 主干)<br>C2f → 40×40×128", GREEN_F, GREEN_S, GREEN_T)
node("f2", 570, 312, 260, 120, "<b>L13–15 · FPN-P3 融合</b><br>Upsample ×2 + Concat(P3 主干)<br>C2f → 80×80×64", GREEN_F, GREEN_S, GREEN_T)
node("f3", 280, 312, 260, 120, "<b>L16–18 · 新增 P2 检测支路</b><br>Upsample ×2 + Concat(主干 L2)<br>C2f → <b>160×160×32</b>", RED_F, RED_S, RED_T, extra="strokeWidth=3;")

# ---- PAN bottom-up (left -> right) ----------------------------------------
node("b1", 550, 532, 250, 118, "<b>L19–21 · PAN-P3 检测特征 ★</b><br>Conv 32→64 s2 + Concat(L15)<br>C2f → 80×80×64", GOLD_F, GOLD_S, GOLD_T)
node("b2", 825, 532, 250, 118, "<b>L22–24 · PAN-P4 检测特征 ★</b><br>Conv 64→128 s2 + Concat(L12)<br>C2f → 40×40×128", GOLD_F, GOLD_S, GOLD_T)
node("b3", 1100, 532, 250, 118, "<b>L25–27 · PAN-P5 检测特征 ★</b><br>Conv 128→256 s2 + Concat(L9)<br>C2f → 20×20×256", GOLD_F, GOLD_S, GOLD_T)

# ---- Detect head -----------------------------------------------------------
head_txt = ("<b>Detect（L28）｜Anchor-free 解耦检测头，nc = 6，输入层 [18, 21, 24, 27]</b><br>"
            "四尺度输入：P2/4 160² → 25,600　｜　P3/8 80² → 6,400　｜　P4/16 40² → 1,600　｜　P5/32 20² → 400　⇒　共 <b>34,000</b> 个 anchor 点<br>"
            "分类分支：预测 6 类置信度　+　回归分支：DFL 预测 4 个方向距离（4×16 bins）→ 解码边界框")
node("detect", 140, 746, 1200, 142, head_txt, "#17365D", "#0F243E", "#FFFFFF", fs=15, shape="rounded=1;arcSize=10;", extra="spacing=10;")
node("loss_note", 140, 908, 1200, 68,
     "<b>训练损失（仅训练阶段）</b>：分类 BCE + 边界框回归损失 + DFL。本报告把回归框重叠度量由 CIoU 替换为 <b>Shape-IoU</b>（scale=0，替换 bbox_iou）；它<b>不增加推理层、不改变检测结构</b>。",
     "#FFF3E0", "#E0A040", "#7A4100", fs=14, shape="rounded=1;arcSize=18;", extra="spacing=6;")

# ---- right sidebar ---------------------------------------------------------
summary = ("<b>模型摘要（改进后，640×640 输入）</b><br>"
           "输入 640×640×3　｜　类别数 nc = 6<br>"
           "检测尺度：P2/4、P3/8、P4/16、P5/32<br>"
           "anchor 点：25,600+6,400+1,600+400=<b>34,000</b><br>"
           "参数 2,927,352　｜　12.4 GFLOPs")
card("card_summary", 1385, 92, 370, 146, summary, fill="#F8FBFF", stroke="#7EA6D8", fs=14)
legend = ("<b>图例｜颜色对应的网络阶段</b><br>"
          "<font color='#2F6FB0'>■</font> <b>蓝色</b>：原 Backbone（L0–L9）<br>"
          "<font color='#2E8B67'>■</font> <b>绿色</b>：原 Neck 上采样 FPN 融合（L10–L15）<br>"
          "<font color='#C98A16'>■</font> <b>金色</b>：原 Neck 下采样 PAN 检测特征（L19–L27）<br>"
          "<font color='#C0392B'>■</font> <b>红色</b>：本报告新增 P2 检测支路（L16–L18 及 P2/4 输出）")
card("card_legend", 1385, 258, 370, 176, legend, fill="#FFFFFF", stroke="#94A3B8", fs=14, valign="middle")
changes = ("<b>相对 YOLOv8n 基线的结构变化</b><br>"
           "• Detect 输入：[P3, P4, P5] → <b>[P2, P3, P4, P5]</b><br>"
           "• 新增 stride-4 的 P2 小目标检测尺度<br>"
           "• anchor 点：8,400 → <b>34,000</b>（4.05 倍）<br>"
           "• 参数量：3,012,018 → <b>2,927,352</b>（−2.8%）<br>"
           "• 计算量：约 8.2 → <b>12.4 GFLOPs</b>（+50.8%）<br>"
           "• Shape-IoU 仅影响训练损失，不是新增网络层")
card("card_changes", 1385, 454, 370, 224, changes, fill="#F8FBFF", stroke="#7EA6D8", fs=14, valign="middle")
shape = ("<b>本报告的损失改进：Shape-IoU</b><br>"
         "• 将框回归度量由 CIoU 换为 Shape-IoU（scale=0）<br>"
         "• 按 GT 框形状与尺度加权中心偏移与形状差<br>"
         "• 仅改训练损失与梯度，不改前向网络或输出形状<br>"
         "• 与 P2 检测头正交，可单独消融或组合（E3）")
card("card_shape", 1385, 698, 370, 196, shape, fill="#FFF8EE", stroke="#E0A040", fs=14, valign="middle")

# ---- directed edges --------------------------------------------------------
def coord_in(nx, nw, cx): return (cx - nx) / float(nw)
# backbone horizontal sequential flow
edge("e_inp_l0", "inp", "l0", BLUE_S, 1, .5, 0, .5)
edge("e_l0_l12", "l0", "l12", BLUE_S, 1, .5, 0, .5)
edge("e_l12_l34", "l12", "l34", BLUE_S, 1, .5, 0, .5)
edge("e_l34_l56", "l34", "l56", BLUE_S, 1, .5, 0, .5)
edge("e_l56_l79", "l56", "l79", BLUE_S, 1, .5, 0, .5)
# top-down FPN path: P5 -> F1 -> F2 -> F3, plus lateral taps from P4/P3/P2
edge("e_p5_f1", "l79", "f1", GREEN_S, .5, 1, coord_in(850,260,1030), 0)
edge("e_p4_f1", "l56", "f1", GREEN_S, .5, 1, coord_in(850,260,923), 0)
edge("e_f1_f2", "f1", "f2", GREEN_S, 0, .5, 1, .5)
edge("e_p3_f2", "l34", "f2", GREEN_S, .5, 1, coord_in(570,260,699), 0)
edge("e_f2_f3", "f2", "f3", GREEN_S, 0, .5, 1, .5)
edge("e_p2_f3", "l12", "f3", RED_S, .5, 1, coord_in(280,260,475), 0, width=2.8)
# bottom-up PAN: F3 downsampled -> B1; F2 skip -> B1; B1->B2->B3 with skips from F1 and P5
edge("e_f3_b1", "f3", "b1", RED_S, .5, 1, coord_in(550,250,600), 0)
edge("e_f2_b1", "f2", "b1", GREEN_S, .5, 1, coord_in(550,250,700), 0)
edge("e_b1_b2", "b1", "b2", GOLD_S, 1, .5, 0, .5)
edge("e_f1_b2", "f1", "b2", GREEN_S, .5, 1, coord_in(825,250,980), 0)
edge("e_b2_b3", "b2", "b3", GOLD_S, 1, .5, 0, .5)
edge("e_p5_b3", "l79", "b3", BLUE_S, .5, 1, coord_in(1100,250,1168), 0)
# four detection scales into Detect
edge("e_f3_det", "f3", "detect", RED_S, .5, 1, coord_in(140,1200,410), 0, width=2.6, label="P2/4", label_color=RED_S)
edge("e_b1_det", "b1", "detect", GOLD_S, .5, 1, coord_in(140,1200,675), 0, width=2.6, label="P3/8")
edge("e_b2_det", "b2", "detect", GOLD_S, .5, 1, coord_in(140,1200,950), 0, width=2.6, label="P4/16")
edge("e_b3_det", "b3", "detect", GOLD_S, .5, 1, coord_in(140,1200,1225), 0, width=2.6, label="P5/32")

ET.indent(mxfile, space="  ")
xml = ET.tostring(mxfile, encoding="unicode")
OUT.write_text(xml, encoding="utf-8")
print("wrote", OUT, "bytes", len(xml.encode("utf-8")))

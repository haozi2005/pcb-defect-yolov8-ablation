# -*- coding: utf-8 -*-
"""Build NEW formal-run result charts and a machine-readable manifest.

Only reads fresh outputs produced by run_tasks for the given --tag; never uses
archived metrics/screenshots. It does NOT edit the Word/PDF report.
Run with the pcb_venv interpreter from the repository root:
    python code\build_formal_assets.py --tag formal_20261228
"""
from pathlib import Path
import argparse, csv, hashlib, json, math, shutil, sys, time
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

CODE = Path(__file__).resolve().parent
ROOT = CODE.parent
sys.path.insert(0, str(CODE))
CLS = ["missing_hole", "mouse_bite", "open_circuit", "short", "spur", "spurious_copper"]
CN = ["缺孔", "鼠咬", "断路", "短路", "毛刺", "多铜"]
RUNS = ["E0_base_group", "E1_p2_group", "E2_shapeiou_group", "E3_p2_shapeiou_group", "E4_base_random", "E5_p2_shapeiou_s1"]
SHORTS = ["E0", "E1", "E2", "E3", "E4", "E5"]
LAB = {"E0_base_group":"E0 baseline（分组）", "E1_p2_group":"E1 +P2", "E2_shapeiou_group":"E2 +Shape-IoU", "E3_p2_shapeiou_group":"E3 +P2+Shape-IoU", "E4_base_random":"E4 baseline（随机）", "E5_p2_shapeiou_s1":"E5 +P2+Shape-IoU seed=1"}
COL = {"E0_base_group":"#333333", "E1_p2_group":"#1f77b4", "E2_shapeiou_group":"#ff7f0e", "E3_p2_shapeiou_group":"#d62728", "E4_base_random":"#9467bd", "E5_p2_shapeiou_s1":"#2ca02c"}
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["font.size"] = 11

ap = argparse.ArgumentParser()
ap.add_argument("--tag", default="formal_20261228")
args = ap.parse_args()
TAG = args.tag
OUT = ROOT / "figures" / "formal" / TAG
OUT.mkdir(parents=True, exist_ok=True)
DATA = ROOT / "data" / "pcb"
RUNROOT = ROOT / "runs"
RES = ROOT / "results"
print("FORMAL_ASSET_BUILD", TAG, "->", OUT.as_posix(), flush=True)

# ---------- strict freshness / completeness checks -------------------------
for r in RUNS:
    rd = RUNROOT / r
    for rel in ["weights/best.pt", "weights/last.pt", "results.csv", "args.yaml"]:
        if not (rd / rel).is_file():
            raise SystemExit("ERROR missing formal artifact: %s" % (rd / rel))
    with open(rd / "results.csv", newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    rows = [{k.strip(): (v.strip() if isinstance(v, str) else v) for k, v in row.items()} for row in rows]
    if len(rows) != 100:
        raise SystemExit("ERROR %s results.csv has %d epoch rows; formal run requires 100" % (r, len(rows)))
for p in [DATA / "prepare_summary.json", DATA / "splits" / "split_summary.json", DATA / "pcb_group.yaml", DATA / "pcb_random.yaml", RES / "benchmark.json"]:
    if not p.is_file():
        raise SystemExit("ERROR missing fresh formal prerequisite: %s" % p)

# ---------- dataset statistics from freshly prepared labels ----------------
counts = {c: 0 for c in CLS}
sides = []
for p in (DATA / "labels").glob("*.txt"):
    for line in open(p, encoding="utf-8"):
        s = line.split()
        if len(s) == 5:
            counts[CLS[int(s[0])]] += 1
            sides.append(max(float(s[3]) * 600.0, float(s[4]) * 600.0))
sides = np.asarray(sides)
if len(sides) != 21664:
    raise SystemExit("ERROR fresh labels have %d boxes, expected 21664" % len(sides))
fig, ax = plt.subplots(1, 2, figsize=(11, 4.0), dpi=180)
ax[0].bar(CN, [counts[c] for c in CLS], color="#4c72b0")
for i, c in enumerate(CLS):
    ax[0].text(i, counts[c] + 40, str(counts[c]), ha="center", fontsize=9)
ax[0].set_ylabel("标注框数")
ax[0].set_title("(a) 六类缺陷的标注框数量（共 21664 个）")
ax[0].set_ylim(0, 4300)
ax[1].hist(sides, bins=40, color="#dd8452")
ax[1].axvline(np.median(sides), color="k", ls="--", lw=1.2)
ax[1].text(np.median(sides) + 3, ax[1].get_ylim()[1] * 0.85, "中位数 %.1f px" % np.median(sides), fontsize=9)
ax[1].set_xlabel("框最长边 / px（600×600 画布）")
ax[1].set_ylabel("标注框数")
ax[1].set_title("(b) 缺陷框尺寸分布")
plt.tight_layout()
plt.savefig(OUT / "fig02_dataset_stats.png", facecolor="white")
plt.close()

# ---------- training curves and per-run training summary -------------------
train_summary = {}
fig, ax = plt.subplots(1, 2, figsize=(11, 4.0), dpi=180)
for r in RUNS:
    rd = RUNROOT / r
    with open(rd / "results.csv", newline="", encoding="utf-8-sig") as f:
        rows = [{k.strip(): v.strip() for k, v in row.items()} for row in csv.DictReader(f)]
    ep = [int(float(x["epoch"])) for x in rows]
    m50 = [float(x["metrics/mAP50(B)"]) for x in rows]
    m95 = [float(x["metrics/mAP50-95(B)"]) for x in rows]
    fit = [0.1 * a + 0.9 * b for a, b in zip(m50, m95)]
    best = int(np.argmax(fit))
    last_segment_time = float(rows[-1]["time"])
    prior_elapsed = 0.0
    pause_history = rd / "pause_history.json"
    if pause_history.is_file():
        prior_elapsed = float(json.loads(pause_history.read_text(encoding="utf-8")).get("prior_segment_elapsed_seconds_for_final_total", 0.0))
    train_summary[r] = {"epochs": len(rows), "last_epoch": ep[-1], "last_time_seconds": prior_elapsed + last_segment_time,
                        "prior_resumed_segments_elapsed_seconds": prior_elapsed, "last_csv_segment_time_seconds": last_segment_time,
                        "best_fitness_epoch": ep[best], "best_fitness": fit[best],
                        "val_mAP50_at_best_fitness_epoch": m50[best], "val_mAP50_95_at_best_fitness_epoch": m95[best],
                        "final_val_mAP50": m50[-1], "final_val_mAP50_95": m95[-1],
                        "last_train_losses": {k: float(rows[-1][k]) for k in ["train/box_loss", "train/cls_loss", "train/dfl_loss"]}}
    if r != "E4_base_random":  # random-split E4 is a leakage control, not drawn with group-validation curves
        ax[0].plot(ep, m50, color=COL[r], label=LAB[r], lw=1.25)
        ax[1].plot(ep, m95, color=COL[r], label=LAB[r], lw=1.25)
ax[0].set_xlabel("epoch"); ax[0].set_ylabel("val mAP50"); ax[0].set_title("(a) 验证集 mAP50 随训练变化")
ax[1].set_xlabel("epoch"); ax[1].set_ylabel("val mAP50-95"); ax[1].set_title("(b) 验证集 mAP50-95 随训练变化")
ax[1].legend(fontsize=8, loc="lower right")
plt.tight_layout()
plt.savefig(OUT / "fig09_training_curves.png", facecolor="white")
plt.close()

# ---------- test metrics: overall, per-class, delta -------------------------
res = {}
for r in RUNS:
    p = RES / (r + "_test.json")
    if not p.is_file():
        raise SystemExit("ERROR missing fresh test result: %s" % p)
    j = json.load(open(p, encoding="utf-8"))
    if j.get("split") != "test" or int(j.get("imgsz", 0)) != 640:
        raise SystemExit("ERROR unexpected eval protocol in %s" % p)
    for k in ["mAP50", "mAP50_95", "mp", "mr", "per_class", "confusion_matrix"]:
        if k not in j:
            raise SystemExit("ERROR eval JSON %s missing %s" % (p, k))
    res[r] = j
# protocol guards: random evaluation must actually be random split; group eval must be group split
for r in ["E0_base_group", "E1_p2_group", "E2_shapeiou_group", "E3_p2_shapeiou_group", "E5_p2_shapeiou_s1"]:
    if "pcb_group.yaml" not in res[r]["data"].replace("\\", "/"):
        raise SystemExit("ERROR %s was not evaluated on group yaml" % r)
if "pcb_random.yaml" not in res["E4_base_random"]["data"].replace("\\", "/"):
    raise SystemExit("ERROR E4 was not evaluated on random yaml")

fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), dpi=180)
xs = np.arange(len(RUNS)); cols = [COL[r] for r in RUNS]
v50 = [res[r]["mAP50"] * 100 for r in RUNS]; v95 = [res[r]["mAP50_95"] * 100 for r in RUNS]
ax[0].bar(xs, v50, color=cols); ax[0].set_ylim(max(0, math.floor(min(v50) - 0.8)), min(100, math.ceil(max(v50) + 0.6)))
ax[0].set_title("(a) 测试集 mAP50 / %")
for i, v in enumerate(v50): ax[0].text(i, v + 0.08, "%.2f" % v, ha="center", fontsize=8.5)
ax[1].bar(xs, v95, color=cols); ax[1].set_title("(b) 测试集 mAP50-95 / %")
for i, v in enumerate(v95): ax[1].text(i, v + 0.8, "%.2f" % v, ha="center", fontsize=8.5)
ax[1].set_ylim(max(0, math.floor(min(v95) - 5)), min(100, math.ceil(max(v95) + 4)))
for a in ax:
    a.set_xticks(xs); a.set_xticklabels(SHORTS); a.grid(axis="y", alpha=0.2)
    a.set_axisbelow(True)
plt.tight_layout()
plt.savefig(OUT / "fig10_test_bars.png", facecolor="white")
plt.close()

# ---------- E3 test confusion matrix ---------------------------------------
cm = np.asarray(res["E3_p2_shapeiou_group"]["confusion_matrix"], dtype=float)
if cm.shape != (7, 7):
    raise SystemExit("ERROR E3 confusion matrix shape %s, expected (7,7)" % (cm.shape,))
names = CLS + ["background"]
# Ultralytics stores matrix[predicted, true] (metrics.py: self.matrix[p][t] += 1).
# Transpose for display so rows are TRUE classes and columns are PREDICTED classes, then normalize each true-class row.
cm_true_pred = cm.T
cmn = cm_true_pred / np.maximum(cm_true_pred.sum(1, keepdims=True), 1)
fig, ax = plt.subplots(figsize=(6.6, 5.4), dpi=180)
im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
ax.set_xticks(range(7)); ax.set_xticklabels(names, rotation=45, ha="right", fontsize=8.5)
ax.set_yticks(range(7)); ax.set_yticklabels(names, fontsize=8.5)
for i in range(7):
    for j in range(7):
        v = cmn[i, j]
        ax.text(j, i, "%.2f" % v if v >= 0.005 else "", ha="center", va="center", fontsize=7.5, color="white" if v > 0.5 else "black")
ax.set_xlabel("预测类别"); ax.set_ylabel("真实类别")
ax.set_title("E3（+P2+Shape-IoU）在测试集上的归一化混淆矩阵（按真实类归一化）")
plt.tight_layout()
plt.savefig(OUT / "fig11_confusion_e3.png", facecolor="white")
plt.close()

# ---------- E3 PR curve (Ultralytics plots=True from formal eval) ----------
pr = RES / "val_runs" / (TAG + "_E3_test") / "BoxPR_curve.png"
if not pr.is_file():
    raise SystemExit("ERROR missing fresh PR plot: %s (E3 eval must run with --plots)" % pr)
shutil.copy2(pr, OUT / "fig12_pr_e3.png")

# ---------- qualitative test examples: new E0 vs new E3 weights -----------
from ultralytics import YOLO
lines = [l.strip() for l in open(DATA / "splits" / "group_test.txt", encoding="utf-8") if l.strip()]
def gt_of(img):
    return [l.split() for l in open(DATA / "labels" / (Path(img).stem + ".txt"), encoding="utf-8") if l.strip()]
cand = [(p, gt_of(p)) for p in lines if len(gt_of(p)) == 3]
print("qualitative: 3-box fresh test images =", len(cand), flush=True)
if len(cand) < 2:
    raise SystemExit("ERROR not enough 3-box candidates in fresh test split")
picks = [cand[0], cand[len(cand) // 2]]
m0 = YOLO(str(RUNROOT / "E0_base_group" / "weights" / "best.pt"))
m3 = YOLO(str(RUNROOT / "E3_p2_shapeiou_group" / "weights" / "best.pt"))
CLSCOL = {"missing_hole":"#e6194b", "mouse_bite":"#3cb44b", "open_circuit":"#4363d8", "short":"#f58231", "spur":"#911eb4", "spurious_copper":"#008080"}
fig, axes = plt.subplots(2, 3, figsize=(13.5, 9.0), dpi=170)
qual_log = []
for row, (im, g) in enumerate(picks):
    pil = Image.open(im).convert("RGB")
    W0, H0 = pil.size
    for col, title in enumerate(["标注（GT）", "E0 baseline 预测", "E3 +P2+Shape-IoU 预测"]):
        ax = axes[row, col]
        ax.imshow(pil); ax.set_xticks([]); ax.set_yticks([])
        if col == 0:
            for b in g:
                c = CLS[int(b[0])]; cx, cy, w, h = map(float, b[1:])
                x1, y1 = (cx - w / 2) * W0, (cy - h / 2) * H0
                ax.add_patch(Rectangle((x1, y1), w * W0, h * H0, fill=False, ec=CLSCOL[c], lw=2))
                ax.text(x1, max(0, y1 - 4), c, color=CLSCOL[c], fontsize=7, weight="bold")
            ax.set_title(title + "  (%s)" % Path(im).name[:28], fontsize=9)
        else:
            m = m0 if col == 1 else m3
            r = m.predict(im, imgsz=640, conf=0.25, iou=0.7, device=0, verbose=False)[0]
            n = 0
            preds = []
            if r.boxes is not None:
                for bb, cf, cl in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(int)):
                    c = CLS[cl]; n += 1
                    preds.append({"class": c, "confidence": float(cf)})
                    ax.add_patch(Rectangle((bb[0], bb[1]), bb[2] - bb[0], bb[3] - bb[1], fill=False, ec=CLSCOL[c], lw=2))
                    ax.text(bb[0], max(0, bb[1] - 4), "%s %.2f" % (c, cf), color=CLSCOL[c], fontsize=7, weight="bold")
            ax.set_title(title + "  (检出 %d)" % n, fontsize=9)
            qual_log.append({"row": row + 1, "image": Path(im).name, "weights": r.path if hasattr(r, "path") else "", "model": "E0" if col == 1 else "E3", "n": n, "predictions": preds})
plt.tight_layout()
plt.savefig(OUT / "fig13_qualitative.png", facecolor="white")
plt.close()

# ---------- benchmark and markdown / JSON manifest --------------------------
bench = json.load(open(RES / "benchmark.json", encoding="utf-8"))
for r in RUNS:
    if r not in bench:
        raise SystemExit("ERROR benchmark missing " + r)
test_summary = {}
for r in RUNS:
    j = res[r]
    base = res["E4_base_random"] if r == "E4_base_random" else res["E0_base_group"]
    test_summary[r] = {"P": j["mp"], "R": j["mr"], "mAP50": j["mAP50"], "mAP50_95": j["mAP50_95"],
                       "delta_mAP50_pp_vs_same_split_baseline": (j["mAP50"] - base["mAP50"]) * 100,
                       "delta_mAP50_95_pp_vs_same_split_baseline": (j["mAP50_95"] - base["mAP50_95"]) * 100,
                       "per_class": j["per_class"]}
cm_info = {"orientation": "ultralytics raw is [predicted, true]; display and normalized are [true, predicted]",
           "ultralytics_raw_rows_pred_cols_true": cm.tolist(), "row_sums_predicted": cm.sum(1).tolist(), "col_sums_true": cm.sum(0).tolist(),
           "display_rows_true_cols_pred": cm_true_pred.tolist(), "normalized_rows_true": cmn.tolist(),
           "true_instances_per_class_including_background": {names[i]: float(cm[:, i].sum()) for i in range(7)},
           "diag_recall_percent": {CLS[i]: 100 * cm[i, i] / max(cm[:, i].sum(), 1) for i in range(6)},
           "missed_as_background": {CLS[i]: cm[6, i] for i in range(6)},
           "background_false_positive_as_class": {CLS[j]: cm[j, 6] for j in range(6)}}
shots = []
for p in sorted((ROOT / "logs" / TAG / "screenshots").glob("*.png")):
    with Image.open(p) as im:
        shots.append({"file": p.as_posix(), "name": p.name, "bytes": p.stat().st_size, "width": im.width, "height": im.height, "mode": im.mode, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()})
def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
artifacts = {}
for p in sorted(OUT.glob("*.png")):
    with Image.open(p) as im:
        artifacts[p.name] = {"bytes": p.stat().st_size, "width": im.width, "height": im.height, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
manifest = {"tag": TAG, "built_at": time.strftime("%Y-%m-%d %H:%M:%S"), "source": "fresh outputs of this tag only", "artifacts": artifacts,
            "dataset": {"boxes": int(len(sides)), "per_class": counts, "median_max_side_px": float(np.median(sides)), "p10_px": float(np.percentile(sides, 10)), "p90_px": float(np.percentile(sides, 90))},
            "training": train_summary, "test": test_summary, "confusion_E3": cm_info, "benchmark": bench, "qualitative_predictions": qual_log, "screenshots": shots}
with open(OUT / "manifest.json", "w", encoding="utf-8", newline="\n") as f:
    json.dump(manifest, f, ensure_ascii=False, indent=2)

md = ["# 正式重跑结果清单（" + TAG + "）", "", "本文件只汇总本次在现有 pcb_venv 中从头生成的结果；不读取旧归档指标。", "",
      "## 训练（新 runs/*/results.csv）", "", "| run | epochs | 最后记录 time/s | 按 fitness 的 best epoch | val mAP50(best) | val mAP50-95(best) |", "|---|---:|---:|---:|---:|---:|"]
for r in RUNS:
    t = train_summary.get(r)
    if t:
        md.append("| %s | %d | %.3f | %d | %.4f | %.4f |" % (r, t["epochs"], t["last_time_seconds"], t["best_fitness_epoch"], t["val_mAP50_at_best_fitness_epoch"], t["val_mAP50_95_at_best_fitness_epoch"]))
    else:
        md.append("| %s | 待读取（随机划分仅作对照，不绘制到分组训练曲线） | | | | |" % r)
md += ["", "## 测试集新评估（来自新 best.pt）", "", "| run | P | R | mAP50 | mAP50-95 | ΔmAP50/百分点 | ΔmAP50-95/百分点 |", "|---|---:|---:|---:|---:|---:|---:|"]
for r in RUNS:
    t = test_summary[r]
    md.append("| %s | %.4f | %.4f | %.4f | %.4f | %+.2f | %+.2f |" % (r, t["P"], t["R"], t["mAP50"], t["mAP50_95"], t["delta_mAP50_pp_vs_same_split_baseline"], t["delta_mAP50_95_pp_vs_same_split_baseline"]))
md += ["", "注：E4 为随机划分对照，Δ 相对 E4 的随机划分基线自身；其余 Δ 相对 E0 分组基线。", "", "## 新 benchmark", "", "| run | params | GFLOPs | weight MB | inference ms | FPS |", "|---|---:|---:|---:|---:|---:|"]
for r in RUNS:
    b = bench[r]; md.append("| %s | %s | %.3f | %.2f | %.2f | %.1f |" % (r, format(b["params"], ","), b["gflops"], b["weight_mb"], b["inference_ms"], b["fps"]))
md += ["", "## 真实窗口截图", "", "共捕获 %d 张 PNG（未裁剪、未绘制、未拼接的原生可见窗口屏幕截图）。训练截图仅当任务窗口处于前台且可见时捕获。" % len(shots), ""]
for s in shots:
    md.append("- `%s`  %d×%d  %s" % (s["name"], s["width"], s["height"], s["sha256"][:16]))
md += ["", "## 图表资产", ""]
for n, a in artifacts.items():
    md.append("- `%s`  %d×%d  sha256 %s" % (n, a["width"], a["height"], a["sha256"][:16]))
md += ["", "> 本脚本只生成新图表与清单，不自动改写最终报告。报告中的图9–13、表7–11与文字解读应在人工核对新结果后整体更新；截图与正文对应关系亦应重新核对。", ""]
(OUT / "formal_results.md").write_text("\n".join(md), encoding="utf-8", newline="\n")
print("BUILT", len(artifacts), "chart PNGs;", len(shots), "screenshots; manifest:", (OUT / "manifest.json").as_posix(), flush=True)

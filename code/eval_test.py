# -*- coding: utf-8 -*-
"""Evaluate a trained checkpoint on val/test and dump metrics to JSON.

Usage (from project root):
  python code/eval_test.py --weights runs/E3_p2_shapeiou_group/weights/best.pt --out results/E3_p2_shapeiou_group_test.json --name E3_test
  # E4 uses the random-split YAML:
  python code/eval_test.py --weights runs/E4_base_random/weights/best.pt --data data/pcb/pcb_random.yaml --out results/E4_base_random_test.json --name E4_test
"""
import argparse
import json
import os

from pcb_paths import ROOT as ROOT_DIR, resolve_local


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--weights", required=True, help="trained checkpoint (.pt)")
    ap.add_argument("--data", default="data/pcb/pcb_group.yaml", help="dataset YAML (relative to project root)")
    ap.add_argument("--split", default="test")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--out", required=True, help="output JSON path (relative to project root)")
    ap.add_argument("--name", default="evaltmp", help="Ultralytics val run directory name")
    ap.add_argument("--device", default="0")
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--plots", action="store_true", help="also save Ultralytics PR/F1/confusion plots under results/val_runs/<name>")
    a = ap.parse_args()

    weights = resolve_local(a.weights)
    data = resolve_local(a.data)
    out = resolve_local(a.out)
    if not weights.is_file():
        raise SystemExit("ERROR: weights not found: %s" % weights.as_posix())
    if not data.is_file():
        raise SystemExit("ERROR: data YAML not found: %s" % data.as_posix())

    from ultralytics import YOLO
    model = YOLO(str(weights))
    m = model.val(data=str(data), split=a.split, imgsz=a.imgsz, batch=a.batch, device=a.device, workers=a.workers,
                  plots=bool(a.plots), project=(ROOT_DIR / "results" / "val_runs").as_posix(), name=a.name, exist_ok=True,
                  verbose=True, save_json=False)
    names = [model.names[i] for i in range(len(model.names))] if isinstance(model.names, dict) else list(model.names)
    res = {
        "weights": weights.as_posix(), "data": data.as_posix(), "split": a.split, "imgsz": a.imgsz,
        "mAP50": float(m.box.map50), "mAP50_95": float(m.box.map), "mp": float(m.box.mp), "mr": float(m.box.mr),
        "per_class": {},
    }
    for i, n in enumerate(names):
        res["per_class"][n] = {"P": float(m.box.p[i]), "R": float(m.box.r[i]), "AP50": float(m.box.ap50[i]), "AP50_95": float(m.box.ap[i])}
    try:
        cm = m.confusion_matrix.matrix
        res["confusion_matrix"] = [[float(x) for x in row] for row in cm]
    except Exception as e:
        res["confusion_error"] = str(e)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print("WROTE", out.as_posix(), "mAP50", round(res["mAP50"], 4), "mAP50_95", round(res["mAP50_95"], 4), "mp", round(res["mp"], 4), "mr", round(res["mr"], 4))


if __name__ == "__main__":
    main()

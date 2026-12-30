# -*- coding: utf-8 -*-
"""Training entry for the six PCB report experiments (portable project root).

Usage examples (run from the project root):
  python code/train_yolo.py --run E0_base_group --workers 2
  python code/train_yolo.py --run E1_p2_group --p2 --workers 2
  python code/train_yolo.py --run E2_shapeiou_group --shape-iou --workers 2
  python code/train_yolo.py --run E3_p2_shapeiou_group --p2 --shape-iou --workers 2
  python code/train_yolo.py --run E4_base_random --data data/pcb/pcb_random.yaml --workers 2
  python code/train_yolo.py --run E5_p2_shapeiou_s1 --p2 --shape-iou --seed 1 --workers 2

All defaults reproduce the report hyperparameters. The project root is the
parent of code/ (override with PCB_ROOT). Pretrained weights are looked up in
weights/yolov8n.pt; if absent, Ultralytics downloads official yolov8n.pt.
"""
import argparse
import json
import os
import sys
import time

from pcb_paths import ROOT as ROOT_DIR, CODE_DIR, DATA_DIR, resolve_local


def resolve_pretrained(explicit=None, required=True):
    """Prefer an explicit path, then PCB_WEIGHTS, then bundled weights/yolov8n.pt."""
    choices = []
    if explicit:
        choices.append(explicit)
    if os.environ.get("PCB_WEIGHTS"):
        choices.append(os.environ["PCB_WEIGHTS"])
    bundled = ROOT_DIR / "weights" / "yolov8n.pt"
    if bundled.exists():
        return bundled.as_posix()
    for c in choices:
        p = resolve_local(c)
        if p.exists():
            return p.as_posix()
    if choices:
        raise SystemExit("ERROR: pretrained weights not found: %s" % choices[0])
    # Ultralytics' official auto-download (asset yolov8n.pt).
    return "yolov8n.pt"


def build_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", required=True, help="run directory name under runs/")
    p.add_argument("--resume-from", default=None, help="continue an interrupted run from its validated last.pt (optimizer/EMA/scaler/epoch state are restored; pass the same --p2/--shape-iou flags)")
    p.add_argument("--p2", action="store_true", help="add the stride-4 P2 detection head")
    p.add_argument("--shape-iou", action="store_true", help="replace bbox_iou with Shape-IoU (scale=0)")
    p.add_argument("--data", default="data/pcb/pcb_group.yaml", help="dataset YAML (relative to project root)")
    p.add_argument("--pretrained", default=None, help="optional yolov8n.pt path; default weights/yolov8n.pt")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=2, help="2 is the stable value on Windows 16 GB machines")
    p.add_argument("--lr0", type=float, default=0.01)
    p.add_argument("--lrf", type=float, default=0.01)
    p.add_argument("--momentum", type=float, default=0.937)
    p.add_argument("--weight-decay", type=float, default=0.0005)
    p.add_argument("--warmup-epochs", type=float, default=3.0)
    p.add_argument("--patience", type=int, default=100)
    p.add_argument("--close-mosaic", type=int, default=10)
    p.add_argument("--cos-lr", action="store_true")
    p.add_argument("--device", default="0")
    return p


def main():
    a = build_parser().parse_args()
    a.data = resolve_local(a.data).as_posix()
    if not os.path.isfile(a.data):
        raise SystemExit("ERROR: dataset YAML not found: %s (run prepare_dataset.py then make_splits.py)" % a.data)
    a.pretrained = resolve_pretrained(a.pretrained)
    root = ROOT_DIR.as_posix()
    runs = ROOT_DIR / "runs"
    runs.mkdir(parents=True, exist_ok=True)

    # On Windows hidden-task launches may start at BelowNormal priority; raise our
    # own priority (inherited by DataLoader workers) to HIGH. No-op on other OSes.
    if os.name == "nt":
        try:
            import ctypes
            k32 = ctypes.windll.kernel32
            k32.SetPriorityClass(k32.GetCurrentProcess(), 0x00000080)  # HIGH_PRIORITY_CLASS
            print("PRIORITY_SET", k32.GetPriorityClass(k32.GetCurrentProcess()), flush=True)
        except Exception as _e:
            print("PRIORITY_SET_FAILED", _e, flush=True)

    print("ROOT", root, flush=True)
    print("ARGS", json.dumps(vars(a), ensure_ascii=False), flush=True)
    t0 = time.time()
    import torch
    from ultralytics import YOLO
    print("torch", torch.__version__, "cuda", torch.cuda.is_available(), flush=True)

    resume_path = None
    if a.resume_from:
        resume_path = resolve_local(a.resume_from)
        if not resume_path.is_file():
            raise SystemExit("ERROR resume checkpoint not found: %s" % resume_path)
        ck = torch.load(str(resume_path), map_location="cpu", weights_only=False)
        saved = ck.get("train_args", {})
        done_epochs = int(ck.get("epoch", -1)) + 1
        if ck.get("optimizer") is None or ck.get("ema") is None or ck.get("scaler") is None or done_epochs < 1:
            raise SystemExit("ERROR not a resumable training checkpoint (optimizer/EMA/scaler/epoch missing): %s" % resume_path)
        if done_epochs >= int(saved.get("epochs", 100)):
            raise SystemExit("ERROR checkpoint already completed %d epochs" % done_epochs)
        saved_model = str(saved.get("model", "")).replace("\\", "/")
        is_p2 = saved_model.endswith("yolov8n-p2.yaml")
        if bool(a.p2) != is_p2:
            raise SystemExit("ERROR resume architecture mismatch: --p2=%s but checkpoint model=%s" % (a.p2, saved_model))
        print("RESUME_CHECKPOINT", resume_path.as_posix(), "completed_epochs", done_epochs, "of", saved.get("epochs"))
        print("RESUME_STATE optimizer=%s ema=%s scaler=%s best_fitness=%s" % (ck.get("optimizer") is not None, ck.get("ema") is not None, ck.get("scaler") is not None, ck.get("best_fitness")), flush=True)
        for k in ("data", "imgsz", "epochs", "batch", "workers", "seed", "optimizer", "lr0", "lrf", "momentum", "weight_decay", "warmup_epochs", "mosaic", "close_mosaic", "cos_lr", "deterministic", "amp", "plots", "project", "name"):
            print("RESUME_SAVED_ARG", k, saved.get(k), flush=True)
        del ck
        print("NOTE resumed run restores optimizer/EMA/scaler/epoch/best_fitness; remaining epoch RNG uses native Ultralytics resume.", flush=True)

    if a.shape_iou:
        import ultralytics.utils.loss as uloss
        sys.path.insert(0, str(CODE_DIR))
        import shape_iou_loss
        uloss.bbox_iou = shape_iou_loss.shape_iou
        print("PATCHED bbox_iou -> Shape-IoU (scale=0.0)", flush=True)

    if resume_path is not None:
        model = YOLO(resume_path.as_posix())
        print("RESUME_MODEL_LOADED from", resume_path.as_posix(), flush=True)
        model.train(resume=True)
        print("TRAIN_RESUMED_DONE seconds_segment", round(time.time() - t0, 1), flush=True)
        return

    if a.p2:
        model = YOLO((CODE_DIR / "yolov8n-p2.yaml").as_posix())
        model.load(a.pretrained)
        print("P2 model built from yolov8n-p2.yaml + pretrained", a.pretrained, flush=True)
    else:
        model = YOLO(a.pretrained)
        print("baseline model:", a.pretrained, flush=True)

    model.train(
        data=a.data, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, device=a.device,
        workers=a.workers, seed=a.seed, deterministic=True, amp=True,
        optimizer="SGD", lr0=a.lr0, lrf=a.lrf, momentum=a.momentum, weight_decay=a.weight_decay,
        warmup_epochs=a.warmup_epochs, cos_lr=a.cos_lr, patience=a.patience, close_mosaic=a.close_mosaic,
        project=(ROOT_DIR / "runs").as_posix(), name=a.run, exist_ok=False, plots=True, save=True, val=True, verbose=True,
    )
    print("TRAIN_DONE seconds", round(time.time() - t0, 1), flush=True)


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""Measure params / GFLOPs / weight size / inference FPS for each run's best.pt.

Usage: python code/benchmark.py [--runs E0_base_group ...] [--imgsz 640]
Output: results/benchmark.json (relative to the project root).
Latency uses Ultralytics' per-image inference timer on the first 200 images of
the group-test list, batched 10 at a time (as in the report).
"""
import argparse
import json
import os
import time

from pcb_paths import ROOT as ROOT_DIR


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", nargs="+", default=["E0_base_group", "E1_p2_group", "E2_shapeiou_group", "E3_p2_shapeiou_group", "E4_base_random", "E5_p2_shapeiou_s1"])
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="0")
    ap.add_argument("--limit", type=int, default=200)
    a = ap.parse_args()

    import torch
    from ultralytics import YOLO
    from ultralytics.utils.torch_utils import get_flops

    root = ROOT_DIR.as_posix()
    test_list = ROOT_DIR / "data" / "pcb" / "splits" / "group_test.txt"
    if not test_list.is_file():
        raise SystemExit("ERROR: group_test.txt not found; run prepare_dataset.py and make_splits.py first.")
    lines = [l.strip() for l in open(test_list, encoding="utf-8").read().splitlines() if l.strip()]
    imgs = [l if os.path.isabs(l) else os.path.join(root, l) for l in lines if l.lower().endswith(".jpg")][:a.limit]

    out = {}
    for r in a.runs:
        w = ROOT_DIR / "runs" / r / "weights" / "best.pt"
        if not w.is_file():
            print("SKIP missing", w.as_posix(), flush=True)
            continue
        m = YOLO(str(w))
        n_params = sum(p.numel() for p in m.model.parameters())
        try:
            flops = get_flops(m.model, imgsz=a.imgsz)
        except Exception:
            flops = None
        size_mb = w.stat().st_size / 1024 / 1024
        times = []
        for i in range(0, len(imgs), 10):
            batch = imgs[i:i + 10]
            res = m.predict(batch, imgsz=a.imgsz, device=a.device, verbose=False, stream=False)
            for rr in res:
                times.append(rr.speed.get("inference", 0.0))
        inf_ms = sum(times) / len(times)
        out[r] = {"params": int(n_params), "gflops": float(flops) if flops is not None else None,
                  "weight_mb": round(size_mb, 2), "inference_ms": round(inf_ms, 2), "fps": round(1000.0 / inf_ms, 1)}
        print(r, out[r], flush=True)

    results = ROOT_DIR / "results"
    results.mkdir(parents=True, exist_ok=True)
    with open(results / "benchmark.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print("WROTE", (results / "benchmark.json").as_posix())


if __name__ == "__main__":
    main()

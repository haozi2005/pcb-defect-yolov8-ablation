# -*- coding: utf-8 -*-
"""VOC_PCB -> YOLO format (deterministic preprocessing; does not create splits).

Usage (from the project root):
    python code/prepare_dataset.py
    python code/prepare_dataset.py --src D:/datasets/VOC_PCB/VOC_PCB
    python code/prepare_dataset.py --src ... --out data/pcb

The default raw location follows the course-report layout
(<report>/03_数据集/VOC_PCB/VOC_PCB); on another machine pass --src or set
PCB_VOC_DIR. Output defaults to <project root>/data/pcb.
"""
import argparse
import json
import os
import re
import shutil
import xml.etree.ElementTree as ET
from collections import Counter

from pcb_paths import DATA_DIR, resolve_local, find_voc

CLASSES = ["missing_hole", "mouse_bite", "open_circuit", "short", "spur", "spurious_copper"]
CLS2ID = {c: i for i, c in enumerate(CLASSES)}
PAT = re.compile(r"(missing_hole|mouse_bite|open_circuit|short|spur|spurious_copper)_(\d{2})_(\d+)_600$")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", default=None, help="raw VOC_PCB/VOC_PCB folder (contains JPEGImages, Annotations)")
    ap.add_argument("--out", default=str(DATA_DIR), help="processed dataset output directory")
    a = ap.parse_args()

    src = resolve_local(a.src) if a.src else find_voc()
    if src is None or not (src / "JPEGImages").is_dir() or not (src / "Annotations").is_dir():
        raise SystemExit("ERROR: VOC_PCB not found. Pass --src <path to VOC_PCB/VOC_PCB> or set PCB_VOC_DIR.")
    out = resolve_local(a.out)
    print("SRC", src.as_posix())
    print("OUT", out.as_posix())
    for sub in ("images", "labels", "splits"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    stems = sorted(os.path.splitext(f)[0] for f in os.listdir(src / "JPEGImages") if f.lower().endswith(".jpg"))
    print("stems", len(stems))

    stats = dict(images=0, boxes=0, cls=Counter(), group=Counter(), board=Counter(), bad=0, small=0)
    missing_ann = []
    for stem in stems:
        ann = src / "Annotations" / (stem + ".xml")
        if not ann.exists():
            missing_ann.append(stem)
            continue
        m = PAT.search(stem)
        if not m:
            stats["bad"] += 1
            continue
        cls_from_name, board = m.group(1), m.group(2)
        stats["group"][cls_from_name + "_" + board] += 1
        stats["board"][board] += 1
        root = ET.parse(ann).getroot()
        sz = root.find("size")
        W, H = int(float(sz.findtext("width"))), int(float(sz.findtext("height")))
        lines = []
        for obj in root.findall("object"):
            name = obj.findtext("name").strip()
            if name not in CLS2ID:
                raise ValueError("unknown class %r in %s" % (name, stem))
            bb = obj.find("bndbox")
            x1, y1, x2, y2 = [float(bb.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax")]
            # VOC is 1-based inclusive pixel corners: subtract 1 from the top-left, clamp to image.
            x1, y1, x2, y2 = x1 - 1.0, y1 - 1.0, x2, y2
            x1 = min(max(x1, 0.0), W); x2 = min(max(x2, 0.0), W)
            y1 = min(max(y1, 0.0), H); y2 = min(max(y2, 0.0), H)
            bw, bh = x2 - x1, y2 - y1
            if bw <= 0 or bh <= 0:
                continue
            cx = (x1 + x2) / 2.0 / W; cy = (y1 + y2) / 2.0 / H
            lines.append("%d %.6f %.6f %.6f %.6f" % (CLS2ID[name], cx, cy, bw / W, bh / H))
            stats["boxes"] += 1
            stats["cls"][name] += 1
            if max(bw, bh) < 32:
                stats["small"] += 1
        with open(out / "labels" / (stem + ".txt"), "w", encoding="utf-8", newline="\n") as f:
            f.write("\n".join(lines) + ("\n" if lines else ""))
        stats["images"] += 1

    print("images", stats["images"], "boxes", stats["boxes"], "bad names", stats["bad"], "missing ann", len(missing_ann))
    print("class boxes", {c: stats["cls"][c] for c in CLASSES})
    print("groups", len(stats["group"]), "boards", len(stats["board"]))
    print("group size hist", dict(Counter(stats["group"].values())))
    print("small boxes (<32px max side) frac", round(stats["small"] / max(1, stats["boxes"]), 3))

    linked = 0
    copied = 0
    for stem in stems:
        dst = out / "images" / (stem + ".jpg")
        if not dst.exists():
            try:
                os.link(src / "JPEGImages" / (stem + ".jpg"), dst)
                linked += 1
            except OSError:
                shutil.copyfile(src / "JPEGImages" / (stem + ".jpg"), dst)
                copied += 1
        else:
            linked += 1  # already present from an earlier run of this script
    print("images linked", linked)
    if copied:
        print("images copied (hardlink unavailable)", copied)

    summary = {
        "images": stats["images"], "boxes": stats["boxes"], "bad_names": stats["bad"],
        "missing_annotations": len(missing_ann), "small_boxes_max_side_lt_32px": stats["small"],
        "small_fraction": round(stats["small"] / max(1, stats["boxes"]), 6),
        "classes": {c: int(stats["cls"][c]) for c in CLASSES},
        "groups_class_board": len(stats["group"]), "boards": len(stats["board"]),
    }
    with open(out / "prepare_summary.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("DONE")


if __name__ == "__main__":
    main()

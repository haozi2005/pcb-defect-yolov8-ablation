# -*- coding: utf-8 -*-
"""Print dataset counts from the processed YOLO labels (portable path)."""
from collections import Counter
from pcb_paths import DATA_DIR

CLS = ["missing_hole", "mouse_bite", "open_circuit", "short", "spur", "spurious_copper"]
imgs = sorted(p.name for p in (DATA_DIR / "images").glob("*.jpg"))
cnt = Counter()
imgcnt = Counter()
for p in sorted((DATA_DIR / "labels").glob("*.txt")):
    for line in p.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) == 5:
            cnt[CLS[int(parts[0])]] += 1
for name in imgs:
    for c in CLS:
        if "_" + c + "_" in name:
            imgcnt[c] += 1
            break
print("DATA    :", DATA_DIR.as_posix())
print("Images  : %d   Annotations: %d   Boxes: %d" % (len(imgs), len(list((DATA_DIR / "labels").glob("*.txt"))), sum(cnt.values())))
print("%-16s %8s %8s" % ("class", "images", "boxes"))
for c in CLS:
    print("%-16s %8d %8d" % (c, imgcnt[c], cnt[c]))

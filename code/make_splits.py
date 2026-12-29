# -*- coding: utf-8 -*-
"""Build the two split protocols and data YAMLs from processed images/labels.

1. group : stratified by (defect class, board id); for each class 20 board
           groups are assigned 16/2/2 train/val/test by exhaustive search for the
           two validation and two test boards closest to 10% of class images.
2. random: all 10668 image names sorted and shuffled with random.Random(0),
           then 8534/1067/1067 train/val/test (used only for the leakage control).

Run after prepare_dataset.py. Output paths are absolute (resolved when the
script runs), so the generated YAML and split lists work on any machine/folder.
"""
import argparse
import itertools
import json
import os
import random
import re
from collections import Counter, defaultdict

from pcb_paths import DATA_DIR, resolve_local

CLASSES = ["missing_hole", "mouse_bite", "open_circuit", "short", "spur", "spurious_copper"]
PAT = re.compile(r"(missing_hole|mouse_bite|open_circuit|short|spur|spurious_copper)_(\d{2})_(\d+)_600$")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(DATA_DIR), help="processed dataset folder (images/, labels/)")
    a = ap.parse_args()
    out = resolve_local(a.out)
    # Be self-contained: a fresh prepare_dataset output may not yet contain splits/.
    (out / "splits").mkdir(parents=True, exist_ok=True)

    stems = sorted(os.path.splitext(f)[0] for f in os.listdir(out / "images") if f.endswith(".jpg"))
    print("stems", len(stems))
    if len(stems) != 10668:
        raise SystemExit("ERROR: expected 10668 processed images, found %d. Run prepare_dataset.py first." % len(stems))
    grp = {}
    for s in stems:
        m = PAT.search(s)
        if not m:
            raise SystemExit("ERROR: unexpected image name %s" % s)
        grp[s] = (m.group(1), m.group(2))

    cnt = Counter(grp.values())
    boards_by_cls = defaultdict(list)
    for (c, b), n in cnt.items():
        boards_by_cls[c].append((b, n))

    assign = {}
    for c in CLASSES:
        bl = sorted(boards_by_cls[c])  # [(board_id, n_images), ...]
        T = sum(n for _, n in bl)
        best = None
        best_score = 1e18
        bl_ids = [b for b, _ in bl]
        n_of = dict(bl)
        for v in itertools.combinations(bl_ids, 2):
            rem = [b for b in bl_ids if b not in v]
            for t in itertools.combinations(rem, 2):
                sv = sum(n_of[b] for b in v)
                st = sum(n_of[b] for b in t)
                sc = abs(sv - 0.1 * T) + abs(st - 0.1 * T)
                if sc < best_score:
                    best_score = sc
                    best = (v, t)
        v, t = best
        for b in bl_ids:
            assign[(c, b)] = "val" if b in v else ("test" if b in t else "train")
        print(c, "T", T, "val", [(b, n_of[b]) for b in v], sum(n_of[b] for b in v),
              "test", [(b, n_of[b]) for b in t], sum(n_of[b] for b in t))

    group_split = {"train": [], "val": [], "test": []}
    for s in stems:
        group_split[assign[grp[s]]].append(s)

    rng = random.Random(0)
    rnd = list(stems)
    rng.shuffle(rnd)
    random_split = {"train": rnd[:8534], "val": rnd[8534:9601], "test": rnd[9601:]}

    for name, split in (("group", group_split), ("random", random_split)):
        for k in ("train", "val", "test"):
            lines = [(out / "images" / (s + ".jpg")).as_posix() for s in split[k]]
            with open(out / "splits" / ("%s_%s.txt" % (name, k)), "w", encoding="utf-8", newline="\n") as f:
                f.write("\n".join(lines) + "\n")

    # One YAML per protocol. Ultralytics reads split txt lists as absolute image paths.
    for name in ("group", "random"):
        lines = ["path: " + out.as_posix(),
                 "train: splits/%s_train.txt" % name,
                 "val: splits/%s_val.txt" % name,
                 "test: splits/%s_test.txt" % name,
                 "nc: 6", "names:"]
        lines += ["  %d: %s" % (i, c) for i, c in enumerate(CLASSES)]
        with open(out / ("pcb_%s.yaml" % name), "w", encoding="utf-8", newline="\n") as f:
            f.write("\n".join(lines) + "\n")

    allcounts = {}
    for s in stems:
        cc = Counter()
        with open(out / "labels" / (s + ".txt"), encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    cc[CLASSES[int(line.split()[0])]] += 1
        allcounts[s] = cc

    summary = {}
    for name, split in (("group", group_split), ("random", random_split)):
        st = {}
        for k in ("train", "val", "test"):
            tot = Counter()
            for s in split[k]:
                tot.update(allcounts[s])
            st[k] = {"images": len(split[k]), "boxes": sum(tot.values()), "per_class": {c: tot.get(c, 0) for c in CLASSES}}
        summary[name] = st
        print("==", name)
        for k in ("train", "val", "test"):
            print("  ", k, st[k]["images"], st[k]["boxes"], st[k]["per_class"])

    with open(out / "splits" / "group_assignments.txt", "w", encoding="utf-8", newline="\n") as f:
        for (c, b) in sorted(assign):
            f.write("%s_%s %s\n" % (c, b, assign[(c, b)]))
    with open(out / "splits" / "split_summary.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    print("DONE")


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""Portable project paths (no machine-specific absolute paths).

Repository root = the folder that contains code/, by default the parent of this
file's directory. Set PCB_ROOT to override; set PCB_VOC_DIR to point at the raw
VOC_PCB/VOC_PCB extraction when it is not in the course-report layout.
"""
import os
from pathlib import Path

CODE_DIR = Path(os.path.dirname(os.path.abspath(__file__)))
ROOT = Path(os.path.abspath(os.environ.get("PCB_ROOT") or CODE_DIR.parent))
DATA_DIR = ROOT / "data" / "pcb"

def posix(path):
    return Path(path).as_posix()

def resolve_local(value):
    """Absolute paths stay unchanged; relative paths are relative to ROOT."""
    p = Path(os.path.expanduser(str(value)))
    return p if p.is_absolute() else (ROOT / p)

def find_voc():
    """Locate the raw VOC_PCB/VOC_PCB directory containing JPEGImages and Annotations."""
    env = os.environ.get("PCB_VOC_DIR")
    candidates = ([Path(env)] if env else []) + [
        DATA_DIR / "raw" / "VOC_PCB" / "VOC_PCB",
        ROOT / "data" / "VOC_PCB" / "VOC_PCB",
        ROOT.parent / "03_数据集" / "VOC_PCB" / "VOC_PCB",
        ROOT.parent.parent / "03_数据集" / "VOC_PCB" / "VOC_PCB",
        # When ROOT is an ASCII junction pointing into <report>/05_实验与代码, resolve its target.
        ROOT.resolve().parent / "03_数据集" / "VOC_PCB" / "VOC_PCB",
    ]
    for c in candidates:
        if (c / "JPEGImages").is_dir() and (c / "Annotations").is_dir():
            return c
    return None

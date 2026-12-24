# -*- coding: utf-8 -*-
"""Shape-IoU (Zhang & Zhang, arXiv:2312.17663) as a drop-in replacement for
ultralytics.utils.metrics.bbox_iou used inside BboxLoss.

Reference: https://github.com/malagoutou/Shape-IoU/blob/main/shapeiou.py
Hyper-parameter: scale=0 (author's open-source default), theta=4, omega weight 0.5.
"""
import torch

def shape_iou(box1, box2, xywh=True, GIoU=False, DIoU=False, CIoU=False, eps=1e-7, scale=0.0):
    """Return the Shape-IoU metric (higher is better); loss = 1 - metric."""
    if xywh:
        (x1, y1, w1, h1), (x2, y2, w2, h2) = box1.chunk(4, -1), box2.chunk(4, -1)
        w1_, h1_, w2_, h2_ = w1 / 2, h1 / 2, w2 / 2, h2 / 2
        b1_x1, b1_x2, b1_y1, b1_y2 = x1 - w1_, x1 + w1_, y1 - h1_, y1 + h1_
        b2_x1, b2_x2, b2_y1, b2_y2 = x2 - w2_, x2 + w2_, y2 - h2_, y2 + h2_
    else:
        b1_x1, b1_y1, b1_x2, b1_y2 = box1.chunk(4, -1)
        b2_x1, b2_y1, b2_x2, b2_y2 = box2.chunk(4, -1)
        w1, h1 = (b1_x2 - b1_x1), (b1_y2 - b1_y1)
        w2, h2 = (b2_x2 - b2_x1), (b2_y2 - b2_y1)
    w1 = w1.clamp(min=eps); h1 = h1.clamp(min=eps)
    w2 = w2.clamp(min=eps); h2 = h2.clamp(min=eps)

    inter = (b1_x2.minimum(b2_x2) - b1_x1.maximum(b2_x1)).clamp_(0) * (
        b1_y2.minimum(b2_y2) - b1_y1.maximum(b2_y1)
    ).clamp_(0)
    union = w1 * h1 + w2 * h2 - inter + eps
    iou = inter / union

    # Shape-Distance: weights derived from GT box shape
    ww = 2 * w2.pow(scale) / (w2.pow(scale) + h2.pow(scale) + eps)
    hh = 2 * h2.pow(scale) / (w2.pow(scale) + h2.pow(scale) + eps)
    cw = b1_x2.maximum(b2_x2) - b1_x1.minimum(b2_x1)
    ch = b1_y2.maximum(b2_y2) - b1_y1.minimum(b2_y1)
    c2 = cw.pow(2) + ch.pow(2) + eps
    cx2 = (b2_x1 + b2_x2 - b1_x1 - b1_x2).pow(2) / 4
    cy2 = (b2_y1 + b2_y2 - b1_y1 - b1_y2).pow(2) / 4
    dist_shape = (hh * cx2 + ww * cy2) / c2

    # Shape-Shape: shape cost term
    omiga_w = hh * (w1 - w2).abs() / w1.maximum(w2).clamp(min=eps)
    omiga_h = ww * (h1 - h2).abs() / h1.maximum(h2).clamp(min=eps)
    shape_cost = (1 - torch.exp(-omiga_w)).pow(4) + (1 - torch.exp(-omiga_h)).pow(4)

    return iou - dist_shape - 0.5 * shape_cost

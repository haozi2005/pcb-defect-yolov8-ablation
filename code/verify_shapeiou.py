import os, sys, torch
# Works from any directory after activating the environment.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from shape_iou_loss import shape_iou

def ref_shape_iou(box1, box2, xywh=True, scale=0, eps=1e-7):
    (x1, y1, w1, h1), (x2, y2, w2, h2) = box1.chunk(4, -1), box2.chunk(4, -1)
    w1_, h1_, w2_, h2_ = w1 / 2, h1 / 2, w2 / 2, h2 / 2
    b1_x1, b1_x2, b1_y1, b1_y2 = x1 - w1_, x1 + w1_, y1 - h1_, y1 + h1_
    b2_x1, b2_x2, b2_y1, b2_y2 = x2 - w2_, x2 + w2_, y2 - h2_, y2 + h2_
    inter = (torch.min(b1_x2, b2_x2) - torch.max(b1_x1, b2_x1)).clamp(0) * (torch.min(b1_y2, b2_y2) - torch.max(b1_y1, b2_y1)).clamp(0)
    union = w1 * h1 + w2 * h2 - inter + eps
    iou = inter / union
    ww = 2 * torch.pow(w2, scale) / (torch.pow(w2, scale) + torch.pow(h2, scale))
    hh = 2 * torch.pow(h2, scale) / (torch.pow(w2, scale) + torch.pow(h2, scale))
    cw = torch.max(b1_x2, b2_x2) - torch.min(b1_x1, b2_x1)
    ch = torch.max(b1_y2, b2_y2) - torch.min(b1_y1, b2_y1)
    c2 = cw ** 2 + ch ** 2 + eps
    center_distance_x = ((b2_x1 + b2_x2 - b1_x1 - b1_x2) ** 2) / 4
    center_distance_y = ((b2_y1 + b2_y2 - b1_y1 - b1_y2) ** 2) / 4
    center_distance = hh * center_distance_x + ww * center_distance_y
    distance = center_distance / c2
    omiga_w = hh * torch.abs(w1 - w2) / torch.max(w1, w2)
    omiga_h = ww * torch.abs(h1 - h2) / torch.max(h1, h2)
    shape_cost = torch.pow(1 - torch.exp(-1 * omiga_w), 4) + torch.pow(1 - torch.exp(-1 * omiga_h), 4)
    return iou - distance - 0.5 * shape_cost

torch.manual_seed(0)
for scale in [0.0, 0.5, 1.0]:
    b1 = torch.rand(2000, 4) * 600
    b2 = b1 + torch.randn(2000, 4) * 20
    b2[:, 2:] = b2[:, 2:].clamp(min=1)
    r = ref_shape_iou(b1, b2, xywh=True, scale=scale)
    m = shape_iou(b1, b2, xywh=True, CIoU=True, scale=scale)
    print("scale", scale, "max abs diff", (r - m).abs().max().item())
    # xyxy equivalence
    def to_xyxy(b):
        x, y, w, h = b.chunk(4, -1); return torch.cat([x - w/2, y - h/2, x + w/2, y + h/2], -1)
    m2 = shape_iou(to_xyxy(b1), to_xyxy(b2), xywh=False, CIoU=True, scale=scale)
    print("   xyxy vs xywh diff", (m2 - m).abs().max().item())
print("range check finite:", torch.isfinite(m).all().item(), "min", m.min().item(), "max", m.max().item())
print("IDENTICAL" if (r-m).abs().max().item() < 1e-4 else "DIFF!")

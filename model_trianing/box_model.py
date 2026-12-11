"""Shared code for train.py and inference.py: config, data, model, loss.

Model: MobileNetV2 backbone + per-cell MLP head (CenterNet-style single-target detector).

    image -> MobileNetV2 (stride 8 / 16 / 32 feature maps) -> small FPN -> one stride-8 map
          -> per-cell MLP (1x1 convs, shared by every cell) -> for every cell:
                 heat logit            "is the target centred in this cell?"
                 dx, dy, log w, log h  box centre offset (in cells) and size (log cells)

Training: spatial softmax over all cells against a Gaussian around the target centre
(cross-entropy) + box loss (L1 + GIoU) on the 3x3 cells around the centre.
Inference: best cell = argmax of the heatmap, box decoded from that cell.

Data: dataset_voc/img/<video>/*.jpg + dataset_voc/annotation/<video>/*.xml (from make_voc.py).
"""
import glob
import math
import os
import random
import xml.etree.ElementTree as ET

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from torch import nn
from torchvision.ops import generalized_box_iou_loss

# ----------------------------------------------------------------------------- config
# Shared by train.py and inference.py, so the two can never disagree.
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dataset_voc")
# Network input size, both multiples of 32. Smaller = faster (the GPU time is roughly proportional to the
# number of pixels, measured on the Nano: 960x544 = 100 ms, 640x352 = 44 ms) but tiny targets get harder.
# 448x256 = 2x the 224x128 size, 16:9 shape kept: targets are 2x larger in the network (fewer boxes narrower
# than one 8-px cell) for ~4x the pixels (~22 ms on the Nano, estimated from 640x352 = 44 ms).
# The size is part of the file names below, so weights / ONNX / engines of different sizes never mix.
# trt_inference.py (robot) must use the same WIDTH, HEIGHT.
WIDTH, HEIGHT = 224, 128
WEIGHTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), f"mobilenetv2_box_mlp_{WIDTH}x{HEIGHT}_v2.pt")


def _ids(*ids):
    return [f"jetracer_1920x1080_30fps_2026{i}" for i in ids]


# Split of the dataset (2406 images, step 5, refined disc boxes, half of the empty frames):
# TEST = exactly the ten 2026-12-08 15:10 - 15:20 videos (151031 ... 152047); they are in neither val nor
# train. VAL = three videos. Every other folder of dataset_voc/img is used for training.
VAL_VIDEOS = _ids("1204_134004", "1208_112124", "1208_134928")
TEST_VIDEOS = _ids("1208_151031", "1208_151053", "1208_151121", "1208_151205",
                   "1208_151539", "1208_151627", "1208_151636", "1208_151937",
                   "1208_152019", "1208_152047")
# every other folder of dataset_voc/img is used for training

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ----------------------------------------------------------------------------- data
def read_box(path):
    b = ET.parse(path).getroot().find("object/bndbox")
    return [float(b.find(k).text) for k in ("xmin", "ymin", "xmax", "ymax")]


def list_samples(videos, include_empty=True):
    """(image, xml) pairs. Frames without target have box 0 0 0 0 (include_empty=False skips them)."""
    out = []
    for v in videos:
        for x in sorted(glob.glob(f"{DATA}/annotation/{v}/*.xml")):
            img = f"{DATA}/img/{v}/{os.path.splitext(os.path.basename(x))[0]}.jpg"
            if not os.path.exists(img):
                continue
            b = read_box(x)
            if include_empty or b[2] > b[0]:
                out.append((img, x))
    return out


def split_videos():
    """Per-video split (neighbouring frames are near-duplicates): explicit VAL / TEST lists,
    every other video is train."""
    videos = sorted(os.listdir(f"{DATA}/img"))
    missing = [v for v in VAL_VIDEOS + TEST_VIDEOS if v not in videos]
    if missing:
        raise ValueError(f"videos not found in {DATA}/img: {missing}")
    train_v = [v for v in videos if v not in VAL_VIDEOS and v not in TEST_VIDEOS]
    return train_v, list(VAL_VIDEOS), list(TEST_VIDEOS)


def resize_rgb(rgb):
    return cv2.resize(rgb, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)


def to_tensor(rgb):
    """RGB uint8 HxWx3 (any size) -> normalised float tensor of size (HEIGHT, WIDTH)."""
    t = torch.from_numpy(np.ascontiguousarray(resize_rgb(rgb))).permute(2, 0, 1).float() / 255.0
    return (t - MEAN) / STD


def random_shift_scale(img, box):
    """Move the target to a random place and rescale the image (img at network size,
    box normalised xyxy). Returns the original pair if the target would be cut off."""
    s = math.exp(random.uniform(math.log(0.7), math.log(1.5)))
    cx, cy = (box[0] + box[2]) / 2 * WIDTH, (box[1] + box[3]) / 2 * HEIGHT
    ncx, ncy = random.uniform(0.08, 0.92) * WIDTH, random.uniform(0.08, 0.92) * HEIGHT
    M = np.array([[s, 0, ncx - s * cx], [0, s, ncy - s * cy]], dtype=np.float32)
    px = np.array([box[0] * WIDTH, box[1] * HEIGHT, box[2] * WIDTH, box[3] * HEIGHT])
    nb = np.array([s * px[0] + M[0, 2], s * px[1] + M[1, 2], s * px[2] + M[0, 2], s * px[3] + M[1, 2]])
    area = (nb[2] - nb[0]) * (nb[3] - nb[1])
    cb = np.clip(nb, 0, [WIDTH, HEIGHT, WIDTH, HEIGHT])
    if area <= 1 or (cb[2] - cb[0]) * (cb[3] - cb[1]) < 0.8 * area:
        return img, box
    out = cv2.warpAffine(img, M, (WIDTH, HEIGHT), flags=cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=(114, 114, 114))
    return out, [cb[0] / WIDTH, cb[1] / HEIGHT, cb[2] / WIDTH, cb[3] / HEIGHT]


class BoxDataset(torch.utils.data.Dataset):
    def __init__(self, samples, train):
        self.samples, self.train = samples, train

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        img_path, xml_path = self.samples[i]
        full = cv2.imread(img_path)
        h0, w0 = full.shape[:2]
        img = resize_rgb(cv2.cvtColor(full, cv2.COLOR_BGR2RGB))
        x1, y1, x2, y2 = read_box(xml_path)
        has_target = x2 > x1
        box = [x1 / w0, y1 / h0, x2 / w0, y2 / h0]   # stays 0 0 0 0 when there is no target
        if self.train:
            if random.random() < 0.5:  # horizontal flip
                img = img[:, ::-1]
                if has_target:
                    box = [1 - box[2], box[1], 1 - box[0], box[3]]
            img = np.ascontiguousarray(img)
            if has_target and random.random() < 0.6:  # random position + scale
                img, box = random_shift_scale(img, box)
            img = np.clip(img.astype(np.float32) * random.uniform(0.7, 1.3)
                          + random.uniform(-25, 25), 0, 255).astype(np.uint8)
            if random.random() < 0.3:  # motion-blur-like
                k = random.choice([3, 5, 7])
                img = cv2.GaussianBlur(img, (k, k), 0)
        t = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float() / 255.0
        return (t - MEAN) / STD, torch.tensor(box, dtype=torch.float32)


# ----------------------------------------------------------------------------- model
class MobileNetV2BoxMLP(nn.Module):
    """MobileNetV2 + FPN-lite + per-cell MLP.  forward() returns
        "heat": (B,1,H,W)  where is the target (per cell, stride-8 grid)
        "reg":  (B,4,H,W)  box (offset + size) per cell
        "obj":  (B,)       "there is a target in this image" logit (the no-target output)
    Use predict() to get boxes."""

    STRIDE = 8

    def __init__(self, pretrained=True, fpn=96, hidden=128, dropout=0.1):
        super().__init__()
        w = torchvision.models.MobileNet_V2_Weights.DEFAULT if pretrained else None
        f = torchvision.models.mobilenet_v2(weights=w).features
        # MobileNetV2 outputs: stride 8 -> 32 ch, stride 16 -> 96 ch, stride 32 -> 1280 ch
        self.backbone = nn.ModuleList([f[:7], f[7:14], f[14:19]])
        self.lat = nn.ModuleList([nn.Conv2d(c, fpn, 1) for c in (32, 96, 1280)])
        self.smooth = nn.Sequential(nn.Conv2d(fpn, fpn, 3, padding=1), nn.BatchNorm2d(fpn), nn.ReLU(True))
        # per-cell MLP = 1x1 convolutions: the same weights are applied at every cell
        self.mlp = nn.Sequential(nn.Conv2d(fpn, hidden, 1), nn.ReLU(True), nn.Dropout2d(dropout),
                                 nn.Conv2d(hidden, hidden, 1), nn.ReLU(True))
        self.obj = nn.Linear(2 * hidden, 1)   # no-target output: from the pooled per-cell features
        self.heat = nn.Conv2d(hidden, 1, 1)
        self.reg = nn.Conv2d(hidden, 4, 1)
        nn.init.zeros_(self.reg.weight)
        with torch.no_grad():
            self.reg.bias.copy_(torch.tensor([0.0, 0.0, math.log(5.0), math.log(5.0)]))  # ~5-cell box

    def head_params(self):
        return [p for n, p in self.named_parameters() if not n.startswith("backbone.")]

    def forward(self, x):
        # bfloat16 on the GPU roughly halves the activation memory (no GradScaler needed);
        # the outputs are cast back to float32 so the loss is computed in full precision.
        with torch.autocast(device_type=x.device.type, dtype=torch.bfloat16, enabled=x.is_cuda):
            c3 = self.backbone[0](x)
            c4 = self.backbone[1](c3)
            c5 = self.backbone[2](c4)
            p5 = self.lat[2](c5)
            p4 = self.lat[1](c4) + F.interpolate(p5, scale_factor=2, mode="nearest")   # exact: WIDTH, HEIGHT are multiples of 32
            p3 = self.lat[0](c3) + F.interpolate(p4, scale_factor=2, mode="nearest")
            h = self.mlp(self.smooth(p3))
            heat, reg = self.heat(h), self.reg(h)
            obj = self.obj(torch.cat([h.mean((2, 3)), h.amax((2, 3))], 1))
        return {"heat": heat.float(), "reg": reg.float(), "obj": obj.float().squeeze(1)}

    @torch.no_grad()
    def predict(self, x):
        """x: (B,3,H,W) -> boxes (B,4) normalised xyxy clipped to the image,
        present (B,) = probability that the image contains a target (ignore the box if it is low)."""
        out = self.forward(x)
        heat, reg = out["heat"], out["reg"]
        B, _, Hf, Wf = heat.shape
        prob = F.softmax(heat.flatten(1), 1)
        idx = prob.argmax(1)
        iy, ix = idx // Wf, idx % Wf
        r = reg[torch.arange(B, device=x.device), :, iy, ix]
        return decode(r, ix, iy, Hf, Wf).clamp(0, 1), torch.sigmoid(out["obj"])


def decode(r, ix, iy, Hf, Wf):
    """Raw per-cell outputs r (B,4) at cells (ix, iy) -> normalised xyxy boxes."""
    cx = (ix.float() + 0.5 + r[:, 0]) / Wf
    cy = (iy.float() + 0.5 + r[:, 1]) / Hf
    w = torch.exp(r[:, 2].clamp(-6, 6)) / Wf
    h = torch.exp(r[:, 3].clamp(-6, 6)) / Hf
    return torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1)


def loss_fn(out, gt):
    """out: model output dict; gt: (B,4) normalised xyxy, 0 0 0 0 = no target in the image.
    Every image trains the no-target output; only images with a target train the box."""
    pos = gt[:, 2] > gt[:, 0]
    obj_loss = F.binary_cross_entropy_with_logits(out["obj"], pos.float())
    if not pos.any():
        return obj_loss
    heat, reg, gt = out["heat"][pos], out["reg"][pos], gt[pos]
    B, _, Hf, Wf = heat.shape
    dev = heat.device
    gx, gy = (gt[:, 0] + gt[:, 2]) / 2 * Wf, (gt[:, 1] + gt[:, 3]) / 2 * Hf   # centre in cell units
    wc, hc = (gt[:, 2] - gt[:, 0]) * Wf, (gt[:, 3] - gt[:, 1]) * Hf
    sigma = (0.1 * torch.maximum(wc, hc)).clamp(min=1.0)

    # 1) where is the target: cross-entropy of a spatial softmax vs a Gaussian around the centre
    xs = torch.arange(Wf, device=dev).float().view(1, 1, Wf) + 0.5
    ys = torch.arange(Hf, device=dev).float().view(1, Hf, 1) + 0.5
    d2 = (xs - gx.view(B, 1, 1)) ** 2 + (ys - gy.view(B, 1, 1)) ** 2
    target = torch.exp(-d2 / (2 * sigma.view(B, 1, 1) ** 2))
    target = (target / target.sum((1, 2), keepdim=True)).flatten(1)
    heat_loss = -(target * F.log_softmax(heat.flatten(1), 1)).sum(1).mean()

    # 2) what box: regress on the 3x3 cells around the centre cell
    ix, iy = gx.long().clamp(0, Wf - 1), gy.long().clamp(0, Hf - 1)
    ar = torch.arange(B, device=dev)
    l1 = giou = 0.0
    for oy in (-1, 0, 1):
        for ox in (-1, 0, 1):
            jx, jy = (ix + ox).clamp(0, Wf - 1), (iy + oy).clamp(0, Hf - 1)
            pred = decode(reg[ar, :, jy, jx], jx, jy, Hf, Wf)
            l1 = l1 + F.l1_loss(pred, gt)
            giou = giou + generalized_box_iou_loss(pred, gt, reduction="mean")
    return obj_loss + heat_loss + 5 * l1 / 9 + giou / 9


@torch.no_grad()
def eval_loss(model, loader, device):
    model.eval()
    tot, n = 0.0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        tot += loss_fn(model(x), y).item() * len(y)
        n += len(y)
    return tot / max(n, 1)

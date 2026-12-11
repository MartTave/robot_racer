"""Run the trained MobileNetV2 + MLP box regressor.  Edit the settings below, then run:

    uv run python inference.py

- INPUT_IMAGES empty  -> run on the TEST videos of dataset_voc only and draw GT (green) +
                         prediction (red) with the IoU; prints the mean IoU on the test set.
- INPUT_IMAGES filled -> predict a box on those images (no GT), drawn in red.
Results are saved under OUT_DIR.
"""
import csv
import os

import cv2
import numpy as np
import torch
from torchvision.ops import box_iou

from box_model import (WEIGHTS, MobileNetV2BoxMLP, get_device, list_samples, read_box,
                       split_videos, to_tensor)

# ----------------------------------------------------------------------------- settings
INPUT_IMAGES = []         # e.g. ["frame.jpg", "other.jpg"]; leave empty to use the dataset
OUT_DIR = "predictions"
CSV_NAME = "predictions.csv"   # written in OUT_DIR: one row per image, prediction + ground truth
GT_COLOR, PRED_COLOR = (0, 255, 0), (0, 0, 255)   # BGR: green / red
THRESHOLD = 0.5           # "there is a target" probability needed to output a box
CSV_COLUMNS = ["video", "frame", "image", "gt_has_target", "gt_x1", "gt_y1", "gt_x2", "gt_y2",
               "p_target", "pred_found", "pred_x1", "pred_y1", "pred_x2", "pred_y2", "iou", "result"]


def load_model(device):
    model = MobileNetV2BoxMLP(pretrained=False)
    model.load_state_dict(torch.load(WEIGHTS, map_location="cpu"))
    return model.to(device).eval()


@torch.no_grad()
def predict_raw(model, bgr, device):
    """Returns (box, present): the predicted box in original-image pixels (x1, y1, x2, y2) whatever the
    probability, and present = probability that there is a target."""
    h, w = bgr.shape[:2]
    x = to_tensor(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))[None].to(device)
    boxes, present = model.predict(x)
    return boxes[0].cpu() * torch.tensor([w, h, w, h]), present[0].item()


def predict_box(model, bgr, device):
    """Returns (box, present): box in original-image pixels (x1, y1, x2, y2) or None when the
    no-target output says there is no target (present < THRESHOLD); present = probability."""
    box, present = predict_raw(model, bgr, device)
    return (box if present >= THRESHOLD else None), present


def draw_box(img, box, color, t):
    x1, y1, x2, y2 = [int(round(float(v))) for v in box]
    cv2.rectangle(img, (x1, y1), (x2, y2), color, t)


def put_text(img, text, fs, t):
    pos = (20, int(50 * fs) + 10)
    cv2.putText(img, text, pos, cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), t + 2)
    cv2.putText(img, text, pos, cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), t)


def run_images(model, device):
    os.makedirs(OUT_DIR, exist_ok=True)
    fcsv = open(f"{OUT_DIR}/{CSV_NAME}", "w", newline="")
    wcsv = csv.writer(fcsv)
    wcsv.writerow(CSV_COLUMNS)
    for path in INPUT_IMAGES:
        bgr = cv2.imread(path)
        raw, p = predict_raw(model, bgr, device)
        pr = raw if p >= THRESHOLD else None
        wcsv.writerow(["", "", path, "", "", "", "", "", f"{p:.4f}", int(pr is not None),
                       *[f"{float(c):.1f}" for c in raw], "", ""])
        t, fs = max(2, bgr.shape[1] // 500), bgr.shape[1] / 1000
        if pr is None:
            print(f"{path}: NO TARGET (p={p:.2f})")
            put_text(bgr, f"NO TARGET  p={p:.2f}", fs, t)
        else:
            print(f"{path}: box = ({pr[0]:.0f},{pr[1]:.0f}) - ({pr[2]:.0f},{pr[3]:.0f})  p={p:.2f}")
            draw_box(bgr, pr, PRED_COLOR, t)
            put_text(bgr, f"PRED (red)  p={p:.2f}", fs, t)
        out = f"{OUT_DIR}/{os.path.basename(path)}"
        cv2.imwrite(out, bgr)
        print("  saved", out)
    fcsv.close()
    print(f"predictions: {OUT_DIR}/{CSV_NAME}")


def run_dataset(model, device):
    """Test set only: the videos the model never saw during training or model selection.
    Frames without target (GT box 0 0 0 0) are included: the model should answer NO TARGET."""
    _, _, test_v = split_videos()
    ious, hit, fp, tn, miss = [], 0, 0, 0, 0
    os.makedirs(OUT_DIR, exist_ok=True)
    fcsv = open(f"{OUT_DIR}/{CSV_NAME}", "w", newline="")
    wcsv = csv.writer(fcsv)
    wcsv.writerow(CSV_COLUMNS)
    for v in test_v:
        os.makedirs(f"{OUT_DIR}/{v}", exist_ok=True)
        for img_path, xml_path in list_samples([v]):
            bgr = cv2.imread(img_path)
            raw, p = predict_raw(model, bgr, device)
            pr = raw if p >= THRESHOLD else None
            gt = torch.tensor(read_box(xml_path))
            has_gt = bool(gt[2] > gt[0])
            iou = ""
            t, fs = max(2, bgr.shape[1] // 500), bgr.shape[1] / 1000
            if has_gt:
                draw_box(bgr, gt, GT_COLOR, t)
                iou = box_iou(pr[None], gt[None]).item() if pr is not None else 0.0
                ious.append(iou)
                hit, miss = hit + (pr is not None), miss + (pr is None)
                txt = f"GT (green)  PRED (red)  p={p:.2f}  IoU={iou:.2f}"
            else:
                fp, tn = fp + (pr is not None), tn + (pr is None)
                txt = f"GT: no target  p={p:.2f}  " + ("FALSE POSITIVE" if pr is not None else "OK")
            if pr is not None:
                draw_box(bgr, pr, PRED_COLOR, t)
            put_text(bgr, txt, fs, t)
            cv2.imwrite(f"{OUT_DIR}/{v}/{os.path.basename(img_path)}", bgr)
            result = ("hit" if pr is not None else "miss") if has_gt else ("false_positive" if pr is not None else "true_negative")
            name = os.path.splitext(os.path.basename(img_path))[0]
            wcsv.writerow([v, int(name.split("_")[-1]), f"{v}/{os.path.basename(img_path)}", int(has_gt),
                           *[f"{float(c):.1f}" for c in gt], f"{p:.4f}", int(pr is not None),
                           *[f"{float(c):.1f}" for c in raw], f"{iou:.4f}" if has_gt else "", result])
    fcsv.close()
    n_pos, n_neg = hit + miss, fp + tn
    if n_pos + n_neg == 0:
        print("no test videos (TEST_VIDEOS is empty in box_model.py)")
        return
    print(f"TEST: {n_pos + n_neg} images ({n_pos} with a target, {n_neg} without)")
    if n_pos:
        a = np.array(ious)
        print(f"  frames with target: found {hit}/{n_pos}, mean IoU {a.mean():.3f} "
              f"(missed count as 0), IoU>=0.5: {np.mean(a >= 0.5):.2f}, IoU>=0.75: {np.mean(a >= 0.75):.2f}")
    if n_neg:
        print(f"  frames without target: correctly rejected {tn}/{n_neg}, false positives {fp}")
    print(f"saved to {OUT_DIR}/<video>/ for {test_v}")
    print(f"predictions + ground truth: {OUT_DIR}/{CSV_NAME}")


def main():
    device = get_device()
    model = load_model(device)
    run_images(model, device) if INPUT_IMAGES else run_dataset(model, device)


if __name__ == "__main__":
    main()

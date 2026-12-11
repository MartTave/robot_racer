"""Train the MobileNetV2 + MLP bounding-box regressor.  Edit the settings below, then run:

    uv add torch torchvision      # once
    uv run python train.py

Prints train loss and val loss every epoch, saves the weights with the lowest val loss,
then scores the test videos once with those weights.
"""
import torch

from box_model import (WEIGHTS, BoxDataset, MobileNetV2BoxMLP, eval_loss, get_device,
                       list_samples, loss_fn, split_videos)

# ----------------------------------------------------------------------------- settings
EPOCHS = 30
FREEZE_EPOCHS = 5     # epochs with the backbone frozen (only the MLP head trains)
BATCH = 16            # 448x256 input: 16 should fit on a 6 GB GPU (960x544 only fit 4)
LR = 1e-4             # MLP head learning rate (the backbone uses LR * 0.1)
WORKERS = 2
# image size, val/test videos and weights path are in box_model.py


def make_loader(samples, train):
    return torch.utils.data.DataLoader(
        BoxDataset(samples, train), batch_size=BATCH, shuffle=train, num_workers=WORKERS,
        drop_last=train and len(samples) > BATCH)


def main():
    device = get_device()
    train_v, val_v, test_v = split_videos()
    tr, va, te = (list_samples(v) for v in (train_v, val_v, test_v))
    print(f"device={device}  train={len(tr)} ({len(train_v)} videos)  "
          f"val={len(va)} {val_v}  test={len(te)} {test_v}")

    tl = make_loader(tr, True)
    vl = make_loader(va, False) if va else None

    model = MobileNetV2BoxMLP().to(device)
    opt = torch.optim.AdamW([{"params": model.head_params(), "lr": LR},
                             {"params": model.backbone.parameters(), "lr": LR * 0.1}],
                            weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)

    best = float("inf")
    for ep in range(1, EPOCHS + 1):
        for p in model.backbone.parameters():
            p.requires_grad = ep > FREEZE_EPOCHS
        model.train()
        tot = 0.0
        for x, y in tl:
            x, y = x.to(device), y.to(device)
            loss = loss_fn(model(x), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item()
        sched.step()
        train_l = tot / len(tl)
        msg = f"epoch {ep:3d}/{EPOCHS}  train loss {train_l:.4f}"
        score = train_l
        if vl:
            score = eval_loss(model, vl, device)
            msg += f"  val loss {score:.4f}"
        print(msg, flush=True)
        if score < best:  # keep the weights with the lowest val loss
            best = score
            torch.save(model.state_dict(), WEIGHTS)
    print(f"best weights saved to {WEIGHTS}")




if __name__ == "__main__":
    main()

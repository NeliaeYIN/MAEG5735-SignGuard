"""Train a SignGuard classifier on GTSRB.

Examples
--------
python src/train.py --model sgnet --aug degrade --epochs 20 --tag sgnet_degrade
python src/train.py --model mlp   --aug basic   --epochs 20 --tag mlp_basic
"""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from augment import Augment, to_float
from config import IMG_SIZE, MODEL_DIR, RESULT_DIR, SEED
from data import load_data
from models import count_params, make_model, model_size_mb


class ArrayDataset(Dataset):
    def __init__(self, x, y, aug=None):
        self.x = torch.from_numpy(x)
        self.y = torch.from_numpy(y)
        self.aug = aug

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        x = self.x[i:i + 1]
        x = to_float(x)
        if self.aug is not None:
            x = self.aug(x)
        return x[0], self.y[i]


def class_weights(y, num_classes=43):
    counts = np.bincount(y, minlength=num_classes).astype(np.float64)
    w = 1.0 / np.sqrt(np.maximum(counts, 1))
    w = w / w.mean()
    return torch.tensor(w, dtype=torch.float32)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    correct = total = 0
    loss_sum = 0.0
    crit = nn.CrossEntropyLoss(reduction="sum")
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        out = model(x)
        loss_sum += crit(out, y).item()
        correct += (out.argmax(1) == y).sum().item()
        total += y.numel()
    return correct / total, loss_sum / total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="sgnet", choices=["sgnet", "wide", "mlp"])
    ap.add_argument("--aug", default="degrade", choices=["none", "basic", "degrade"])
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--wd", type=float, default=5e-4)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--limit", type=int, default=0, help="debug: use only N training images")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    tag = args.tag or f"{args.model}_{args.aug}"
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(args.threads)
    use_cuda = torch.cuda.is_available() and args.device != "cpu"
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested but not available")
    device = torch.device("cuda" if use_cuda else "cpu")
    if use_cuda:
        torch.backends.cudnn.benchmark = True
        torch.cuda.manual_seed_all(args.seed)

    data = load_data()
    x_tr, y_tr = data["x_train"], data["y_train"]
    x_val, y_val = data["x_val"], data["y_val"]
    if args.limit:
        x_tr, y_tr = x_tr[:args.limit], y_tr[:args.limit]

    aug = None
    if args.aug == "basic":
        aug = Augment(geometric=True, photometric=True, degradation=False, seed=args.seed)
    elif args.aug == "degrade":
        aug = Augment(geometric=True, photometric=True, degradation=True,
                      p_degrade=0.6, max_severity=3, seed=args.seed)

    train_ds = ArrayDataset(x_tr, y_tr, aug)
    val_ds = ArrayDataset(x_val, y_val, None)
    train_ld = DataLoader(train_ds, batch_size=args.batch, shuffle=True,
                          num_workers=0, drop_last=True)
    val_ld = DataLoader(val_ds, batch_size=256, shuffle=False, num_workers=0)

    model = make_model(args.model, IMG_SIZE).to(device)
    weights = class_weights(y_tr).to(device) if args.model != "mlp" else None
    crit = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.05)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    steps = max(1, len(train_ld)) * args.epochs
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, total_steps=steps, pct_start=0.25, div_factor=10,
        final_div_factor=100)

    print(f"[{tag}] device={device.type} params={count_params(model) / 1e3:.1f}k "
          f"size={model_size_mb(model):.2f}MB train={len(train_ds)} val={len(val_ds)} "
          f"epochs={args.epochs} batch={args.batch}", flush=True)

    hist = []
    best_acc, best_epoch = 0.0, -1
    t_start = time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        run_loss = run_correct = run_total = 0
        for x, y in train_ld:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            out = model(x)
            loss = crit(out, y)
            loss.backward()
            opt.step()
            sched.step()
            run_loss += loss.item() * y.numel()
            run_correct += (out.argmax(1) == y).sum().item()
            run_total += y.numel()
        val_acc, val_loss = evaluate(model, val_ld, device)
        tr_acc, tr_loss = run_correct / run_total, run_loss / run_total
        dt = time.time() - t0
        hist.append(dict(epoch=ep, train_loss=tr_loss, train_acc=tr_acc,
                         val_loss=val_loss, val_acc=val_acc, seconds=dt))
        marker = ""
        if val_acc > best_acc:
            best_acc, best_epoch = val_acc, ep
            torch.save({"model": args.model, "img_size": IMG_SIZE, "state": model.state_dict(),
                        "val_acc": val_acc, "epoch": ep, "config": vars(args)},
                       MODEL_DIR / f"{tag}.pt")
            marker = " *"
        print(f"  ep{ep:02d} loss={tr_loss:.3f} acc={tr_acc:.4f} "
              f"val_loss={val_loss:.3f} val_acc={val_acc:.4f} {dt:.1f}s{marker}", flush=True)

    with open(RESULT_DIR / f"train_{tag}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(hist[0]))
        w.writeheader()
        w.writerows(hist)
    if device.type == "cuda":
        torch.cuda.synchronize()
    meta = dict(tag=tag, model=args.model, aug=args.aug, epochs=args.epochs,
                device=device.type,
                best_val_acc=best_acc, best_epoch=best_epoch,
                params=count_params(model), size_mb=model_size_mb(model),
                train_seconds=time.time() - t_start, config=vars(args))
    with open(RESULT_DIR / f"train_{tag}.json", "w") as f:
        json.dump(meta, f, indent=2)
    print(f"[{tag}] best val acc {best_acc:.4f} @ep{best_epoch}  "
          f"total {time.time() - t_start:.0f}s", flush=True)


if __name__ == "__main__":
    main()

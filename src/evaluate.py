"""Evaluate a trained model: clean accuracy, robustness, calibration, safety, latency."""
import argparse
import json
import time

import numpy as np
import torch
import torch.nn as nn

from augment import to_float
from config import (CORRUPTIONS, CRITICAL_CLASSES, IMG_SIZE, MODEL_DIR, NUM_CLASSES,
                    RESULT_DIR, SPEED_LIMIT_CLASSES)
from data import load_data
from degrade import apply_corruption
from models import count_params, make_model, model_size_mb


def macro_f1(cm):
    tp = np.diag(cm).astype(float)
    fp = cm.sum(0) - tp
    fn = cm.sum(1) - tp
    f1 = 2 * tp / np.maximum(2 * tp + fp + fn, 1e-9)
    return float(f1.mean())


@torch.inference_mode()
def logits_of(model, x_uint8, batch=256):
    model.eval()
    dev = next(model.parameters()).device
    out = []
    for i in range(0, len(x_uint8), batch):
        xb = to_float(torch.from_numpy(x_uint8[i:i + batch])).to(dev)
        out.append(model(xb).cpu())
    return torch.cat(out, 0)


@torch.inference_mode()
def logits_corrupted(model, x_uint8, kind, severity, batch=256, angle=35.0):
    model.eval()
    dev = next(model.parameters()).device
    out = []
    for i in range(0, len(x_uint8), batch):
        xb = to_float(torch.from_numpy(x_uint8[i:i + batch]))
        if kind != "clean":
            xb = apply_corruption(xb, kind, severity, angle=angle)
        out.append(model(xb.to(dev)).cpu())
    return torch.cat(out, 0)


def fit_temperature(logits, y):
    """Grid search on the validation split: minimise NLL of softmax(z / T)."""
    best_T, best_nll = 1.0, float("inf")
    for T in np.arange(0.2, 4.01, 0.05):
        nll = nn.functional.cross_entropy(logits / T, y).item()
        if nll < best_nll:
            best_T, best_nll = float(T), nll
    return best_T


def ece(probs, y, bins=15):
    conf, pred = probs.max(1), probs.argmax(1)
    acc = (pred == y).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.sum():
            total += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return float(total)


def risk_coverage(probs, y):
    conf, pred = probs.max(1), probs.argmax(1)
    order = np.argsort(-conf)
    correct = (pred[order] == y[order])
    n = len(y)
    cov = np.arange(1, n + 1) / n
    risk = 1 - np.cumsum(correct) / np.arange(1, n + 1)
    return cov, risk, conf, pred


def latency(model, runs=200):
    model.cpu().eval()
    torch.set_num_threads(1)
    x = torch.randn(1, 3, IMG_SIZE, IMG_SIZE)
    with torch.inference_mode():
        for _ in range(20):
            model(x)
        t0 = time.perf_counter()
        for _ in range(runs):
            model(x)
        single = (time.perf_counter() - t0) / runs * 1000
    torch.set_num_threads(16)
    xb = torch.randn(32, 3, IMG_SIZE, IMG_SIZE)
    with torch.inference_mode():
        for _ in range(5):
            model(xb)
        t0 = time.perf_counter()
        for _ in range(20):
            model(xb)
        batch32 = (time.perf_counter() - t0) / 20 * 1000
    return dict(single_ms=round(single, 2), batch32_ms=round(batch32, 2),
                fps_single=round(1000 / single, 1), throughput=round(32 * 1000 / batch32, 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--stress_sev", type=int, default=3)
    ap.add_argument("--risk_budget", type=float, default=0.02)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    device = torch.device("cuda" if (torch.cuda.is_available() and args.device != "cpu") else "cpu")

    ckpt = torch.load(MODEL_DIR / f"{args.tag}.pt", map_location="cpu", weights_only=False)
    model = make_model(ckpt["model"], ckpt.get("img_size", IMG_SIZE))
    model.load_state_dict(ckpt["state"])
    model.to(device).eval()

    data = load_data()
    x_te, y_te = data["x_test"], data["y_test"]
    x_va, y_va = data["x_val"], data["y_val"]

    # ---- temperature scaling fitted on the validation split -----------------
    logits_va = logits_of(model, x_va)
    T = fit_temperature(logits_va, torch.from_numpy(y_va))
    raw_probs = torch.softmax(logits_of(model, x_te), 1).numpy()
    probs = torch.softmax(logits_of(model, x_te) / T, 1).numpy()
    pred = probs.argmax(1)

    cm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    for t, p in zip(y_te, pred):
        cm[t, p] += 1
    acc = float((pred == y_te).mean())
    top3 = float(np.mean([y_te[i] in np.argsort(-probs[i])[:3] for i in range(len(y_te))]))

    # ---- robustness sweep ---------------------------------------------------
    rob = {}
    for kind in CORRUPTIONS:
        row = []
        for s in range(1, 6):
            lg = logits_corrupted(model, x_te, kind, s)
            row.append(round(float((lg.argmax(1).numpy() == y_te).mean()), 4))
        rob[kind] = row
    clean_lg = logits_corrupted(model, x_te, "clean", 0)
    clean_acc = round(float((clean_lg.argmax(1).numpy() == y_te).mean()), 4)
    mean_sev = float(np.mean([np.mean(v) for v in rob.values()]))

    # ---- stress set: every image hit by one corruption at fixed severity -----
    lg_all = torch.zeros(len(x_te), NUM_CLASSES)
    for j, kind in enumerate(CORRUPTIONS):
        sel = np.arange(j, len(x_te), len(CORRUPTIONS))
        lg_all[sel] = logits_corrupted(model, x_te[sel], kind, args.stress_sev)
    probs_stress = torch.softmax(lg_all / T, 1).numpy()
    stress_acc = float((probs_stress.argmax(1) == y_te).mean())

    cov, risk, conf, pred_s = risk_coverage(probs_stress, y_te)
    ok = np.where(risk <= args.risk_budget)[0]
    tau = float(np.sort(conf)[::-1][ok[-1]]) if len(ok) else 1.0
    keep = conf >= tau
    sel_acc = float((pred_s[keep] == y_te[keep]).mean())
    crit = np.isin(y_te, CRITICAL_CLASSES)
    crit_recall = float((pred_s[crit & keep] == y_te[crit & keep]).mean()) if (crit & keep).any() else 0.0
    stop = y_te == 14
    stop_recall = float((pred_s[stop & keep] == 14).mean()) if (stop & keep).any() else 0.0

    over = under = 0
    for t, p in zip(y_te, pred):
        if t in SPEED_LIMIT_CLASSES and p in SPEED_LIMIT_CLASSES:
            d = SPEED_LIMIT_CLASSES[p] - SPEED_LIMIT_CLASSES[t]
            over += d >= 20
            under += d <= -20
    over_acc = under_acc = 0
    for t, p, k in zip(y_te, pred_s, keep):
        if k and t in SPEED_LIMIT_CLASSES and p in SPEED_LIMIT_CLASSES:
            d = SPEED_LIMIT_CLASSES[p] - SPEED_LIMIT_CLASSES[t]
            over_acc += d >= 20
            under_acc += d <= -20

    lat = latency(model)
    result = dict(
        tag=args.tag, model=ckpt["model"], device=device.type, temperature=T,
        clean_acc=clean_acc, test_acc=acc, macro_f1=macro_f1(cm), top3=top3,
        ece_raw=ece(raw_probs, y_te), ece=ece(probs, y_te),
        params=count_params(model), size_mb=model_size_mb(model),
        robustness=rob, mean_severity_acc=mean_sev,
        stress_severity=args.stress_sev, stress_acc=stress_acc,
        risk_budget=args.risk_budget, tau=tau, coverage=float(keep.mean()),
        selective_acc=sel_acc, critical_recall=crit_recall, stop_recall=stop_recall,
        speed_over_20=over, speed_under_20=under,
        speed_over_20_accepted=over_acc, speed_under_20_accepted=under_acc,
        per_class_recall=(np.diag(cm) / np.maximum(cm.sum(1), 1)).round(4).tolist(),
        confusion=cm.tolist(), latency=lat,
        val_acc=ckpt.get("val_acc"), best_epoch=ckpt.get("epoch"),
    )
    with open(RESULT_DIR / f"eval_{args.tag}.json", "w") as f:
        json.dump(result, f, indent=2)
    np.savez_compressed(RESULT_DIR / f"probs_{args.tag}.npz", probs=probs, y=y_te,
                        probs_stress=probs_stress, cov=cov[::20], risk=risk[::20])
    show = {k: v for k, v in result.items() if k not in ("confusion", "per_class_recall")}
    print(json.dumps(show, indent=2))


if __name__ == "__main__":
    main()

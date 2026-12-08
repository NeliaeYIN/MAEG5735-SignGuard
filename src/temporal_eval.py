"""Measure the effect of temporal voting on a flickering 5-frame sequence.

Each test image is rendered 5 times with independent random degradations
(severity 2-4). We compare single-frame decisions with 3- and 5-frame votes.
"""
import json
import random

import numpy as np
import torch

from augment import to_float
from config import IMG_SIZE, MODEL_DIR, RESULT_DIR
from data import load_data
from degrade import SEVERITY, apply_corruption
from models import make_model

N_IMAGES = 200
SEQ = 8


def main(tag="sgnet_degrade"):
    torch.set_num_threads(16)
    ckpt = torch.load(MODEL_DIR / f"{tag}.pt", map_location="cpu", weights_only=False)
    model = make_model(ckpt["model"], ckpt.get("img_size", IMG_SIZE))
    model.load_state_dict(ckpt["state"])
    model.eval()

    data = load_data()
    x, y = data["x_test"], data["y_test"]
    rng = random.Random(0)
    np.random.seed(0)
    idx = np.random.choice(len(x), N_IMAGES, replace=False)

    frames, labels = [], []
    for i in idx:
        base = to_float(torch.from_numpy(x[i:i + 1]))
        for _ in range(SEQ):
            kind = rng.choice(list(SEVERITY))
            sev = rng.randint(2, 4)
            frames.append(apply_corruption(base, kind, sev, angle=rng.uniform(0, 180))[0])
            labels.append(y[i])
    xb = torch.stack(frames)

    probs = []
    with torch.inference_mode():
        for i in range(0, len(xb), 256):
            probs.append(torch.softmax(model(xb[i:i + 256]), 1).numpy())
    probs = np.concatenate(probs, 0).reshape(N_IMAGES, SEQ, -1)
    labels = np.array(labels).reshape(N_IMAGES, SEQ)

    single_pred = probs.argmax(2)
    single_acc = float((single_pred == labels).mean())
    single_flicker = float(np.mean([(np.diff(p) != 0).mean() for p in single_pred]))

    out = dict(single=dict(acc=single_acc, flicker=single_flicker))
    for k in (3, 5):
        accs, flights = [], []
        for s in range(N_IMAGES):
            votes, preds = np.zeros(43), []
            for t in range(SEQ):
                votes = votes + probs[s, t]
                if t < k - 1:
                    preds.append(None)
                else:
                    preds.append(int(votes.argmax()))
            valid = [p for p in preds if p is not None]
            accs.extend([p == labels[s, t] for t, p in enumerate(preds) if p is not None])
            flights.append((np.diff(valid) != 0).mean() if len(valid) > 1 else 0.0)
        out[f"vote{k}"] = dict(acc=float(np.mean(accs)), flicker=float(np.mean(flights)))
    json.dump(out, open(RESULT_DIR / "temporal.json", "w"), indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    import sys

    main(sys.argv[1] if len(sys.argv) > 1 else "sgnet_degrade")

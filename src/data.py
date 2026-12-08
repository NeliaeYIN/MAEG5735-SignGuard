"""GTSRB loading, ROI cropping and caching."""
import csv
import io
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

from config import CACHE_DIR, DATA_DIR, DATA_RAW, IMG_SIZE, NUM_CLASSES, SEED

TRAIN_ZIP = "GTSRB_Final_Training_Images.zip"
TEST_ZIP = "GTSRB_Final_Test_Images.zip"
GT_ZIP = "GTSRB_Final_Test_GT.zip"


def ensure_extracted():
    """Extract the official archives once into data/gtsrb/."""
    marker = DATA_DIR / ".extracted"
    if marker.exists():
        return
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for name in (TRAIN_ZIP, TEST_ZIP, GT_ZIP):
        path = DATA_RAW / name
        if not path.exists():
            continue
        with zipfile.ZipFile(path) as z:
            z.extractall(DATA_DIR)
    marker.write_text("ok", encoding="utf-8")


def _read_ppm(path):
    with Image.open(path) as im:
        return im.convert("RGB")


def _crop_resize(im, bbox, size):
    x1, y1, x2, y2 = bbox
    # keep a small margin so the sign border is visible
    w, h = x2 - x1, y2 - y1
    mx, my = int(0.08 * w), int(0.08 * h)
    x1, y1 = max(0, x1 - mx), max(0, y1 - my)
    x2, y2 = min(im.width, x2 + mx), min(im.height, y2 + my)
    if x2 <= x1 or y2 <= y1:
        x1, y1, x2, y2 = 0, 0, im.width, im.height
    return im.crop((x1, y1, x2, y2)).resize((size, size), Image.BILINEAR)


def _load_train(size):
    root = DATA_DIR / "GTSRB" / "Final_Training" / "Images"
    images, labels = [], []
    for cls_dir in sorted(root.iterdir()):
        if not cls_dir.is_dir():
            continue
        label = int(cls_dir.name)
        with open(cls_dir / f"GT-{cls_dir.name}.csv", newline="") as f:
            for row in csv.DictReader(f, delimiter=";"):
                im = _read_ppm(cls_dir / row["Filename"])
                bbox = (int(row["Roi.X1"]), int(row["Roi.Y1"]),
                        int(row["Roi.X2"]), int(row["Roi.Y2"]))
                images.append(np.asarray(_crop_resize(im, bbox, size), dtype=np.uint8))
                labels.append(label)
    return np.stack(images), np.asarray(labels, dtype=np.int64)


def _load_test(size):
    root = DATA_DIR / "GTSRB" / "Final_Test" / "Images"
    csv_path = DATA_DIR / "GTSRB" / "GT-final_test.csv"
    if not csv_path.exists():
        csv_path = DATA_DIR / "GT-final_test.csv"
    images, labels = [], []
    with open(csv_path, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f, delimiter=";"):
            im = _read_ppm(root / row["Filename"])
            bbox = (int(row["Roi.X1"]), int(row["Roi.Y1"]),
                    int(row["Roi.X2"]), int(row["Roi.Y2"]))
            images.append(np.asarray(_crop_resize(im, bbox, size), dtype=np.uint8))
            labels.append(int(row["ClassId"]))
    return np.stack(images), np.asarray(labels, dtype=np.int64)


def load_data(size=IMG_SIZE):
    """Return dict with train/val/test arrays (uint8 NHWC) and labels."""
    ensure_extracted()
    cache = CACHE_DIR / f"gtsrb_{size}.npz"
    if cache.exists():
        d = np.load(cache)
        return {k: d[k] for k in ("x_train", "y_train", "x_val", "y_val", "x_test", "y_test")}

    x_train_all, y_train_all = _load_train(size)
    x_test, y_test = _load_test(size)

    rng = np.random.default_rng(SEED)
    idx = rng.permutation(len(x_train_all))
    n_val = int(0.1 * len(idx))
    val_idx, tr_idx = idx[:n_val], idx[n_val:]
    data = {
        "x_train": x_train_all[tr_idx], "y_train": y_train_all[tr_idx],
        "x_val": x_train_all[val_idx], "y_val": y_train_all[val_idx],
        "x_test": x_test, "y_test": y_test,
    }
    np.savez_compressed(cache, **data)
    return data


if __name__ == "__main__":
    d = load_data()
    for k, v in d.items():
        print(k, v.shape, v.dtype, v.min(), v.max())
    print("classes in train:", len(np.unique(d["y_train"])), "/", NUM_CLASSES)

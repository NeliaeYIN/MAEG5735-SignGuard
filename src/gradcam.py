"""Grad-CAM visualisation for SGNet (last convolutional stage)."""
import argparse

import numpy as np
import torch
import torch.nn.functional as F

from augment import to_float
from config import FIG_DIR, IMG_SIZE, MODEL_DIR, RESULT_DIR
from data import load_data
from models import make_model


class GradCAM:
    def __init__(self, model, layer):
        self.model = model
        self.acts = None
        self.grads = None
        layer.register_forward_hook(self._fwd)
        layer.register_full_backward_hook(self._bwd)

    def _fwd(self, _m, _i, out):
        self.acts = out.detach()

    def _bwd(self, _m, _gi, go):
        self.grads = go[0].detach()

    def __call__(self, x, class_idx=None):
        self.model.zero_grad()
        logits = self.model(x)
        idx = int(logits.argmax(1)) if class_idx is None else int(class_idx)
        logits[0, idx].backward()
        w = self.grads.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((w * self.acts).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)
        cam = cam[0, 0]
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam.cpu().numpy(), idx


def overlay(img_uint8, cam, alpha=0.45):
    import matplotlib.cm as cm
    heat = cm.jet(cam)[..., :3]
    base = img_uint8.astype(np.float32) / 255.0
    out = (1 - alpha) * base + alpha * heat
    return (np.clip(out, 0, 1) * 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="sgnet_degrade")
    args = ap.parse_args()
    ckpt = torch.load(MODEL_DIR / f"{args.tag}.pt", map_location="cpu", weights_only=False)
    model = make_model(ckpt["model"], ckpt.get("img_size", IMG_SIZE))
    model.load_state_dict(ckpt["state"])
    model.eval()
    layer = model.features[6] if hasattr(model, "features") else model.net[0]
    cam_gen = GradCAM(model, layer)

    data = load_data()
    x_te = data["x_test"]
    np.random.seed(0)
    idxs = np.random.choice(len(x_te), 12, replace=False)
    cams, imgs = [], []
    for i in idxs:
        x = to_float(torch.from_numpy(x_te[i:i + 1]))
        cam, _ = cam_gen(x)
        cams.append(cam)
        imgs.append(x_te[i])
    np.savez_compressed(RESULT_DIR / "gradcam_samples.npz",
                        imgs=np.stack(imgs), cams=np.stack(cams), idx=idxs)
    print("saved", len(idxs), "Grad-CAM samples")


if __name__ == "__main__":
    main()

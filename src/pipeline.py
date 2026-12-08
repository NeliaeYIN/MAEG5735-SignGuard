"""End-to-end inference pipeline: ROI proposal -> CNN classification -> voting -> decision."""
from collections import deque

import cv2
import numpy as np
import torch

from augment import to_float
from config import CLASS_NAMES, IMG_SIZE, MODEL_DIR
from models import make_model


class SignDetector:
    """Classical HSV + shape proposal of sign candidates (works on the demo scene)."""

    def __init__(self, min_area=600):
        self.min_area = min_area

    def detect(self, frame_bgr):
        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        masks = []
        # red (two hue wraparounds), blue and yellow signs
        for lo, hi in [((0, 90, 60), (10, 255, 255)), ((170, 90, 60), (180, 255, 255)),
                       ((100, 90, 50), (130, 255, 255)), ((18, 90, 70), (35, 255, 255))]:
            masks.append(cv2.inRange(hsv, np.array(lo), np.array(hi)))
        mask = cv2.morphologyEx(np.max(masks, axis=0), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        boxes = []
        for c in cnts:
            area = cv2.contourArea(c)
            if area < self.min_area:
                continue
            x, y, w, h = cv2.boundingRect(c)
            if not 0.55 < w / max(h, 1) < 1.8:
                continue
            boxes.append((x, y, w, h))
        return boxes


class SignClassifier:
    def __init__(self, tag="sgnet_degrade", threads=8):
        ckpt = torch.load(MODEL_DIR / f"{tag}.pt", map_location="cpu", weights_only=False)
        self.model = make_model(ckpt["model"], ckpt.get("img_size", IMG_SIZE))
        self.model.load_state_dict(ckpt["state"])
        self.model.eval()
        torch.set_num_threads(threads)

    @torch.inference_mode()
    def probs(self, crops_bgr):
        if not crops_bgr:
            return np.zeros((0, len(CLASS_NAMES)), dtype=np.float32)
        batch = []
        for c in crops_bgr:
            rgb = cv2.cvtColor(cv2.resize(c, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA),
                               cv2.COLOR_BGR2RGB)
            batch.append(torch.from_numpy(rgb).permute(2, 0, 1).float() / 127.5 - 1.0)
        x = torch.stack(batch)
        return torch.softmax(self.model(x), 1).numpy()


class TemporalVoter:
    """Majority vote over a sliding window; suppresses single-frame flicker."""

    def __init__(self, window=5, min_votes=3):
        self.window = window
        self.min_votes = min_votes
        self.hist = deque(maxlen=window)

    def update(self, cls, conf):
        self.hist.append((int(cls), float(conf)))
        votes = {}
        for c, p in self.hist:
            votes[c] = votes.get(c, 0.0) + p
        best = max(votes, key=votes.get)
        n = sum(1 for c, _ in self.hist if c == best)
        stable = n >= self.min_votes and len(self.hist) >= self.min_votes
        return best, stable, votes[best] / max(sum(votes.values()), 1e-9)


class SignGuardPipeline:
    def __init__(self, tag="sgnet_degrade", tau=0.90, margin=0.15, voter_window=5):
        self.detector = SignDetector()
        self.clf = SignClassifier(tag)
        self.tau = tau
        self.margin = margin
        self.voter = TemporalVoter(window=voter_window, min_votes=3)
        self.last = None

    def crop(self, frame, box, margin=None):
        x, y, w, h = box
        m = self.margin if margin is None else margin
        H, W = frame.shape[:2]
        x1 = max(0, int(x - m * w)); y1 = max(0, int(y - m * h))
        x2 = min(W, int(x + w + m * w)); y2 = min(H, int(y + h + m * h))
        return frame[y1:y2, x1:x2].copy(), (x1, y1, x2, y2)

    def step(self, frame, use_voting=True):
        """Return (drawn_frame, best_state) where state holds label/conf/decision."""
        boxes = self.detector.detect(frame)
        state = None
        if boxes:
            # keep the largest candidate (single-sign demo scene)
            box = max(boxes, key=lambda b: b[2] * b[3])
            crop, rect = self.crop(frame, box)
            probs = self.clf.probs([crop])[0]
            cls = int(probs.argmax())
            conf = float(probs[cls])
            if use_voting:
                cls_v, stable, share = self.voter.update(cls, conf)
                if cls_v != cls and share < 0.75:
                    cls_v, stable = cls, False
                label_cls, is_stable = cls_v, stable
            else:
                label_cls, is_stable = cls, True
            decision = "ACCEPT" if (conf >= self.tau and is_stable) else "CHECK"
            state = dict(box=rect, cls=label_cls, conf=conf, decision=decision,
                         name=CLASS_NAMES[label_cls], stable=is_stable,
                         top3=[(CLASS_NAMES[i], float(probs[i])) for i in np.argsort(-probs)[:3]])
        return state

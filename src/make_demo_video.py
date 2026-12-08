"""Render the SignGuard demo video: a synthetic dash-cam sequence with live inference.

The scene is generated procedurally (road, sky, roadside signs) because the
GTSRB images are small crops, not video. Each sign is a real GTSRB test crop
composited onto the road, then the *same* pipeline used in the report runs on
every frame (crop -> SGNet -> threshold -> decision), with a live HUD.

python src/make_demo_video.py --tag sgnet_degrade
"""
import argparse
import csv
import json
import time

import cv2
import imageio.v2 as imageio
import numpy as np

from config import CLASS_NAMES, DATA_DIR, DEMO_DIR, RESULT_DIR
from pipeline import SignClassifier

W, H, FPS = 1280, 720, 30
GREEN = (120, 235, 140)
AMBER = (80, 200, 255)
WHITE = (245, 245, 245)
BAR = (26, 29, 34)


def load_index():
    path = DATA_DIR / "GTSRB" / "GT-final_test.csv"
    if not path.exists():
        path = DATA_DIR / "GT-final_test.csv"
    rows = []
    with open(path, newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f, delimiter=";"):
            rows.append(dict(file=r["Filename"], cls=int(r["ClassId"]),
                             box=(int(r["Roi.X1"]), int(r["Roi.Y1"]),
                                  int(r["Roi.X2"]), int(r["Roi.Y2"]))))
    return rows


def sign_patch(path, box, size=256):
    """Crop the sign, return an RGBA patch with a feathered circular alpha."""
    from PIL import Image
    im = Image.open(path).convert("RGB")
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    m = int(0.12 * max(w, h))
    crop = im.crop((max(0, x1 - m), max(0, y1 - m),
                    min(im.width, x2 + m), min(im.height, y2 + m)))
    crop = crop.resize((size, size), Image.LANCZOS)
    arr = np.asarray(crop)
    blur = cv2.GaussianBlur(arr, (0, 0), 1.2)
    arr = cv2.addWeighted(arr, 1.6, blur, -0.6, 0)
    rgb = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)

    # alpha from the sign's own colours, so a triangle stays a triangle
    hsv = cv2.cvtColor(rgb, cv2.COLOR_BGR2HSV)
    m = np.zeros((size, size), np.uint8)
    for lo, hi in [((0, 70, 50), (12, 255, 255)), ((165, 70, 50), (180, 255, 255)),
                   ((95, 70, 40), (135, 255, 255)), ((15, 70, 60), (38, 255, 255))]:
        m |= cv2.inRange(hsv, np.array(lo), np.array(hi))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    pts = cv2.findNonZero(m)
    alpha = np.zeros((size, size), np.uint8)
    if pts is not None and len(pts) > 0.04 * size * size:
        hull = cv2.convexHull(pts)
        cv2.drawContours(alpha, [hull], -1, 255, -1)
        k = max(3, int(size * 0.08)) | 1
        alpha = cv2.dilate(alpha, np.ones((k, k), np.uint8))
    else:
        yy, xx = np.mgrid[0:size, 0:size]
        r = np.sqrt((xx - size / 2) ** 2 + (yy - size / 2) ** 2) / (size / 2)
        alpha = (np.clip((1.02 - r) / 0.10, 0, 1) * 255).astype(np.uint8)
    alpha = cv2.GaussianBlur(alpha, (0, 0), max(1.0, size * 0.012))
    return np.dstack([rgb, alpha])


def road_background(t, phase):
    img = np.zeros((H, W, 3), np.uint8)
    top = np.array([170, 140, 115], np.float32)
    bot = np.array([225, 220, 210], np.float32)
    for y in range(300):
        f = y / 300
        img[y, :] = (top * (1 - f) + bot * f)
    cv2.rectangle(img, (0, 250), (W, 300), (150, 160, 158), -1)
    rng = np.random.default_rng(7)
    x = 0
    while x < W:
        w = int(rng.integers(40, 130))
        h = int(rng.integers(15, 55))
        cv2.rectangle(img, (x, 300 - h), (x + w, 300), (135, 145, 145), -1)
        x += w + int(rng.integers(10, 40))
    tl, tr, bl, br = (W // 2 - 30, 300), (W // 2 + 30, 300), (-160, H), (W + 160, H)
    cv2.fillPoly(img, [np.array([tl, tr, br, bl], np.int32)], (72, 76, 80))
    for k in range(9):
        d = (k + (t * 0.16) % 1.0) / 9
        y0 = int(300 + d * (H - 300))
        y1 = int(300 + (d + 0.035) * (H - 300))
        w0, w1 = 2 + d * 16, 2 + (d + 0.035) * 16
        cv2.fillPoly(img, [np.array([(W // 2 - w0, y0), (W // 2 + w0, y0),
                                     (W // 2 + w1, y1), (W // 2 - w1, y1)], np.int32)],
                     (230, 232, 235))
    haze = img.copy()
    for y in range(300, 420):
        a = (420 - y) / 120 * 0.35
        cv2.line(haze, (0, y), (W, y), (210, 215, 215), 1)
    img = cv2.addWeighted(haze, 0.35, img, 0.65, 0)
    cv2.line(img, (W // 2 - 30, 300), (-160, H), (235, 235, 235), 4)
    cv2.line(img, (W // 2 + 30, 300), (W + 160, H), (235, 235, 235), 4)
    grass = img.copy()
    cv2.fillPoly(grass, [np.array([(0, 300), (W // 2 - 30, 300), (-160, H), (0, H)], np.int32)],
                 (90, 105, 70))
    cv2.fillPoly(grass, [np.array([(W, 300), (W // 2 + 30, 300), (W + 160, H), (W, H)], np.int32)],
                 (90, 105, 70))
    img = cv2.addWeighted(grass, 0.35, img, 0.65, 0)
    noise = rng.integers(-8, 9, (H, W, 1)).astype(np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    if phase == "dusk":
        img = np.clip(img.astype(np.float32) * np.array([0.62, 0.58, 0.55]), 0, 255).astype(np.uint8)
    elif phase == "rain":
        img = np.clip(img.astype(np.float32) * 0.78 + 18, 0, 255).astype(np.uint8)
        streak = img.copy()
        for _ in range(220):
            x0 = int(rng.integers(0, W))
            y0 = int(rng.integers(0, H))
            cv2.line(streak, (x0, y0), (x0 - 6, y0 + 26), (200, 210, 215), 1)
        img = cv2.addWeighted(streak, 0.35, img, 0.65, 0)
    return img


def paste_sign(img, patch, cx, cy, size, tilt=0.0):
    s = size
    dst = np.float32([[cx - s / 2, cy - s / 2], [cx + s / 2, cy - s / 2],
                      [cx + s / 2, cy + s / 2], [cx - s / 2, cy + s / 2]])
    sq = s * tilt
    src = np.float32([[0, 0], [patch.shape[1], 0],
                      [patch.shape[1], patch.shape[0]], [0, patch.shape[0]]])
    dst[0, 0] += sq
    dst[1, 0] -= sq
    M = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(patch, M, (W, H), flags=cv2.INTER_LINEAR)
    mask = warped[:, :, 3:4].astype(np.float32) / 255.0
    out = img.astype(np.float32) * (1 - mask) + warped[:, :, :3].astype(np.float32) * mask
    return np.clip(out, 0, 255).astype(np.uint8), (int(cx - s / 2), int(cy - s / 2), int(s), int(s))


def hud(frame, state, ms, phase, note=""):
    h, w = frame.shape[:2]
    cv2.rectangle(frame, (0, 0), (w, 44), BAR, -1)
    cv2.putText(frame, "SignGuard  |  traffic-sign recognition demo", (14, 29),
                cv2.FONT_HERSHEY_DUPLEX, 0.52, WHITE, 1, cv2.LINE_AA)
    fps_txt = f"SGNet  {ms:.2f} ms/sign"
    tw = cv2.getTextSize(fps_txt, cv2.FONT_HERSHEY_DUPLEX, 0.55, 1)[0][0]
    cv2.putText(frame, fps_txt, (w - tw - 16, 29), cv2.FONT_HERSHEY_DUPLEX, 0.55,
                GREEN, 1, cv2.LINE_AA)

    if state:
        x, y, bw, bh = [int(v) for v in state["box"]]
        col = GREEN if state["decision"] == "ACCEPT" else AMBER
        cv2.rectangle(frame, (x, y), (x + bw, y + bh), col, 2)
        label = f"{state['name']}   {state['conf'] * 100:.0f}%"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_DUPLEX, 0.55, 1)
        ly = max(62, y - 10)
        cv2.rectangle(frame, (x, ly - th - 8), (x + tw + 16, ly + 6), col, -1)
        cv2.putText(frame, label, (x + 8, ly), cv2.FONT_HERSHEY_DUPLEX, 0.55, BAR, 1, cv2.LINE_AA)
        bar = int(0.9 * bw)
        cv2.rectangle(frame, (x, y + bh + 8), (x + bar, y + bh + 14), (70, 74, 80), -1)
        cv2.rectangle(frame, (x, y + bh + 8), (x + int(bar * state["conf"]), y + bh + 14), col, -1)
        cv2.putText(frame, state["decision"], (x, y + bh + 34), cv2.FONT_HERSHEY_DUPLEX,
                    0.55, col, 1, cv2.LINE_AA)

    cv2.rectangle(frame, (0, h - 42), (w, h), BAR, -1)
    if state:
        top = "   ".join([f"{n} {p * 100:.0f}%" for n, p in state["top3"]])
        cv2.putText(frame, top, (14, h - 15), cv2.FONT_HERSHEY_DUPLEX, 0.45, WHITE, 1,
                    cv2.LINE_AA)
    if phase:
        tag = f"condition: {phase}"
        tw = cv2.getTextSize(tag, cv2.FONT_HERSHEY_DUPLEX, 0.45, 1)[0][0]
        cv2.putText(frame, tag, (w - tw - 16, h - 15), cv2.FONT_HERSHEY_DUPLEX, 0.45,
                    AMBER, 1, cv2.LINE_AA)
    if note:
        tw = cv2.getTextSize(note, cv2.FONT_HERSHEY_DUPLEX, 0.55, 1)[0][0]
        cv2.putText(frame, note, ((w - tw) // 2, 78), cv2.FONT_HERSHEY_DUPLEX, 0.55,
                    WHITE, 2, cv2.LINE_AA)


def card(title, sub, foot=""):
    img = np.zeros((H, W, 3), np.uint8)
    for y in range(H):
        img[y, :] = np.clip(np.array([34, 38, 45]) * (0.65 + 0.55 * y / H), 0, 255)
    tw = cv2.getTextSize(title, cv2.FONT_HERSHEY_DUPLEX, 1.35, 3)[0][0]
    cv2.putText(img, title, ((W - tw) // 2, H // 2 - 20), cv2.FONT_HERSHEY_DUPLEX, 1.35,
                WHITE, 3, cv2.LINE_AA)
    if sub:
        sw = cv2.getTextSize(sub, cv2.FONT_HERSHEY_DUPLEX, 0.62, 2)[0][0]
        cv2.putText(img, sub, ((W - sw) // 2, H // 2 + 40), cv2.FONT_HERSHEY_DUPLEX, 0.62,
                    (190, 225, 245), 2, cv2.LINE_AA)
    if foot:
        fw = cv2.getTextSize(foot, cv2.FONT_HERSHEY_DUPLEX, 0.5, 1)[0][0]
        cv2.putText(img, foot, ((W - fw) // 2, H - 60), cv2.FONT_HERSHEY_DUPLEX, 0.5,
                    (150, 150, 150), 1, cv2.LINE_AA)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="sgnet_degrade")
    ap.add_argument("--out", default=str(DEMO_DIR / "signguard_demo.mp4"))
    args = ap.parse_args()

    rows = load_index()
    by_cls = {}
    for r in rows:
        by_cls.setdefault(r["cls"], []).append(r)
    script = [(14, "clear", 5.0), (1, "clear", 4.0), (2, "rain", 5.5),
              (13, "rain", 4.5), (17, "dusk", 5.0), (25, "dusk", 4.5)]
    clf = SignClassifier(args.tag)
    metrics = json.load(open(RESULT_DIR / f"eval_{args.tag}.json"))
    tau = 0.75

    writer = imageio.get_writer(args.out, fps=FPS, codec="libx264", quality=8,
                                macro_block_size=1)
    fid = [0]
    log = []

    def emit(img):
        writer.append_data(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        fid[0] += 1

    for _ in range(FPS * 2):
        emit(card("SignGuard", "Robust traffic-sign recognition for autonomous driving",
                  "MAEG5735 course project"))

    ms_est = 0.0
    for cls, phase, dur in script:
        cand = by_cls[cls][len(by_cls[cls]) // 3]
        patch = sign_patch(DATA_DIR / "GTSRB" / "Final_Test" / "Images" / cand["file"],
                           cand["box"])
        n = int(dur * FPS)
        for k in range(n):
            t = k / max(1, n - 1)
            frame = road_background(k / FPS, phase)
            size = int(105 + 250 * t ** 1.5)
            cx = int(W * 0.70 + 45 * (1 - t))
            cy = int(H * 0.36 + 300 * t ** 1.25)
            base_y = int(cy + size * 0.62)
            cv2.ellipse(frame, (cx + int(size * 0.10), base_y), (int(size * 0.35), int(size * 0.09)),
                        0, 0, 360, (55, 58, 60), -1)
            cv2.line(frame, (cx, int(cy + size * 0.42)), (cx, base_y),
                     (70, 72, 76), max(3, int(size * 0.055)))
            frame, box = paste_sign(frame, patch, cx, cy, size, tilt=0.06 * (1 - t))

            m = int(0.12 * size)
            x1 = max(0, box[0] - m)
            y1 = max(0, box[1] - m)
            x2 = min(W, box[0] + box[2] + m)
            y2 = min(H, box[1] + box[3] + m)
            crop = frame[y1:y2, x1:x2]

            t0 = time.perf_counter()
            probs = clf.probs([crop])[0]
            dt = time.perf_counter() - t0
            ms = dt * 1000
            ms_est = 0.85 * ms_est + 0.15 * ms if ms_est else ms

            pred = int(probs.argmax())
            conf = float(probs[pred])
            small = size < 115
            decision = "ACCEPT" if (conf >= tau and not small) else "CHECK"
            state = dict(box=(x1, y1, x2 - x1, y2 - y1), cls=pred, conf=conf,
                         decision=decision, name=CLASS_NAMES[pred],
                         top3=[(CLASS_NAMES[i], float(probs[i]))
                               for i in np.argsort(-probs)[:3]])
            hud(frame, state, ms_est, phase,
                "sign too small: routed to CHECK" if small else "")
            log.append(dict(frame=fid[0], cls=pred, gt=cls, conf=conf,
                            decision=decision, correct=int(pred == cls)))
            emit(frame)

    acc = metrics.get("test_acc", 0) * 100
    lat = metrics.get("latency", {}).get("single_ms", 0)
    for _ in range(FPS * 3):
        emit(card("Results on the GTSRB test set",
                  f"accuracy {acc:.2f} %   |   model {metrics.get('size_mb', 0):.2f} MB   |"
                  f"   {lat:.2f} ms per sign",
                  "links are on the last slide"))
    writer.close()

    with open(DEMO_DIR / "demo_log.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(log[0]))
        w.writeheader()
        w.writerows(log)
    accepted = [r for r in log if r["decision"] == "ACCEPT"]
    print(f"wrote {args.out}: frames={fid[0]} sec={fid[0] / FPS:.1f} "
          f"accepted={len(accepted)}/{len(log)} "
          f"acc_on_accepted={np.mean([r['correct'] for r in accepted]):.3f}")


if __name__ == "__main__":
    main()

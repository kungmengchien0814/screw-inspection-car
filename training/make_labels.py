"""Pseudo-label video frames: screw.pt boxes -> class by colour (screw/other), chalk boxes refined by segmentation."""
import sys, json, csv
import cv2, numpy as np
V, OUT = sys.argv[1], sys.argv[2]
dets = json.load(open(f"{V}/screwpt_dets.json"))
names = sorted(dets)
W, H = 960, 540

def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter / ua if ua > 0 else 0, inter / max(1, min((a[2]-a[0])*(a[3]-a[1]), (b[2]-b[0])*(b[3]-b[1])))

def ring_stats(hsv, x0, y0, x1, y1, pad=25):
    X0, Y0, X1, Y1 = max(0, x0-pad), max(0, y0-pad), min(W, x1+pad), min(H, y1+pad)
    roi = hsv[Y0:Y1, X0:X1].astype(np.float32)
    m = np.ones(roi.shape[:2], bool); m[(y0-Y0):(y1-Y0), (x0-X0):(x1-X0)] = False
    ring = roi[m]
    return (X0, Y0, X1, Y1), roi, np.median(ring[:, 2]), np.median(ring[:, 1])

def darkness(hsv, b):
    x0, y0, x1, y1 = [int(round(v)) for v in b[:4]]
    _, _, fV, _ = ring_stats(hsv, x0, y0, x1, y1)
    inner = hsv[y0:y1, x0:x1, 2].astype(np.float32)
    return float(np.mean(inner < fV - 35))

def refine_chalk(hsv, b):
    x0, y0, x1, y1 = [int(round(v)) for v in b[:4]]
    (X0, Y0, X1, Y1), roi, fV, fS = ring_stats(hsv, x0, y0, x1, y1)
    m = ((roi[..., 2] > fV + 14) | (roi[..., 1] > fS + 30)).astype(np.uint8) * 255
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    if n <= 1:
        return [x0, y0, x1, y1], False
    i = 1 + int(np.argmax(st[1:, 4]))
    x, y, w, h, a = st[i]
    if a < 150:
        return [x0, y0, x1, y1], False
    return [X0 + x - 2, Y0 + y - 2, X0 + x + w + 2, Y0 + y + h + 2], True

rows = []
for k, name in enumerate(names):
    t = k / 3.0
    im = cv2.imread(f"{V}/f3/{name}"); hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
    bs = sorted([b for b in dets[name] if b[4] >= 0.12], key=lambda b: -b[4])
    clusters = []
    for b in bs:
        for c in clusters:
            i1, cont = iou(c[0], b)
            if i1 > 0.2 or cont > 0.6:
                c.append(b); break
        else:
            clusters.append([b])
    labels = []
    for c in clusters:
        top = c[0]
        dk = darkness(hsv, top)
        if dk >= 0.08:
            box, cls, how = top[:4], "screw", "screwpt"
        else:
            u = [min(b[0] for b in c), min(b[1] for b in c), max(b[2] for b in c), max(b[3] for b in c)]
            box, ok = refine_chalk(hsv, u)
            cls, how = "other", "seg" if ok else "union"
        box = [max(0, box[0]), max(0, box[1]), min(W, box[2]), min(H, box[3])]
        labels.append(dict(cls=cls, box=[round(float(v), 1) for v in box], conf=round(top[4], 3), dk=round(dk, 3), how=how))
    any_low = any(b[4] >= 0.05 for b in dets[name])
    rows.append(dict(name=name, t=round(t, 2), labels=labels, any_low=any_low))
json.dump(rows, open(f"{OUT}/labels_raw.json", "w"), ensure_ascii=False, indent=0)
print("frames", len(rows), "labelled", sum(1 for r in rows if r["labels"]), "empty", sum(1 for r in rows if not r["labels"]))
from collections import Counter
print(Counter(l["cls"] for r in rows for l in r["labels"]), Counter(l["how"] for r in rows for l in r["labels"]))

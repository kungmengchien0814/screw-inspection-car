"""Evaluate a trained model: (1) per-frame precision/recall on labelled frames, (2) beep simulation on the video."""
import sys, json, importlib.util, glob
from pathlib import Path
import cv2, numpy as np
from ultralytics import YOLO

MODEL, VAL_DIR, VIDEO, SEGMENTS, OUT = sys.argv[1], sys.argv[2], sys.argv[3], json.loads(sys.argv[4]), sys.argv[5]
PROG = "/home/worker/yolo_screw/巡檢螺絲車_比賽版.py"
spec = importlib.util.spec_from_file_location("race", PROG); race = importlib.util.module_from_spec(spec); spec.loader.exec_module(race)
m = YOLO(MODEL)
THRS = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]

def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy; u = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - i
    return i / u if u > 0 else 0

# (1) per-frame metrics on labelled frames
imgs = sorted(glob.glob(f"{VAL_DIR}/images/*/*.jpg")) if not glob.glob(f"{VAL_DIR}/*.jpg") else sorted(glob.glob(f"{VAL_DIR}/*.jpg"))
frame_rows = []
for p in imgs:
    lab = Path(p.replace("/images/", "/labels/")).with_suffix(".txt")
    gt = {0: [], 1: []}
    for line in lab.read_text().split("\n"):
        if line.strip():
            c, x, y, w, h = map(float, line.split()); W, H = 960, 540
            gt[int(c)].append([(x-w/2)*W, (y-h/2)*H, (x+w/2)*W, (y+h/2)*H])
    r = m.predict(p, imgsz=320, conf=0.05, verbose=False)[0]
    frame_rows.append((gt, r.boxes.data.cpu().tolist()))
per_frame = {}
for thr in THRS:
    tp = fp = fn = chalk_as_screw = 0
    for gt, det in frame_rows:
        preds = sorted([d for d in det if int(d[5]) == 0 and d[4] >= thr], key=lambda d: -d[4])
        used = set()
        for d in preds:
            best, bi = 0, None
            for i, g in enumerate(gt[0]):
                if i in used: continue
                v = iou(d, g)
                if v > best: best, bi = v, i
            if best >= 0.5: tp += 1; used.add(bi)
            else:
                fp += 1
                if any(iou(d, g) > 0.1 for g in gt[1]): chalk_as_screw += 1
        fn += len(gt[0]) - len(used)
    P = tp / (tp + fp) if tp + fp else 0; R = tp / (tp + fn) if tp + fn else 0
    per_frame[thr] = dict(tp=tp, fp=fp, fn=fn, chalk_as_screw=chalk_as_screw, precision=round(P, 3), recall=round(R, 3),
                          f1=round(2*P*R/(P+R), 3) if P + R else 0)
    print(f"frames conf {thr}: TP {tp} FP {fp} (chalk {chalk_as_screw}) FN {fn}  P {P:.3f} R {R:.3f}")

# (2) beep simulation on video segments, every frame (30 fps)
cap = cv2.VideoCapture(VIDEO); vfps = cap.get(cv2.CAP_PROP_FPS); n_all = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
cache = []                                   # (time, [dets])
want = lambda t: any(a <= t <= b for a, b in SEGMENTS)
idx = 0
while True:
    ok, fr = cap.read()
    if not ok: break
    t = idx / vfps
    if want(t):
        r = m.predict(fr, imgsz=320, conf=0.05, verbose=False)[0]
        cache.append((t, r.boxes.data.cpu().tolist(), fr.shape[1], fr.shape[0]))
    idx += 1
sim = {}
for thr in THRS:
    beeps = []
    for a, b in SEGMENTS:
        c = None
        for t, det, W, H in cache:
            if not (a <= t <= b): continue
            if c is None: c = race.Counter(W, H)
            screws = [tuple(d[:5]) for d in det if int(d[5]) == 0 and d[4] >= thr]
            for tr, box in c.update(t, screws):
                beeps.append(round(t, 2))
    sim[thr] = beeps
    print(f"video conf {thr}: {len(beeps)} beeps at {beeps}")
json.dump(dict(per_frame=per_frame, sim={str(k): v for k, v in sim.items()}, segments=SEGMENTS, frames=len(frame_rows),
               video_frames=len(cache)), open(OUT, "w"), indent=1)

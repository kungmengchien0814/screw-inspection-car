"""Replace chalk pseudo-labels with template-matched boxes (rigid chalk, mostly translating)."""
import sys, json, cv2, numpy as np
V = sys.argv[1]
W, H = 960, 540
REFS = {  # 1-based file number of reference frame, tight box at 960x540, file range where it may appear
    "white":  (97,  (310, 250, 596, 312), (78, 113)),
    "yellow": (118, (425, 320, 636, 358), (104, 134)),
    "beigeH": (148, (380, 260, 611, 333), (132, 163)),
    "beigeV": (173, (540, 125, 628, 357), (161, 187)),
}
def load(n): return cv2.imread(f"{V}/f3/f_{n:04d}.jpg")
results = {}
for key, (rn, (x0, y0, x1, y1), (a, b)) in REFS.items():
    ref = load(rn); tpl = cv2.cvtColor(ref[y0:y1, x0:x1], cv2.COLOR_BGR2LAB)
    th, tw = tpl.shape[:2]
    prev = None
    for n in range(a, b + 1):
        im = load(n); lab = cv2.cvtColor(im, cv2.COLOR_BGR2LAB)
        fill = [int(v) for v in np.median(lab.reshape(-1, 3), 0)]
        pad = cv2.copyMakeBorder(lab, th, th, tw, tw, cv2.BORDER_CONSTANT, value=fill)
        sc = cv2.matchTemplate(pad, tpl, cv2.TM_CCOEFF_NORMED)
        _, best, _, (bx, by) = cv2.minMaxLoc(sc)
        X0, Y0 = bx - tw, by - th
        box = [max(0, X0), max(0, Y0), min(W, X0 + tw), min(H, Y0 + th)]
        vis = (box[2] - box[0]) * (box[3] - box[1]) / (tw * th)
        results.setdefault(n, []).append(dict(obj=key, box=[float(v) for v in box], score=round(float(best), 3), vis=round(float(vis), 2)))
json.dump({str(k): v for k, v in results.items()}, open(f"{V}/lab/chalk_tm.json", "w"), indent=0)
for n in sorted(results):
    print(n, f"t={(n-1)/3:.1f}", " ".join(f"{r['obj']}:{r['score']:.2f}/v{r['vis']:.2f}@{int(r['box'][0])},{int(r['box'][1])}" for r in results[n]))

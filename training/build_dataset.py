"""Final labels: screws from screw.pt boxes, chalks from template tracking (fallback screw.pt union); drop uncertain frames."""
import sys, json, shutil, os
from pathlib import Path
V, ROOT = Path(sys.argv[1]), Path(sys.argv[2])
W, H = 960, 540
raw = {r["name"]: r for r in json.load(open(V / "lab/labels_raw.json"))}
tm = {int(k): v for k, v in json.load(open(V / "lab/chalk_tm.json")).items()}
VALID = {"white": (83, 109, 0.5), "yellow": (109, 129, 0.6), "beigeH": (136, 159, 0.48), "beigeV": (164, 185, 0.47)}
CHALK_FILES = set(range(78, 188))
labels, drop = {}, {}
for n in range(1, 319):
    name = f"f_{n:04d}.jpg"; r = raw[name]
    screws = [l["box"] for l in r["labels"] if l["cls"] == "screw"]
    chalks = []
    if n in CHALK_FILES:
        ok = True
        for res in tm.get(n, []):
            a, b, thr = VALID[res["obj"]]
            if a <= n <= b and res["score"] >= thr:
                chalks.append(res["box"])
            elif a <= n <= b:                      # expected but weak match: fall back to screw.pt union for that chalk
                others = [l["box"] for l in r["labels"] if l["cls"] == "other"]
                if others:
                    chalks.append(max(others, key=lambda bx: (bx[2]-bx[0])*(bx[3]-bx[1])))
                else:
                    ok = False
        # frames at chalk entries/exits that are outside every valid range but still show a chalk piece
        if not any(VALID[k][0] <= n <= VALID[k][1] for k in VALID) and n not in (186, 187):
            ok = False
        if not ok:
            drop[n] = "chalk uncertain"; continue
        if n in (186, 187) and not screws:
            drop[n] = "transition"; continue
    else:
        chalks = [l["box"] for l in r["labels"] if l["cls"] == "other"]
        if chalks:
            drop[n] = "unexpected chalk label"; continue
    labels[n] = {"screw": screws, "other": chalks}
# drop empty frames next to a frame whose screw touches the border (object half in view, unlabeled)
def touches(bx): return bx[0] < 40 or bx[2] > W - 40
for n in list(labels):
    L = labels[n]
    if not L["screw"] and not L["other"]:
        for m in (n - 1, n + 1, n - 2, n + 2):
            if m in labels and any(touches(b) for b in labels[m]["screw"] + labels[m]["other"]):
                drop[n] = "edge transition"; del labels[n]; break
for n in (105, 106, 107, 108, 110, 111, 186):        # chalk tip visible at an edge but not boxed (checked by eye)
    if n in labels:
        drop[n] = "edge piece unlabeled (checked)"; del labels[n]
# thin out the parts where the car stands still
still = set(range(1, 28)) | set(range(37, 51)) | set(range(296, 319))
for n in list(labels):
    if n in still and n % 3:
        drop[n] = "duplicate (car still)"; del labels[n]
HOLD = set(range(161, 188)) | set(range(252, 319))      # beige vertical chalk, screws #5 and #6
def write(ds, split, n):
    img = ROOT / ds / "images" / split / f"f_{n:04d}.jpg"; img.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(V / "f3" / f"f_{n:04d}.jpg", img)
    lab = ROOT / ds / "labels" / split / f"f_{n:04d}.txt"; lab.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for ci, key in ((0, "screw"), (1, "other")):
        for x0, y0, x1, y1 in labels[n][key]:
            x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
            if x1 - x0 < 4 or y1 - y0 < 4: continue
            lines.append(f"{ci} {(x0+x1)/2/W:.6f} {(y0+y1)/2/H:.6f} {(x1-x0)/W:.6f} {(y1-y0)/H:.6f}")
    lab.write_text("\n".join(lines) + ("\n" if lines else ""))
for ds in ("ds_eval", "ds_full"):
    shutil.rmtree(ROOT / ds, ignore_errors=True)
for n in sorted(labels):
    write("ds_eval", "val" if n in HOLD else "train", n)
    write("ds_full", "train", n)
    if n % 6 == 0: write("ds_full", "val", n)
for ds in ("ds_eval", "ds_full"):
    (ROOT / f"{ds}.yaml").write_text(f"path: {ROOT / ds}\ntrain: images/train\nval: images/val\nnames:\n  0: screw\n  1: other\n")
json.dump({"labels": {str(k): v for k, v in labels.items()}, "drop": {str(k): v for k, v in drop.items()}}, open(ROOT / "labels_final.json", "w"), indent=0)
from collections import Counter
cnt = lambda ns: (len(ns), sum(len(labels[n]["screw"]) for n in ns), sum(len(labels[n]["other"]) for n in ns), sum(1 for n in ns if not labels[n]["screw"] and not labels[n]["other"]))
tr = [n for n in labels if n not in HOLD]; va = [n for n in labels if n in HOLD]
print("kept", len(labels), "dropped", len(drop), Counter(drop.values()))
print("eval-train frames/screws/chalks/empty", cnt(tr)); print("eval-val (held-out objects)", cnt(va)); print("full", cnt(list(labels)))

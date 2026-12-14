# -*- coding: utf-8 -*-
"""
巡檢螺絲車｜比賽版（工業影像檢測與分析 期末專題）

比賽規則：跑道上 6 顆螺絲＋4 支粉筆，車子定速開過去；
          看到一顆螺絲逼一聲，全程剛好 6 聲；每聲存一張圖（含框、時間）。

用法（Spyder 開啟本檔，按 F5）：
  1. 把訓練好的模型（best.pt）放在這支程式旁邊。
  2. 比賽：SOURCE = 0（USB 相機編號）。車子出發的同時按「空白鍵」開始計時與計數。
  3. 排練：SOURCE 改成影片檔名（例如 "工業影像辨識現場實際影片檔.MP4"），
     程式會照影片跑一次完整流程，結束時印出逼了幾聲。

不重複計數的做法（和規劃書第九部分一致）：
  每顆螺絲用「追蹤」：前後張的框距離近，就當成同一顆。
  一顆螺絲連續被看到 3 張、而且整個框都進到畫面裡，才逼一聲、存圖，之後這顆就不再逼。
  車子往回倒、偵測閃掉一下再出現，也不會重算（同一個位置 2 秒內只算一次）。
  為什麼不用「畫面空白 0.5 秒才解鎖」：實拍影片裡，前一顆還沒離開畫面，下一顆就進來了，
  畫面不一定會空白，用空白解鎖會漏掉下一顆。

按鍵：空白鍵 開始／重新計時　s 存目前畫面　c 存原始畫面（收集訓練照片用）　q／Esc 結束
需要套件：ultralytics、opencv-python、numpy
"""
from pathlib import Path
import csv
import sys
import threading
import time

import cv2
import numpy as np
from ultralytics import YOLO

# ── 只要改這一段 ─────────────────────────────────────────
MODEL_NAME = ""          # 空白＝自動找程式旁邊的 .pt（優先 best.pt）
SOURCE = 0               # 0、1、2＝USB 相機；寫影片檔名＝用影片排練
CONFIDENCE = 0.5         # 信心門檻（寫在規劃書，比賽當場不能改）
IMAGE_SIZE = 320         # YOLO 輸入大小（和訓練時一樣）
CAM_SIZE = (640, 480)    # 相機解析度：640×480 每秒張數最高；模型本來就縮成 320，不影響辨識
                         # 畫面若變成放大（視野變小）或 FPS 沒變快，改回 (1280, 720)
AUTOFOCUS_OFF = True     # 關掉自動對焦（車子晃動時不會一直重新對焦）
EXPOSURE = None          # 手動曝光，例如 -7（約 1/128 秒）；None＝自動
SPEED_CM_S = 10          # 車速（公分／秒），用來算距起點
CONFIRM_HITS = 3         # 同一顆要連續看到幾張才算
MIN_GAP_S = 0.8          # 兩聲之間至少隔幾秒
TARGET = 6               # 比賽螺絲數（只用來顯示）
# ───────────────────────────────────────────────────────

try:
    HERE = Path(__file__).resolve().parent
except NameError:
    HERE = Path.cwd()
WINDOW = "Runway screw inspector"
PRETRAINED = ("yolo",)
WHITE, DARK, GREEN, GREY, ORANGE = (255, 255, 255), (28, 28, 28), (70, 230, 90), (170, 170, 170), (40, 160, 255)


# ── 準備 ────────────────────────────────────────────────
def find_model():
    if MODEL_NAME:
        path = HERE / MODEL_NAME
        if not path.is_file():
            raise FileNotFoundError(f"找不到 {path}")
        return path
    own = []
    for folder in (HERE, HERE / "models", HERE.parent / "models"):     # 程式旁邊，或 GitHub repo 的 models/
        own += [p for p in sorted(folder.glob("*.pt")) if not p.name.lower().startswith(PRETRAINED)]
        if own:
            break
    if not own:
        raise FileNotFoundError(f"程式旁邊（{HERE}）或 models/ 裡沒有訓練好的 .pt，請放入 best.pt。")
    best = [p for p in own if p.name.lower() == "best.pt"]
    return best[0] if best else max(own, key=lambda p: p.stat().st_mtime)


def class_ids(names):
    """螺絲是第幾類；其他類別（粉筆 other）只畫灰框、不計數。"""
    screw = [i for i, n in names.items() if "screw" in str(n).lower() or "螺絲" in str(n)]
    if not screw:
        screw = [0]
    return screw


def beep():
    def _run():
        try:
            import winsound
            winsound.Beep(1800, 160)
        except Exception:
            print("\a", end="", flush=True)
    threading.Thread(target=_run, daemon=True).start()


def open_source(source):
    if isinstance(source, int):
        backends = [cv2.CAP_DSHOW, cv2.CAP_ANY] if sys.platform == "win32" else [cv2.CAP_ANY]
        for be in backends:
            cap = cv2.VideoCapture(source, be)
            if cap.isOpened():
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_SIZE[0])
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_SIZE[1])
                if AUTOFOCUS_OFF:
                    cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
                if EXPOSURE is not None:
                    cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)
                    cap.set(cv2.CAP_PROP_EXPOSURE, EXPOSURE)
                return cap, None
            cap.release()
        raise RuntimeError(f"無法開啟相機 {source}：確認 USB 已接、關掉其他用相機的程式，或把 SOURCE 改成 1、2。")
    path = Path(source) if Path(source).is_absolute() else HERE / source
    if not path.is_file():
        raise FileNotFoundError(f"找不到影片 {path}")
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    return cap, fps


# ── 追蹤與計數 ──────────────────────────────────────────
class Counter:
    """把每一張的螺絲框接成「軌跡」，每條軌跡只逼一聲。"""

    def __init__(self, width, height):
        self.w, self.h = width, height
        self.max_dist = 0.30 * width        # 前後張同一顆最多移動多遠
        self.ttl = 1.0                      # 幾秒沒看到就當它離開了
        self.tracks = {}                    # id → dict
        self.next_id = 1
        self.counted_spots = {}             # 軌跡 id → (時間, cx, cy)：剛算過的位置
        self.count = 0
        self.last_beep = -1e9

    def _inside(self, b):
        """整顆螺絲都進到畫面裡（離邊緣至少 5%），存下來的圖框才完整。"""
        mx, my = 0.05 * self.w, 0.05 * self.h
        return b[0] > mx and b[1] > my and b[2] < self.w - mx and b[3] < self.h - my

    def update(self, now, boxes):
        """boxes: [(x1,y1,x2,y2,conf)]；回傳這一張要逼聲的 (track, box) 清單。"""
        for t in list(self.tracks.values()):
            if now - t["seen"] > self.ttl:
                del self.tracks[t["id"]]
        self.counted_spots = {k: s for k, s in self.counted_spots.items() if now - s[0] < 2.0}
        events, used = [], set()
        for b in sorted(boxes, key=lambda b: -b[4]):
            cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
            best, bd = None, self.max_dist
            for t in self.tracks.values():
                if t["id"] in used:
                    continue
                d = np.hypot(cx - t["cx"], cy - t["cy"])
                if d < bd:
                    best, bd = t, d
            if best is None:
                near_counted = any(np.hypot(cx - x, cy - y) < 0.15 * self.w for _, x, y in self.counted_spots.values())
                best = dict(id=self.next_id, hits=0, counted=near_counted)
                self.tracks[self.next_id] = best
                self.next_id += 1
            best.update(cx=cx, cy=cy, seen=now, box=b)
            best["hits"] += 1
            used.add(best["id"])
            if (not best["counted"] and best["hits"] >= CONFIRM_HITS and self._inside(b)
                    and now - self.last_beep >= MIN_GAP_S):
                best["counted"] = True
                self.count += 1
                self.last_beep = now
                events.append((best, b))
            if best["counted"]:                    # 記住算過的螺絲最後在哪裡
                self.counted_spots[best["id"]] = (now, cx, cy)
        return events


# ── 畫面 ────────────────────────────────────────────────
def put(img, text, org, scale=0.7, color=WHITE, thick=2, outline=True):
    if outline:                                   # 黑邊讓字在地板上也看得清楚
        cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 3, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def draw_boxes(img, dets, screw_ids, tracks):
    for x1, y1, x2, y2, conf, cls in dets:
        p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
        if int(cls) in screw_ids and conf >= CONFIDENCE:
            counted = any(t["box"][:4] == (x1, y1, x2, y2) and t["counted"] for t in tracks.values())
            col = GREEN if counted else ORANGE
            cv2.rectangle(img, p1, p2, col, 3, cv2.LINE_AA)
            put(img, f"screw {conf:.0%}", (p1[0], max(22, p1[1] - 8)), 0.65, col)
        elif int(cls) not in screw_ids and conf >= CONFIDENCE:
            cv2.rectangle(img, p1, p2, GREY, 2, cv2.LINE_AA)
            put(img, f"chalk {conf:.0%}", (p1[0], max(22, p1[1] - 8)), 0.55, GREY, 1)


def draw_hud(img, count, fps, elapsed, running, model_name, thumbs):
    h, w = img.shape[:2]
    k = min(1.6, max(0.5, w / 1280))                    # 依畫面寬度縮放，1280 寬＝1 倍
    S = lambda v: int(round(v * k))
    over = img.copy()
    cv2.rectangle(over, (0, 0), (w, S(96)), DARK, -1)
    cv2.addWeighted(over, 0.62, img, 0.38, 0, img)
    put(img, f"{count}", (S(18), S(78)), 2.6 * k, GREEN, max(2, S(5)))
    put(img, f"/ {TARGET} BEEPS", (S(18 + 58 * len(str(count))), S(74)), 0.9 * k, WHITE, max(1, S(2)))
    put(img, f"FPS {fps:4.1f}", (S(300), S(40)), 0.8 * k, GREEN if fps >= 20 else (60, 60, 255), max(1, S(2)))
    put(img, f"TIME {elapsed:5.1f} s   DIST {elapsed * SPEED_CM_S:4.0f} cm", (S(300), S(78)), 0.8 * k,
        WHITE, max(1, S(2)))
    # 右邊兩行靠右對齊，才不會和 TIME / DIST 疊在一起
    for text, y, sc, col, th in ((f"conf {CONFIDENCE}  imgsz {IMAGE_SIZE}  {model_name}", 40, 0.55, GREY, 1),
                                 ("RUNNING  [space] restart  [q] quit" if running else "READY  press [space]",
                                  78, 0.6, GREEN if running else ORANGE, 2)):
        tw = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, sc * k, max(1, S(th)))[0][0]
        put(img, text, (w - tw - S(16), S(y)), sc * k, col, max(1, S(th)), outline=False)
    if thumbs:                                         # 下方：每一聲存下的小圖
        tw, th = S(150), S(84)
        x = S(10)
        for i, t in enumerate(thumbs[-8:]):
            if x + tw > w:
                break
            small = cv2.resize(t, (tw, th))
            y = h - th - S(10)
            img[y:y + th, x:x + tw] = small
            cv2.rectangle(img, (x, y), (x + tw, y + th), GREEN, 2)
            put(img, f"#{len(thumbs) - len(thumbs[-8:]) + i + 1}", (x + S(6), y + S(24)), 0.6 * k, GREEN, max(1, S(2)))
            x += tw + S(8)
    return img


# ── 主程式 ──────────────────────────────────────────────
def main():
    model_file = find_model()
    model = YOLO(str(model_file))
    names = model.names if isinstance(model.names, dict) else dict(enumerate(model.names))
    screw_ids = class_ids(names)
    print(f"模型：{model_file.name}　類別：{names}　計數的類別：{screw_ids}")
    model.predict(np.zeros((IMAGE_SIZE, IMAGE_SIZE, 3), np.uint8), imgsz=IMAGE_SIZE, verbose=False)   # 暖機

    source = int(SOURCE) if isinstance(SOURCE, str) and SOURCE.isdigit() else SOURCE
    cap, video_fps = open_source(source)
    is_video = video_fps is not None
    ok, frame = cap.read()
    if not ok:
        raise RuntimeError("讀不到第一張畫面。")
    h, w = frame.shape[:2]
    print(f"畫面大小 {w}×{h}；" + ("影片排練模式" if is_video else "相機模式：車子出發時按空白鍵開始"))

    run_dir = HERE / "results" / time.strftime("比賽_%Y%m%d_%H%M%S")
    (run_dir / "逼聲存圖").mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "逼聲紀錄.csv"
    with open(log_path, "w", newline="", encoding="utf-8-sig") as f:
        csv.writer(f).writerow(["聲數", "時間", "出發後秒數", "距起點cm", "信心", "x1", "y1", "x2", "y2", "圖檔"])

    counter = Counter(w, h)
    running = is_video                       # 影片一開始就計時；相機要按空白鍵
    t_start = 0.0 if is_video else None
    frame_idx, fps, t_prev = 0, 0.0, time.perf_counter()
    times = []                               # 每張電腦處理的秒數（不含等相機）
    loop_times = []                          # 每張整條流程的秒數（含等相機給下一張）
    thumbs = []
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    try:
        while ok:
            t0 = time.perf_counter()
            now = frame_idx / video_fps if is_video else t0
            result = model.predict(frame, imgsz=IMAGE_SIZE, conf=min(0.25, CONFIDENCE), verbose=False)[0]
            dets = result.boxes.data.cpu().tolist() if result.boxes is not None else []
            screws = [tuple(d[:5]) for d in dets if int(d[5]) in screw_ids and d[4] >= CONFIDENCE]

            shown = frame.copy()
            if running:
                for track, b in counter.update(now, screws):
                    beep()
                    elapsed = now - t_start
                    stamp = time.strftime("%H:%M:%S")
                    x1, y1, x2, y2, conf = b
                    snap = frame.copy()
                    cv2.rectangle(snap, (int(x1), int(y1)), (int(x2), int(y2)), GREEN, 3, cv2.LINE_AA)
                    put(snap, f"#{counter.count} screw {conf:.0%}", (int(x1), max(28, int(y1) - 10)), 0.8, GREEN)
                    put(snap, f"{time.strftime('%Y-%m-%d')} {stamp}  t={elapsed:.1f}s  dist={elapsed * SPEED_CM_S:.0f}cm",
                        (12, h - 16), 0.8)
                    name = f"第{counter.count}聲_{stamp.replace(':', '')}_{elapsed:05.1f}s.png"
                    cv2.imencode(".png", snap)[1].tofile(str(run_dir / "逼聲存圖" / name))
                    with open(log_path, "a", newline="", encoding="utf-8-sig") as f:
                        csv.writer(f).writerow([counter.count, stamp, f"{elapsed:.2f}", f"{elapsed * SPEED_CM_S:.0f}",
                                                f"{conf:.2f}", int(x1), int(y1), int(x2), int(y2), name])
                    cx1, cy1 = max(0, int(x1) - 60), max(0, int(y1) - 40)
                    thumbs.append(frame[cy1:int(y2) + 40, cx1:int(x2) + 60].copy())
                    print(f"逼！第 {counter.count} 聲　t={elapsed:.1f}s　信心 {conf:.2f}　→ {name}")
            draw_boxes(shown, dets, screw_ids, counter.tracks)
            elapsed = (now - t_start) if running else 0.0
            draw_hud(shown, counter.count, fps, elapsed, running, model_file.name, thumbs)
            cv2.imshow(WINDOW, shown)
            key = cv2.waitKey(1) & 0xFF

            t1 = time.perf_counter()
            if frame_idx >= 10:                      # 前 10 張暖機不計
                times.append(t1 - t0)
            if frame_idx >= 10:
                loop_times.append(t1 - t_prev)
            inst = 1 / max(t1 - t_prev, 1e-6)
            t_prev = t1
            fps = inst if fps == 0 else 0.9 * fps + 0.1 * inst

            if key == ord(" "):
                counter = Counter(w, h)
                thumbs.clear()
                running, t_start = True, now
                print("開始計時與計數。")
            elif key in (ord("s"), ord("S")):
                p = run_dir / f"畫面_{time.strftime('%H%M%S')}.png"
                cv2.imencode(".png", shown)[1].tofile(str(p)); print("已存：", p)
            elif key in (ord("c"), ord("C")):
                raw = HERE / "results" / "原始畫面"; raw.mkdir(parents=True, exist_ok=True)
                p = raw / f"raw_{time.strftime('%Y%m%d_%H%M%S')}_{frame_idx:05d}.jpg"
                cv2.imencode(".jpg", frame)[1].tofile(str(p)); print("已存原始畫面：", p)
            elif key in (27, ord("q"), ord("Q")) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            ok, frame = cap.read()
            frame_idx += 1
    finally:
        cap.release()
        cv2.destroyAllWindows()

    proc_fps = len(times) / sum(times) if times else 0.0
    avg_fps = len(loop_times) / sum(loop_times) if loop_times else proc_fps
    print("\n── 結果 ──")
    print(f"逼聲 {counter.count} 聲（比賽要剛好 {TARGET} 聲）{'✓' if counter.count == TARGET else '✗'}")
    print(f"平均速度（整條流程含相機，前 10 張不計）：{avg_fps:.1f} FPS（基本規格 ≥ 20）")
    print(f"　其中電腦處理一張的速度：{proc_fps:.1f} FPS（比上面快很多＝卡在相機給畫面的速度）")
    print(f"存圖與紀錄：{run_dir}")
    with open(run_dir / "總結.txt", "w", encoding="utf-8") as f:
        f.write(f"模型 {model_file.name}\n信心門檻 {CONFIDENCE}\n影像大小 {IMAGE_SIZE}\n來源 {SOURCE}\n"
                f"逼聲 {counter.count}\n平均 FPS（整條流程含相機）{avg_fps:.1f}\n電腦處理速度 {proc_fps:.1f} FPS\n"
                f"畫面大小 {w}×{h}\n處理張數 {frame_idx}\n")
    return counter.count, avg_fps, run_dir


if __name__ == "__main__":
    main()

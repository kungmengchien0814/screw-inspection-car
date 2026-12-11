# -*- coding: utf-8 -*-
"""
我的 YOLO 螺絲偵測（參考老師的「USB 相機螺絲偵測」改寫）

作業：組作業_YOLO測試結果 ── 請用自己訓練過的 PT。
用法：把自己的模型（例如第 12 週的 best.pt）放在這支程式旁邊，
      在 Spyder 開啟本檔，按 F5。

和老師版本的差別：
  1. 自動找程式旁邊「自己的」.pt（優先 best.pt），並印出模型的類別名稱。
  2. 畫面左上顯示：模型檔名與大小、FPS、每張推論毫秒、螺絲數量，
     並對照 60 分規格（FPS ≥ 30、模型 < 5 MB）顯示 OK／NG。
  3. 每顆螺絲畫方框＋編號＋信心值，數量一眼就看得出來。
  4. 按 s：截圖存進 results/，同時在 results/偵測紀錄.csv 記一行。
  5. 把 SOURCE 改成照片資料夾，就能用「沒參與訓練的測試照片」來測：
     程式先把每張都跑一次，存成 results/照片測試結果.csv，再一張一張給你看。

按鍵：s 存截圖　q／Esc 結束　（照片模式）空白鍵或 n 下一張、p 上一張
需要套件：ultralytics、opencv-python、numpy
"""
from pathlib import Path
import csv
import sys
import time

import cv2
import numpy as np
from ultralytics import YOLO

# ── 只要改這一段 ─────────────────────────────────────────
MODEL_NAME = ""        # 自己的模型檔名，例如 "best.pt"；空白＝自動找程式旁邊的 .pt
SOURCE = 0             # 0、1、2＝USB 相機編號；寫資料夾名稱（例如 "測試照片"）＝照片模式
CONFIDENCE = 0.25      # 信心門檻：調高框變少，但可能漏抓
IMAGE_SIZE = 320       # YOLO 輸入大小：調大比較細，但比較慢
SCREW_WORDS = ("screw", "螺絲")   # 類別名稱裡有這些字，就當成螺絲
# ───────────────────────────────────────────────────────

try:
    HERE = Path(__file__).resolve().parent          # 程式所在的資料夾
except NameError:                                   # 在 Spyder 用 Ctrl+Enter 只跑一格時
    HERE = Path.cwd()
RESULTS = HERE / "results"                          # 和專題 repo 範本的 results/ 一樣
WINDOW = "My YOLO screw detector"
PRETRAINED = ("yolo",)        # yolo26n.pt、yolov8n.pt 這類官方預訓練檔，不是自己訓練的
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp"}
GREEN, DARK, WHITE, RED = (70, 240, 80), (25, 25, 25), (255, 255, 255), (60, 60, 255)


# ── 準備：找模型、找螺絲是第幾類 ──────────────────────────
def find_model():
    """有寫 MODEL_NAME 就用它；沒寫就優先 best.pt，再來是最新的 .pt。"""
    if MODEL_NAME:
        path = HERE / MODEL_NAME
        if not path.is_file():
            raise FileNotFoundError(f"找不到 {path}，請確認檔名，或把模型放在程式旁邊。")
        return path
    own = [p for p in sorted(HERE.glob("*.pt")) if not p.name.lower().startswith(PRETRAINED)]
    if not own:
        raise FileNotFoundError(
            f"程式旁邊（{HERE}）沒有自己訓練的 .pt。\n"
            "請把第 12 週的 best.pt（或微調後的模型）放進來，或在 MODEL_NAME 寫檔名。")
    best = [p for p in own if p.name.lower() == "best.pt"]
    chosen = best[0] if best else max(own, key=lambda p: p.stat().st_mtime)
    if len(own) > 1:
        print("找到多個 .pt：", "、".join(p.name for p in own),
              f"→ 使用 {chosen.name}（要換請改 MODEL_NAME）")
    return chosen


def screw_classes(names):
    """從模型的類別名稱找出「螺絲」是第幾類；只有一類就當它是螺絲。"""
    ids = [i for i, n in names.items() if any(w in str(n).lower() for w in SCREW_WORDS)]
    if ids:
        return ids
    if len(names) == 1:
        return [0]
    print("提醒：類別名稱裡找不到 screw／螺絲，改成全部類別都畫：", names)
    return None                                     # None＝不篩選，全部類別都畫


# ── 偵測與畫面 ───────────────────────────────────────────
def ascii_text(s):
    """OpenCV 的字型只能寫英文，中文先換成 ?，避免畫面亂碼。"""
    return "".join(c if ord(c) < 128 else "?" for c in s)


def detect(model, frame, classes):
    """YOLO 偵測一張，回傳方框清單和花了幾毫秒。"""
    t0 = time.perf_counter()
    result = model.predict(frame, imgsz=IMAGE_SIZE, conf=CONFIDENCE,
                           classes=classes, verbose=False)[0]
    ms = (time.perf_counter() - t0) * 1000
    boxes = result.boxes.data.cpu().tolist() if result.boxes is not None else []
    return boxes, ms                                # 每個方框：x1, y1, x2, y2, 信心, 類別


def draw_boxes(frame, boxes, names):
    """每顆螺絲畫一個綠框，左上寫編號、類別和信心值。"""
    h, w = frame.shape[:2]
    for i, (x1, y1, x2, y2, score, cls) in enumerate(boxes, 1):
        p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
        cv2.rectangle(frame, p1, p2, GREEN, 2, cv2.LINE_AA)
        label = f"#{i} {ascii_text(str(names.get(int(cls), 'screw')))} {score:.0%}"
        (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        left = max(0, min(p1[0], w - tw - 8))
        top = p1[1] - th - base - 8
        if top < 0:                                 # 框太靠上：標籤改放在框下面
            top = min(p2[1] + 2, h - th - base - 6)
        cv2.rectangle(frame, (left, top), (left + tw + 8, top + th + base + 6), DARK, -1)
        cv2.putText(frame, label, (left + 4, top + th + 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, GREEN, 2, cv2.LINE_AA)
    return frame


def draw_hud(frame, model_file, mb, fps, ms, count, fps_label, hint):
    """左上角的資訊欄：模型、FPS、數量，並對照 60 分規格。"""
    ok = fps >= 30 and mb < 5
    lines = [
        (f"Model: {ascii_text(model_file.name)}  {mb:.2f} MB", WHITE),
        (f"{fps_label} {fps:.1f}   infer {ms:.1f} ms", WHITE),
        (f"Screws: {count}", GREEN),
        (f"spec  FPS>=30: {'OK' if fps >= 30 else 'NG'}   size<5MB: {'OK' if mb < 5 else 'NG'}",
         GREEN if ok else RED),
        (f"conf {CONFIDENCE}  imgsz {IMAGE_SIZE}   {hint}", WHITE),
    ]
    scale, lh = 0.6, 26
    width = max(cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)[0][0] for t, _ in lines) + 20
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (min(width, frame.shape[1]), lh * len(lines) + 12), DARK, -1)
    cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)    # 半透明底，字比較清楚
    for i, (text, color) in enumerate(lines):
        cv2.putText(frame, text, (10, 26 + lh * i), cv2.FONT_HERSHEY_SIMPLEX,
                    scale, color, 2, cv2.LINE_AA)
    return frame


# ── 存檔 ────────────────────────────────────────────────
def save_shot(image, source, model_file, mb, count, fps, ms):
    """截圖存進 results/，並在 results/偵測紀錄.csv 記一行。"""
    RESULTS.mkdir(exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S") + f"_{int(time.time() * 1000) % 1000:03d}"
    name = f"YOLO截圖_{stamp}.png"
    cv2.imencode(".png", image)[1].tofile(str(RESULTS / name))   # 中文路徑也存得進去
    log = RESULTS / "偵測紀錄.csv"
    new = not log.exists()
    with open(log, "a", newline="", encoding="utf-8-sig") as f:   # utf-8-sig：Excel 開中文不亂碼
        writer = csv.writer(f)
        if new:
            writer.writerow(["時間", "來源", "模型", "模型MB", "螺絲數", "FPS",
                             "推論ms", "信心門檻", "影像大小", "截圖"])
        writer.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), source, model_file.name,
                         f"{mb:.2f}", count, f"{fps:.1f}", f"{ms:.1f}",
                         CONFIDENCE, IMAGE_SIZE, name])
    print("已存：", RESULTS / name)


def window_closed():
    return cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1


# ── 相機模式（和老師的一樣：一直讀、一直偵測） ─────────────
def open_camera(index):
    backends = [cv2.CAP_DSHOW, cv2.CAP_ANY] if sys.platform == "win32" else [cv2.CAP_ANY]
    for backend in backends:
        camera = cv2.VideoCapture(index, backend)
        if camera.isOpened():
            return camera
        camera.release()
    raise RuntimeError(
        f"無法開啟相機 {index}。請確認 USB 已連接、關閉占用相機的程式，"
        "再將 SOURCE 改為 0、1 或 2 試試；或改成照片資料夾名稱，用照片測。")


def run_camera(model, model_file, mb, classes, names, source):
    camera = open_camera(source)
    fps, t_prev = 0.0, time.perf_counter()
    try:
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        print("即時偵測中。點選視窗後：s 存截圖、q 或 Esc 結束。")
        while True:
            ok, frame = camera.read()
            if not ok or frame is None:
                raise RuntimeError("讀取 USB 相機影像失敗。請檢查連線及相機編號。")
            boxes, ms = detect(model, frame, classes)
            now = time.perf_counter()
            instant = 1 / max(now - t_prev, 1e-6)
            t_prev = now
            fps = instant if fps == 0 else 0.9 * fps + 0.1 * instant   # 平滑，數字才不會一直跳
            shown = draw_boxes(draw_hud(frame, model_file, mb, fps, ms, len(boxes),
                                        "FPS", "[s] save  [q] quit"), boxes, names)   # 框畫在最上層
            cv2.imshow(WINDOW, shown)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("s"), ord("S")):
                save_shot(shown, f"camera {source}", model_file, mb, len(boxes), fps, ms)
            if key in (27, ord("q"), ord("Q")) or window_closed():
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()


# ── 照片模式：用沒參與訓練的測試照片 ──────────────────────
def run_images(model, model_file, mb, classes, names, source):
    folder = Path(source) if Path(source).is_absolute() else HERE / source
    files = sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXT) if folder.is_dir() else []
    if not files:
        raise FileNotFoundError(f"{folder} 裡沒有照片（jpg、png、bmp）。")

    def read(path):                                 # np.fromfile：中文檔名也讀得到
        return cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)

    # ① 先把每一張都跑一次，存成 CSV（中途按 q 也不會少記）
    results = []
    for path in files:
        frame = read(path)
        boxes, ms = detect(model, frame, classes) if frame is not None else ([], 0.0)
        results.append((path, boxes, ms, frame is not None))
    RESULTS.mkdir(exist_ok=True)
    table = RESULTS / "照片測試結果.csv"
    with open(table, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["照片", "偵測到的螺絲數", "推論ms", "信心值",
                         "實際螺絲數（手填）", "框對的數量（手填）"])
        for path, boxes, ms, ok in results:
            confs = "、".join(f"{b[4]:.2f}" for b in boxes) if ok else "讀不到照片"
            writer.writerow([path.name, len(boxes), f"{ms:.1f}", confs, "", ""])
    times = [ms for _, _, ms, ok in results if ok]
    avg = sum(times) / len(times) if times else 0.0
    total = sum(len(b) for _, b, _, _ in results)
    print(f"照片 {len(files)} 張，共框出 {total} 顆；平均每張推論 {avg:.1f} ms"
          f"（約 {1000 / avg:.1f} FPS）" if avg else "")
    print("已存：", table)
    print("填完 CSV 的兩欄手填後：精準度＝框對的 ÷ 框的總數；召回率＝框對的 ÷ 實際螺絲總數。")

    # ② 再一張一張給你看
    print("空白鍵或 n 下一張、p 上一張、s 存截圖、q 結束。")
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    i = 0
    try:
        while True:
            path, boxes, ms, ok = results[i]
            frame = read(path) if ok else np.zeros((480, 640, 3), np.uint8)
            fps = 1000 / ms if ms > 0 else 0.0
            shown = draw_boxes(draw_hud(frame, model_file, mb, fps, ms, len(boxes), "FPS(infer)",
                                        f"{i + 1}/{len(results)}  [n] next [p] prev [s] save [q] quit"),
                               boxes, names)
            cv2.imshow(WINDOW, shown)
            while True:                             # 等按鍵；視窗被關掉也要能離開
                key = cv2.waitKey(50) & 0xFF
                if key in (ord("s"), ord("S")):
                    save_shot(shown, path.name, model_file, mb, len(boxes), fps, ms)
                    continue
                if key != 255 or window_closed():
                    break
            if key in (27, ord("q"), ord("Q")) or window_closed():
                break
            if key in (ord(" "), ord("n"), ord("N")):
                if i == len(results) - 1:
                    print("已經是最後一張，按 q 結束。")
                i = min(i + 1, len(results) - 1)
            elif key in (ord("p"), ord("P")):
                i = max(i - 1, 0)
    finally:
        cv2.destroyAllWindows()


# ── 主程式 ──────────────────────────────────────────────
def main():
    model_file = find_model()
    mb = model_file.stat().st_size / 1024 / 1024
    model = YOLO(str(model_file))
    names = model.names if isinstance(model.names, dict) else dict(enumerate(model.names))
    classes = screw_classes(names)
    print(f"模型：{model_file.name}（{mb:.2f} MB）")
    print(f"類別：{names}　要畫的類別：{'全部' if classes is None else classes}")
    if mb >= 5:
        print("提醒：模型 ≥ 5 MB，沒達到 60 分規格的「模型 < 5 MB」。")
    # 暖機：第一次推論要載入、初始化，會特別慢（實測 10 秒以上），先空跑一次，量到的時間才準
    model.predict(np.zeros((IMAGE_SIZE, IMAGE_SIZE, 3), np.uint8), imgsz=IMAGE_SIZE, verbose=False)
    source = int(SOURCE) if isinstance(SOURCE, str) and SOURCE.isdigit() else SOURCE
    if isinstance(source, int):
        run_camera(model, model_file, mb, classes, names, source)
    else:
        run_images(model, model_file, mb, classes, names, source)


if __name__ == "__main__":
    main()

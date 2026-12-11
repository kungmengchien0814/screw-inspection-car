"""Run the competition program end-to-end on the video without a display (keys never pressed)."""
import sys, importlib.util, shutil, os
from pathlib import Path
import cv2
SIM, MODEL, VIDEO = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
SIM.mkdir(parents=True, exist_ok=True)
shutil.copy("/home/worker/yolo_screw/巡檢螺絲車_比賽版.py", SIM / "巡檢螺絲車_比賽版.py")
shutil.copy(MODEL, SIM / "best.pt")
vid = SIM / "實拍影片.mp4"
if not vid.exists():
    os.symlink(VIDEO, vid)
spec = importlib.util.spec_from_file_location("race", SIM / "巡檢螺絲車_比賽版.py")
race = importlib.util.module_from_spec(spec); spec.loader.exec_module(race)
race.SOURCE = "實拍影片.mp4"
race.CONFIDENCE = float(sys.argv[4]) if len(sys.argv) > 4 else race.CONFIDENCE
cv2.namedWindow = lambda *a, **k: None
cv2.destroyAllWindows = lambda: None
last = {}
def show(name, img): last["img"] = img
cv2.imshow = show
cv2.waitKey = lambda d=0: 255
cv2.getWindowProperty = lambda *a: 1
race.beep = lambda: None
count, fps, run_dir = race.main()
cv2.imwrite(str(SIM / "last_frame.jpg"), last["img"])
print("RESULT", count, round(fps, 1), run_dir)

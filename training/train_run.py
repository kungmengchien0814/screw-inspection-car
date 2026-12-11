import sys
from ultralytics import YOLO
data, name, epochs = sys.argv[1], sys.argv[2], int(sys.argv[3])
m = YOLO("/home/worker/yolo_train/screw.pt")
m.train(data=data, epochs=epochs, patience=20, imgsz=320, batch=16, workers=2, device="cpu",
        degrees=15, project="/home/worker/yolo_train/runs", name=name, exist_ok=True, plots=False, verbose=False, seed=0)

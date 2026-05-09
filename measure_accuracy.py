import json
import urllib.request
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO


def evaluate_map(model_path: str = "yolov8n.pt"):
    model = YOLO(model_path)
    # COCO8 is a tiny benchmark set downloaded automatically by Ultralytics.
    metrics = model.val(data="coco8.yaml", imgsz=640, device="cpu", batch=1, verbose=False)
    p = float(np.mean(metrics.box.p))
    r = float(np.mean(metrics.box.r))
    m50 = float(np.mean(metrics.box.map50))
    m5095 = float(np.mean(metrics.box.map))
    results = {
        "precision": p,
        "recall": r,
        "map50": m50,
        "map50_95": m5095,
    }
    return results


def evaluate_video_confidence(model_path: str = "yolov8n.pt"):
    sample_path = Path("sample_people.mp4")
    if not sample_path.exists():
        url = "https://github.com/intel-iot-devkit/sample-videos/raw/master/people-detection.mp4"
        urllib.request.urlretrieve(url, sample_path)

    model = YOLO(model_path)
    cap = cv2.VideoCapture(str(sample_path))

    confs = []
    frame_idx = 0
    processed_frames = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_idx += 1

        # Sample every 3rd frame to keep runtime practical.
        if frame_idx % 3 != 0:
            continue

        processed_frames += 1
        results = model.predict(frame, classes=[0], conf=0.25, verbose=False)
        boxes = results[0].boxes
        if boxes is not None and len(boxes) > 0:
            for c in boxes.conf.tolist():
                confs.append(float(c))

    cap.release()

    if not confs:
        return {
            "processed_frames": processed_frames,
            "person_detections": 0,
            "avg_confidence": 0.0,
            "p90_confidence": 0.0,
        }

    arr = np.array(confs, dtype=np.float32)
    return {
        "processed_frames": processed_frames,
        "person_detections": int(arr.size),
        "avg_confidence": float(arr.mean()),
        "p90_confidence": float(np.percentile(arr, 90)),
    }


def main():
    out = {
        "benchmark_coco8": evaluate_map(),
        "sample_video_confidence": evaluate_video_confidence(),
    }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

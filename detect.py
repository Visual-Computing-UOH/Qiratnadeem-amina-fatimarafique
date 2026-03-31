"""
Real-Time Object Detection using YOLOv8
Lab Assignment - Computer Vision Pipeline
"""

import cv2
import time
import argparse
import numpy as np
from ultralytics import YOLO

# ─── Configuration ───────────────────────────────────────────────
DEFAULT_MODEL    = "yolov8n.pt"   # nano = fastest; swap to yolov8s/m/l for accuracy
DEFAULT_CONF     = 0.40           # minimum confidence threshold
DEFAULT_IOU      = 0.45           # NMS IoU threshold
DEFAULT_CAMERA   = 0              # 0 = default webcam; use 1/2 for external cameras
TARGET_FPS       = 10             # minimum acceptable FPS
# ─────────────────────────────────────────────────────────────────


def draw_detections(frame: np.ndarray, results, fps: float) -> np.ndarray:
    """Draw bounding boxes, class labels, and confidence scores on frame."""
    annotated = frame.copy()
    h, w = annotated.shape[:2]

    for result in results:
        boxes = result.boxes
        if boxes is None:
            continue

        for box in boxes:
            # Extract values
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf  = float(box.conf[0])
            cls   = int(box.cls[0])
            label = result.names[cls]

            # Color: cycle through palette based on class id
            color = get_color(cls)

            # Bounding box
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

            # Label background
            text  = f"{label}  {conf:.0%}"
            (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
            top_left  = (x1, max(y1 - th - baseline - 4, 0))
            bot_right = (x1 + tw + 4, y1)
            cv2.rectangle(annotated, top_left, bot_right, color, -1)

            # Label text
            cv2.putText(
                annotated, text,
                (x1 + 2, max(y1 - baseline - 2, th)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA,
            )

    # ── HUD overlay ──
    fps_color = (0, 220, 0) if fps >= TARGET_FPS else (0, 60, 255)
    cv2.rectangle(annotated, (0, 0), (220, 36), (0, 0, 0), -1)
    cv2.putText(annotated, f"FPS: {fps:5.1f}", (8, 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, fps_color, 2, cv2.LINE_AA)

    count = sum(len(r.boxes) for r in results if r.boxes is not None)
    cv2.putText(annotated, f"Objects: {count}", (8, h - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1, cv2.LINE_AA)

    return annotated


def get_color(class_id: int) -> tuple:
    """Return a distinct BGR color for a given class id."""
    palette = [
        (56, 228, 56),   (255, 80,  80),  (80,  160, 255),
        (255, 200, 30),  (200, 80,  255), (30,  220, 220),
        (255, 140, 30),  (100, 255, 140), (255, 80,  180),
        (80,  255, 230),
    ]
    return palette[class_id % len(palette)]


def run(camera_id: int, model_path: str, conf: float, iou: float, save: bool):
    print(f"\n{'='*55}")
    print(f"  Real-Time Object Detection  |  YOLOv8")
    print(f"  Model : {model_path}")
    print(f"  Conf  : {conf}   IoU: {iou}")
    print(f"  Camera: {camera_id}")
    print(f"{'='*55}\n")

    # Load model
    print("[INFO] Loading YOLO model …")
    model = YOLO(model_path)
    print("[INFO] Model loaded.\n")

    # Open camera
    cap = cv2.VideoCapture(camera_id)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera {camera_id}.")

    # Optional: set camera resolution
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT,  720)

    # Optional video writer
    writer = None
    if save:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter("output.mp4", fourcc, 20.0,
                                 (int(cap.get(3)), int(cap.get(4))))
        print("[INFO] Saving output to output.mp4")

    fps       = 0.0
    prev_time = time.time()

    print("[INFO] Press  Q  to quit.\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[WARN] Frame grab failed. Retrying …")
            continue

        # ── Inference ──
        results = model.predict(
            frame,
            conf=conf,
            iou=iou,
            verbose=False,
            device="cpu",   # change to "cuda" if GPU available
        )

        # ── FPS ──
        now       = time.time()
        fps       = 1.0 / (now - prev_time + 1e-9)
        prev_time = now

        # ── Draw ──
        annotated = draw_detections(frame, results, fps)

        if writer:
            writer.write(annotated)

        cv2.imshow("YOLOv8 – Real-Time Detection  [Q to quit]", annotated)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()
    print("\n[INFO] Stream closed.")


# ─── Entry Point ──────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Real-Time YOLOv8 Object Detection")
    parser.add_argument("--camera",  type=int,   default=DEFAULT_CAMERA, help="Camera index")
    parser.add_argument("--model",   type=str,   default=DEFAULT_MODEL,  help="YOLO model file")
    parser.add_argument("--conf",    type=float, default=DEFAULT_CONF,   help="Confidence threshold")
    parser.add_argument("--iou",     type=float, default=DEFAULT_IOU,    help="NMS IoU threshold")
    parser.add_argument("--save",    action="store_true",                help="Save output video")
    args = parser.parse_args()

    run(args.camera, args.model, args.conf, args.iou, args.save)

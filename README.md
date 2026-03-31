# 🎯 Real-Time Object Detection — YOLOv8 + OpenCV

A complete real-time object detection pipeline using **YOLOv8** (Ultralytics) and **OpenCV**.  
Detects 80 COCO object classes from a webcam or external camera with bounding boxes, labels, and confidence scores.

---

## 📦 Project Structure

```
realtime_detection/
├── detect.py          # Main detection script
├── requirements.txt   # Python dependencies
└── README.md          # This file
```

---

## ⚡ Quick Start

### 1. Clone / copy this project
```bash
git clone https://github.com/YOUR_USERNAME/realtime-object-detection
cd realtime-object-detection
```

### 2. Create a virtual environment (recommended)
```bash
python -m venv venv
source venv/bin/activate        # Linux / macOS
venv\Scripts\activate           # Windows
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```
> **Note:** YOLOv8 weights (`yolov8n.pt`) are downloaded automatically on first run (~6 MB).

### 4. Run detection
```bash
# Default webcam
python detect.py

# External camera (index 1)
python detect.py --camera 1

# Higher accuracy model
python detect.py --model yolov8s.pt

# Lower confidence threshold (detect more objects)
python detect.py --conf 0.3

# Save output to output.mp4
python detect.py --save
```

Press **Q** to quit the live window.

---

## 🎛️ Command-Line Arguments

| Argument    | Default      | Description                          |
|-------------|--------------|--------------------------------------|
| `--camera`  | `0`          | Camera index (0 = built-in webcam)   |
| `--model`   | `yolov8n.pt` | YOLO model weights                   |
| `--conf`    | `0.40`       | Confidence score threshold (0–1)     |
| `--iou`     | `0.45`       | NMS IoU threshold (0–1)              |
| `--save`    | *(off)*      | Save annotated video to `output.mp4` |

---

## 🧠 Model Options

| Model        | Size  | Speed      | Accuracy |
|--------------|-------|------------|----------|
| `yolov8n.pt` | ~6 MB | ⚡ Fastest  | Good     |
| `yolov8s.pt` | ~22 MB| Fast       | Better   |
| `yolov8m.pt` | ~50 MB| Moderate   | Best CPU |
| `yolov8l.pt` | ~84 MB| Slow       | High     |

**Recommendation:** Use `yolov8n.pt` for real-time (≥15 FPS on CPU). Switch to `yolov8s.pt` if you have a GPU.

---

## 📊 Performance Expectations

| Hardware           | Model        | Approx FPS |
|--------------------|--------------|-----------|
| Modern CPU (i5/i7) | yolov8n.pt   | 12–20 FPS |
| Entry GPU (GTX 1060)| yolov8n.pt  | 40–60 FPS |
| Mid GPU (RTX 3060) | yolov8s.pt   | 50–80 FPS |

---

## 🔍 What It Detects

YOLOv8 is pretrained on the **COCO dataset** — 80 classes including:

> person, bicycle, car, motorcycle, airplane, bus, train, truck, boat, traffic light, fire hydrant, stop sign, bench, cat, dog, horse, sheep, cow, elephant, bear, backpack, umbrella, handbag, laptop, mouse, keyboard, cell phone, book, clock, scissors, teddy bear, and more.

---

## 🗂️ Version Control (GitHub)

```bash
git init
git add .
git commit -m "Initial commit: YOLOv8 real-time detection pipeline"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/realtime-object-detection.git
git push -u origin main
```

---

## 📝 Lab Checklist

- [x] Captures live video from webcam / external camera
- [x] Applies pretrained YOLOv8 object detection model
- [x] Displays bounding boxes on detected objects
- [x] Displays class labels (e.g. "person", "bottle")
- [x] Displays confidence scores (e.g. "87%")
- [x] Runs in real-time (≥10 FPS on CPU with yolov8n)
- [x] FPS counter shown on-screen (green = OK, red = below target)
- [x] Object count overlay
- [x] Optional: save output video with `--save`
- [x] Version control ready (GitHub)

---

## 🛠️ Troubleshooting

**Camera not opening?**
```bash
# List available cameras (Linux)
ls /dev/video*

# Try a different index
python detect.py --camera 1
```

**Too slow?**
- Use `yolov8n.pt` (nano model — fastest)
- Reduce input resolution inside `detect.py` (change 1280×720 to 640×480)
- Add `device="cuda"` if you have an NVIDIA GPU

**ModuleNotFoundError?**
```bash
pip install ultralytics opencv-python
```

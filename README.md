# YOLO Thermal Human Detection

An object detection project focused on identifying humans in thermal imagery (both Pseudo-color and Grayscale) using YOLOv8 and YOLOv11. This model is fine-tuned for high-accuracy detection in low-visibility or nighttime conditions.

## 🚀 Overview

- **Dataset:** [Thermal Person Detection (Roboflow)](https://universe.roboflow.com/smart2/persondection-61bc2)
- **Model Architectures:** YOLOv8 (n, s, m, l, x) and YOLOv11 (n, s, m, l, x)
- **Target Class:** `person` (nc: 1)

## 📁 Project Structure

- `train.py`: Main script for training the models.
- `test_img.py` / `test_vid.py`: Scripts for running inference on images and videos.
- `data.yaml`: Dataset configuration file.
- `runs/`: Contains training results, logs, and evaluation metrics (confusion matrices, PR curves, etc.).
- `*.py_graph`: Utilities for plotting performance comparisons (AP50, mAP50-95, Latency).

## 🛠️ Setup & Installation

1. **Clone the repository:**
   ```bash
   git clone <repo-url>
   cd YOLO_thermal_detect
   ```

2. **Install dependencies:**
   ```bash
   pip install ultralytics torch supervision
   ```

3. **Prepare Data:**
   The project expects a YOLO-formatted dataset in `train/`, `valid/`, and `test/` directories (ignored by git). Update `data.yaml` if paths differ.

## 📈 Training

To start training a model, use [train.py](train.py):

```python
from ultralytics import YOLO
import torch

model = YOLO("yolov8n.pt") # or yolov11n.pt

hyperparams = {
    "batch": 32,
    "epochs": 30,
    "imgsz": 640,
    "optimizer": "AdamW",
    "lr0": 3e-5,
    "warmup_epochs": 10
}

model.train(
    data="data.yaml",
    **hyperparams
)
```

## 🔍 Inference

To run detection on a local image:

```python
from ultralytics import YOLO

model = YOLO("runs/detect/yolov8n/weights/best.pt")
results = model.predict("path/to/image.jpg", conf=0.6)
results[0].show()
```

## 📊 Performance Comparison

You can find training metrics and performance graphs inside [runs/](runs/). We compare multiple base models to find the best balance between precision and inference speed.

| Configuration | mAP50 | Latency (ms) |
| ------------- | ----- | ------------ |
| YOLOv8n       | ~X.XX | ~X.XX        |
| YOLOv11n      | ~X.XX | ~X.XX        |


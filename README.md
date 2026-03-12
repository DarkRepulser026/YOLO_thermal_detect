# YOLO Thermal Human Detection

An object detection project focused on identifying humans in thermal imagery (both Pseudo-color and Grayscale) using YOLOv8 and YOLOv11. Fine-tuned for high-accuracy detection in low-visibility or nighttime conditions, the model can also be further fine-tuned to detect other objects in thermal images.

## 🚀 Overview

- **Dataset:** [Thermal Person Detection (Roboflow)](https://universe.roboflow.com/smart2/persondection-61bc2)
- **Model Architectures:** YOLOv8 (n, s, m, l, x) and YOLOv11 (n, s, m, l, x)
- **Pre-trained Model:** [pitangent-ds/YOLOv8-human-detection-thermal](https://huggingface.co/pitangent-ds/YOLOv8-human-detection-thermal) (Hugging Face)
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
   pip install ultralytics torch supervision huggingface_hub
   ```

3. **Prepare Data:**
   The project expects a YOLO-formatted dataset in `train/`, `valid/`, and `test/` directories (ignored by git). Update `data.yaml` if paths differ.

## 🚢 Deploy Pre-trained Model

To quickly get started using the pre-trained model from Hugging Face:

```python
from huggingface_hub import hf_hub_download
from ultralytics import YOLO
from supervision import Detections
import cv2

# Download model
model_path = hf_hub_download(
    repo_id="pitangent-ds/YOLOv8-human-detection-thermal",
    filename="model.pt"
)

# Load model
model = YOLO(model_path)

# Run inference
def inference(image_path):
    cv_image = cv2.imread(image_path, cv2.IMREAD_ANYCOLOR)
    model_output = model(cv_image, conf=0.6, verbose=False)
    detections = Detections.from_ultralytics(model_output[0])
    return detections
```

## 📈 Training

To train a model from scratch or fine-tune further, use [train.py](train.py):

```python
from ultralytics import YOLO
import torch

model = YOLO("yolov8n.pt")  # or yolov11n.pt

hyperparams = {
    "batch": 32,
    "epochs": 30,
    "imgsz": [640, 480],
    "optimizer": "AdamW",
    "cos_lr": True,
    "lr0": 3e-5,
    "warmup_epochs": 10
}

model.train(
    device="cuda" if torch.cuda.is_available() else "cpu",
    data="data.yaml",
    **hyperparams
)
```

- Click here for: [Training Arguments](./training_artifacts/args.yaml)

## 🔍 Inference (Local Weights)

To run detection using locally trained weights:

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

## 📦 Libraries
```yaml
python: 3.10.13
ultralytics: 8.0.206
torch: "2.1.0+cu118"
roboflow: 1.1.9
```
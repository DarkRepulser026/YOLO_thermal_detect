from torch.cuda import device
from ultralytics import YOLO
import torch

def main():
    # Tải mô hình YOLOv8n (phiên bản nhỏ nhất, nhanh nhất của YOLOv8)
    model = YOLO("yolov8n.pt")

    # Thiết lập các siêu tham số cho quá trình huấn luyện
    hyperparams = {
        "batch": 32,             # Số lượng ảnh xử lý trong mỗi bước huấn luyện (kích thước batch)
        "amp": False,            # Tắt Tự động Trộn Độ Chính Xác (AMP); sử dụng độ chính xác 32-bit hoàn toàn
        "epochs": 30,            # Tổng số lần mô hình sẽ đi qua toàn bộ tập dữ liệu (số epochs)
        "imgsz": [640, 640],     # Kích thước ảnh đầu vào là 640x640 pixels
        "optimizer": "AdamW",    # Loại bộ tối ưu, AdamW giúp tránh quá khớp với decay trọng số
        "cos_lr": True,          # Sử dụng Lịch Trình Giảm Tốc Độ Học Hình Cosine để hội tụ mượt hơn
        "lr0": 3e-5,             # Tốc độ học ban đầu (0.00003) để kiểm soát bước cập nhật
        "warmup_epochs": 10      # Số epochs để tăng dần tốc độ học ban đầu cho mô hình ổn định
    }

    # Start training
    model.train(
        device='cuda' if torch.cuda.is_available() else 'cpu',
        data="data.yaml",
        **hyperparams
    )

if __name__ == "__main__":
    main()

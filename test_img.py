from ultralytics import YOLO

def main():
    model = YOLO('runs/yolov8n/weights/best.pt')

    model.predict(source='test/images', save=True, project='runs/detect/img_test_result')

if __name__ == "__main__":
    main()
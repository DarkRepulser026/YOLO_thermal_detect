from ultralytics import YOLO

def main():
    model = YOLO('runs/yolov8n/weights/best.pt')

    model.predict(source='test/videos', show=True, save=True, project='runs/detect/video_test_result')

if __name__ == "__main__":
    main()

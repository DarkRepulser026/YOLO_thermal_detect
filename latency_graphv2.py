import pandas as pd
import matplotlib.pyplot as plt
import os

# Folder paths for each model's results
folders_yolov8 = ['yolov8n', 'yolov8s', 'yolov8m', 'yolov8l', 'yolov8x']
folders_yolov11 = ['yolov11n', 'yolov11s', 'yolov11m', 'yolov11l', 'yolov11x']
base_folder_path = "C:\\Users\\LEGION\\PycharmProjects\\YOLOv8-human-detection-thermal\\runs"
images_per_epoch = 8000  # Replace this with the actual number of images per epoch


# Function to extract latency and mAP50-95 data from folders
def extract_data(folders):
    latency_list = []
    mAP50_95_list = []

    for folder in folders:
        csv_path = os.path.join(base_folder_path, folder, "results.csv")
        if os.path.exists(csv_path):
            data = pd.read_csv(csv_path)

            # Check if required columns are present
            if 'metrics/mAP50-95(B)' in data.columns and 'time' in data.columns:
                latency_per_image = (data['time'] / images_per_epoch)  # Convert to ms per image
                mAP50_95 = data['metrics/mAP50-95(B)']

                # Get the best mAP50-95 value and corresponding latency
                best_index = mAP50_95.idxmax()
                latency_list.append(latency_per_image[best_index])
                mAP50_95_list.append(mAP50_95[best_index])
            else:
                print(f"Required columns for mAP50-95 and time not found in {csv_path}")
        else:
            print(f"result.csv not found in {csv_path}")

    return latency_list, mAP50_95_list


# Extract data for YOLOv8 and YOLOv11
latency_yolov8, mAP50_95_yolov8 = extract_data(folders_yolov8)
latency_yolov11, mAP50_95_yolov11 = extract_data(folders_yolov11)

# Initialize a plot for COCO mAP50-95 over latency per image
plt.figure(figsize=(12, 8))

# Plot YOLOv8 best mAP50-95 values connected by a line
plt.plot(latency_yolov8, mAP50_95_yolov8, marker='o', label="YOLOv8 Best mAP50-95", color='blue')

# Plot YOLOv11 best mAP50-95 values connected by a line
plt.plot(latency_yolov11, mAP50_95_yolov11, marker='o', label="YOLOv11 Best mAP50-95", color='red')

# Add legend and show the plot
plt.title("COCO mAP50-95 over Latency (ms per image) - YOLOv8 vs YOLOv11")
plt.xlabel("Latency (ms per image)")
plt.ylabel("COCO mAP50-95")
plt.legend(title="Model")
plt.grid(True)
plt.show()

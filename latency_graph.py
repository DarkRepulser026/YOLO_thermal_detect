import pandas as pd
import matplotlib.pyplot as plt
import os

# Folder paths for each model's results
folders = ['yolov8n', 'yolov8s', 'yolov8m', 'yolov8l', 'yolov8x']
base_folder_path = "C:\\Users\\LEGION\\PycharmProjects\\YOLOv8-human-detection-thermal\\runs"
images_per_epoch = 8000  # Replace this with the actual number of images per epoch

# Initialize a plot for COCO mAP50-95 over latency per image
plt.figure(figsize=(12, 8))

# Loop through each folder to read and plot mAP50-95 against latency per image
for folder in folders:
    csv_path = os.path.join(base_folder_path, folder, "results.csv")
    if os.path.exists(csv_path):
        data = pd.read_csv(csv_path)

        # Check if required columns are present
        if 'metrics/mAP50-95(B)' in data.columns and 'time' in data.columns:
            latency_per_image = (data['time'] / images_per_epoch) # Convert to ms per image
            mAP50_95 = data['metrics/mAP50-95(B)']

            # Plot mAP50-95 against latency per image
            plt.plot(latency_per_image, mAP50_95, label=f"{folder.upper()} mAP50-95")
        else:
            print(f"Required columns for mAP50-95 and time not found in {csv_path}")
    else:
        print(f"result.csv not found in {csv_path}")

# Add legend and show the plot
plt.title("COCO mAP50-95 over Latency (ms per image)")
plt.xlabel("Latency (ms per image)")
plt.ylabel("COCO mAP50-95")
plt.legend(title="Model")
plt.grid(True)
plt.show()

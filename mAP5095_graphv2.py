import pandas as pd
import matplotlib.pyplot as plt
import os

# Folder paths for each model's results
folders_yolov8 = ['yolov8n', 'yolov8s', 'yolov8m', 'yolov8l', 'yolov8x']
folders_yolov11 = ['yolov11n', 'yolov11s', 'yolov11m', 'yolov11l', 'yolov11x']
base_folder_path = "C:\\Users\\LEGION\\PycharmProjects\\YOLOv8-human-detection-thermal\\runs"

# Function to extract the best AP@50-95 line from a group of models
def extract_best_line(folders):
    best_epochs = None
    best_ap_50_95 = None
    best_folder = None

    for folder in folders:
        csv_path = os.path.join(base_folder_path, folder, "results.csv")
        if os.path.exists(csv_path):
            data = pd.read_csv(csv_path)

            # Check if the necessary columns exist
            if 'epoch' in data.columns and 'metrics/mAP50-95(B)' in data.columns:
                epochs = data['epoch']
                ap_50_95 = data['metrics/mAP50-95(B)']

                # If this is the first folder or we find a better AP@50-95, we keep this as the best
                if best_ap_50_95 is None or ap_50_95.max() > best_ap_50_95.max():
                    best_epochs = epochs
                    best_ap_50_95 = ap_50_95
                    best_folder = folder
            else:
                print(f"Expected columns for epochs or AP@50-95 not found in {csv_path}")
        else:
            print(f"result.csv not found in {csv_path}")

    return best_epochs, best_ap_50_95, best_folder

# Get the best AP@50-95 line from YOLOv8 models
epochs_yolov8, ap_50_95_yolov8, best_model_yolov8 = extract_best_line(folders_yolov8)
print(f"Best YOLOv8 model: {best_model_yolov8}")

# Get the best AP@50-95 line from YOLOv11 models
epochs_yolov11, ap_50_95_yolov11, best_model_yolov11 = extract_best_line(folders_yolov11)
print(f"Best YOLOv11 model: {best_model_yolov11}")

# Initialize a plot
plt.figure(figsize=(12, 8))
plt.title("Best AP@50-95 Over Epochs - YOLOv8 and YOLOv11")
plt.xlabel("Epochs")
plt.ylabel("Average Precision (AP@50-95)")

# Plot the best YOLOv8 AP@50-95 line
plt.plot(epochs_yolov8, ap_50_95_yolov8, label=f"Best YOLOv8 ({best_model_yolov8.upper()})", color='blue', marker='o')

# Plot the best YOLOv11 AP@50-95 line
plt.plot(epochs_yolov11, ap_50_95_yolov11, label=f"Best YOLOv11 ({best_model_yolov11.upper()})", color='red', marker='o')

# Add a legend and show the plot
plt.legend(title="Model")
plt.grid(True)
plt.show()

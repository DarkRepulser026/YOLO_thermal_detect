import pandas as pd
import matplotlib.pyplot as plt
import os

# Folder paths for each model's results
folders = ['yolov8n', 'yolov8s', 'yolov8m', 'yolov8l', 'yolov8x', 'yolov11n', 'yolov11s', 'yolov11m', 'yolov11l']
base_folder_path = "C:\\Users\\LEGION\\PycharmProjects\\YOLOv8-human-detection-thermal\\runs"

# Initialize a plot for AP@50 and AP@50-95 over epochs
plt.figure(figsize=(12, 8))
plt.title("Average Precision (AP) Over Epochs")
plt.xlabel("Epochs")
plt.ylabel("Average Precision (AP)")

# Loop through each folder to read and plot the AP data
for folder in folders:
    csv_path = os.path.join(base_folder_path, folder, "results.csv")
    if os.path.exists(csv_path):
        data = pd.read_csv(csv_path)

        # Print the columns of the DataFrame for debugging
        print(f"Columns in {folder}: {data.columns.tolist()}")

        # Check if the necessary columns exist
        if 'epoch' in data.columns and 'metrics/mAP50(B)' in data.columns and 'metrics/mAP50-95(B)' in data.columns:
            epochs = data['epoch']
            ap_50_95 = data['metrics/mAP50-95(B)']

            # Plot AP@50 and AP@50-95
            plt.plot(epochs, ap_50_95, label=f"{folder.upper()} AP@50-95", linestyle='--')

        else:
            print(f"Expected columns for epochs, AP@50, or AP@50-95 not found in {csv_path}")
    else:
        print(f"result.csv not found in {csv_path}")

# Add legend and show the plot
plt.legend(title="Model")
plt.grid(True)
plt.show()

import pandas as pd
import os

# Folder paths for each model's results
folders = ['yolov8n', 'yolov8s', 'yolov8m', 'yolov8l', 'yolov8x']
base_folder_path = "C:\\Users\\LEGION\\PycharmProjects\\YOLOv8-human-detection-thermal\\runs"

# Loop through each folder to read and display column names and sample data
for folder in folders:
    csv_path = os.path.join(base_folder_path, folder, "results.csv")
    if os.path.exists(csv_path):
        data = pd.read_csv(csv_path)

        # Print the folder name, columns, and first few rows of data
        print(f"--- {folder.upper()} ---")
        print("Columns:", data.columns.tolist())
        print("Sample Data:")
        print(data.head())  # Print the first few rows for a quick overview
        print("\n")
    else:
        print(f"result.csv not found in {csv_path}")

import pandas as pd
import matplotlib.pyplot as plt
import os

# Folder paths for each model's results
folders = ['yolov8n', 'yolov8s', 'yolov8m', 'yolov8l', 'yolov8x']
base_folder_path = "C:\\Users\\LEGION\\PycharmProjects\\YOLOv8-human-detection-thermal\\runs"

# Initialize a plot for precision and recall over epochs
plt.figure(figsize=(12, 8))

# Loop through each folder to read and plot the precision and recall data
for folder in folders:
    csv_path = os.path.join(base_folder_path, folder, "results.csv")
    if os.path.exists(csv_path):
        data = pd.read_csv(csv_path)

        # Print the columns of the DataFrame for debugging
        print(f"Columns in {folder}: {data.columns.tolist()}")

        # Check if the necessary columns exist
        if 'metrics/precision(B)' in data.columns and 'metrics/recall(B)' in data.columns:
            epochs = data['epoch']  # Assuming there's an 'epoch' column
            precision = data['metrics/precision(B)']

            # Plot precision
            plt.plot(epochs, precision, label=f"{folder.upper()} Precision")
        else:
            print(f"Expected columns for precision and recall not found in {csv_path}")
    else:
        print(f"result.csv not found in {csv_path}")

# Add legend and show the plot
plt.title("Precision Over Epochs")
plt.xlabel("Epochs")
plt.ylabel("Score")
plt.legend(title="Model")
plt.grid(True)
plt.show()

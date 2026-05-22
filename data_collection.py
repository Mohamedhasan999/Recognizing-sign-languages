import os
import cv2
import time

# ==========================================================
# 1. Dataset Configuration
# ==========================================================

# Define the root directory for storing the image dataset
data_dir = './data' 

# Create the data directory if it does not exist to avoid IO errors
if not os.path.exists(data_dir):
    os.makedirs(data_dir)

# Number of gesture categories (e.g., 26 for English Alphabet A-Z)
number_of_classes = 26 

# Number of sample images per class to ensure a balanced dataset
dataset_size = 100 

# ==========================================================
# 2. Hardware Initialization
# ==========================================================

# Initialize the video capture object using the primary webcam (index 0)
cap = cv2.VideoCapture(0)

# ==========================================================
# 3. Main Collection Loop
# ==========================================================

# Iterate through each class to collect data individually
for j in range(number_of_classes):
    
    # Path for the specific class folder (e.g., './data/0', './data/1', ...)
    class_dir = os.path.join(data_dir, str(j)) 
    
    # Ensure a dedicated sub-folder exists for each class
    if not os.path.exists(class_dir):
        os.makedirs(class_dir)

    print(f'Ready to collect data for class: {j}')
    
    # --- Preparation Phase (Countdown) ---
    # This phase provides a buffer for the user to position their hand before capture starts
    for countdown in range(3, 0, -1):
        ret, frame = cap.read() 
        
        # Display a real-time countdown message on the video feed
        cv2.putText(frame, f'Starting class {j} in {countdown}...', (50, 50), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)
                    
        cv2.imshow('Data Collection Feed', frame)
        cv2.waitKey(1000) # Wait for 1 second per countdown tick

    # --- Capture Phase ---
    # Continuously capture and save frames until the required dataset size is reached
    counter = 0 
    while counter < dataset_size:
        ret, frame = cap.read() 
        
        # Guard clause: ensure the camera is providing valid frames
        if not ret:
            continue
            
        cv2.imshow('Data Collection Feed', frame)

        # Save the current frame as a JPEG file inside the class folder
        # Filename convention: [counter].jpg
        img_path = os.path.join(class_dir, f'{counter}.jpg')
        cv2.imwrite(img_path, frame)
        
        counter += 1 
        
        # Control the capture speed (25ms delay provides ~40 frames per second)
        # This prevents redundant, identical images from being captured too quickly
        cv2.waitKey(25) 

# ==========================================================
# 4. Resource Management
# ==========================================================

# Release the webcam and close all UI windows to free up system memory
cap.release()
cv2.destroyAllWindows()

print("Data collection completed successfully.")
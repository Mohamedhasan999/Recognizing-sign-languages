# ==========================================================
# 2. Data Preprocessing & Landmark Extraction
# ==========================================================
# Goal: Load images, extract 21 hand landmarks using MediaPipe,
# normalize the coordinates, and save them for training.

import os
import pickle
import mediapipe as mp
import cv2
import matplotlib.pyplot as plt

# Initialize MediaPipe Hands solution
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

# Configure the Hands object for static image processing
# 'static_image_mode=True' is used because we are processing a dataset, not a video stream
hands = mp_hands.Hands(
    static_image_mode=True, 
    min_detection_confidence=0.3
)

# Define path to the dataset directory
DATA_DIR = './data'

# Initialize lists to store features (landmarks) and target classes (labels)
data = [] 
labels = [] 

# Iterate through each folder in the data directory (each folder represents a class/sign)
for dir_ in os.listdir(DATA_DIR):
    class_path = os.path.join(DATA_DIR, dir_)
    
    # Ensure we are only looking at directories
    if not os.path.isdir(class_path):
        continue

    # Iterate through each image in the class directory
    for img_path in os.listdir(class_path):
        data_aux = [] # To store normalized (x, y) coordinates for one hand
        x_ = []       # To store raw x-coordinates for normalization calculation
        y_ = []       # To store raw y-coordinates for normalization calculation

        # Load image using OpenCV
        img = cv2.imread(os.path.join(class_path, img_path))
        
        # Convert BGR image to RGB (Format required by MediaPipe)
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # Process the image to detect hand landmarks
        results = hands.process(img_rgb)
        
        # If hand landmarks are detected in the image
        if results.multi_hand_landmarks:
            # We assume the first detected hand is the primary sign
            for hand_landmarks in results.multi_hand_landmarks:
                
                # Step 1: Collect all landmark coordinates
                for i in range(len(hand_landmarks.landmark)):
                    x = hand_landmarks.landmark[i].x
                    y = hand_landmarks.landmark[i].y
                    x_.append(x)
                    y_.append(y)
                
                # Step 2: Spatial Normalization
                # Subtracting the minimum value ensures the data is relative to the hand position,
                # making the model invariant to where the hand appears in the frame.
                for i in range(len(hand_landmarks.landmark)):
                    x = hand_landmarks.landmark[i].x
                    y = hand_landmarks.landmark[i].y
                    data_aux.append(x - min(x_)) 
                    data_aux.append(y - min(y_))

            # Append the processed feature vector and its label
            data.append(data_aux)
            labels.append(dir_)

# ==========================================================
# 3. Serialization (Saving the Dataset)
# ==========================================================

# Export the processed landmarks and labels to a pickle file for the training script
with open('data.pickle', 'wb') as f:
    pickle.dump({'data': data, 'labels': labels}, f)

print(f"Extraction complete. Processed {len(data)} samples.")
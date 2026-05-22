import pickle
import tkinter as tk
import cv2
import mediapipe as mp
import numpy as np
import threading
import pyttsx3

# ===============================================
# 1. Load Pre-trained Model & Initialize Mediapipe
# ===============================================

# Load the trained classification model from the pickle file
model_dict = pickle.load(open('./model.p', 'rb'))
model = model_dict['model']

# Initialize Mediapipe Hands module for landmark detection
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

# Configure hand detection settings
hands = mp_hands.Hands(static_image_mode=True, min_detection_confidence=0.3)

# Mapping of model output (integers) to corresponding Alphabet characters
labels_dict = {0:'A', 1:'B', 2:'C', 3:'D', 4:'E', 5:'F', 6:'G', 7:'H', 8:'I', 9:'J',
               10:'K', 11:'L', 12:'M', 13:'N', 14:'O', 15:'P', 16:'Q', 17:'R',
               18:'S', 19:'T', 20:'U', 21:'V', 22:'W', 23:'X', 24:'Y', 25:'Z'}

# ===============================================
# Global Variables & Text-to-Speech Engine
# ===============================================

sentence = ""        # Stores the final string built by the user
current_char = "?"   # Holds the character currently detected by the camera
engine = pyttsx3.init() # Initialize the speech engine

# ===============================================
# UI Control Functions
# ===============================================

def add_char():
    """Appends the currently detected character to the sentence."""
    global sentence, current_char
    if current_char and current_char != "?":
        sentence += current_char
        sentence_label.config(text=f"Sentence: {sentence}")

def add_space():
    """Adds a space to the sentence for word separation."""
    global sentence
    sentence += " "
    sentence_label.config(text=f"Sentence: {sentence}")

def delete_char():
    """Removes the last character from the sentence (Backspace)."""
    global sentence
    if sentence:
        sentence = sentence[:-1]
    sentence_label.config(text=f"Sentence: {sentence}")

def clear_sentence():
    """Resets the sentence to an empty string."""
    global sentence
    sentence = ""
    sentence_label.config(text="Sentence: ")

def speak_sentence():
    """Converts the constructed text sentence into audible speech."""
    global sentence
    if sentence.strip():
        engine.say(sentence)
        engine.runAndWait()

# ===============================================
# Computer Vision & Prediction Loop (Running in Thread)
# ===============================================

def camera_loop():
    """Main loop for camera feed, hand tracking, and sign recognition."""
    global current_char
    cap = cv2.VideoCapture(0) # Open the primary camera

    while True:
        ret, frame = cap.read()
        if not ret:
            continue

        H, W, _ = frame.shape
        # Convert frame to RGB as required by Mediapipe
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(frame_rgb)

        # If hands are detected in the frame
        if results.multi_hand_landmarks:
            data_aux = [] # To store normalized landmark coordinates
            x_, y_ = [], [] # To store raw coordinates for bounding box

            for hand_landmarks in results.multi_hand_landmarks:
                # Draw hand landmarks on the video feed
                mp_drawing.draw_landmarks(
                    frame,
                    hand_landmarks,
                    mp_hands.HAND_CONNECTIONS,
                    mp_drawing_styles.get_default_hand_landmarks_style(),
                    mp_drawing_styles.get_default_hand_connections_style()
                )

                # Extract X and Y coordinates of landmarks
                for i in range(len(hand_landmarks.landmark)):
                    x = hand_landmarks.landmark[i].x
                    y = hand_landmarks.landmark[i].y
                    x_.append(x)
                    y_.append(y)

                # Normalize coordinates relative to the bounding box (Min-Max scaling)
                for i in range(len(hand_landmarks.landmark)):
                    x = hand_landmarks.landmark[i].x
                    y = hand_landmarks.landmark[i].y
                    data_aux.append(x - min(x_))
                    data_aux.append(y - min(y_))

            # Calculate bounding box dimensions for visual display
            if x_ and y_:
                x1 = int(min(x_) * W) - 10
                y1 = int(min(y_) * H) - 10
                x2 = int(max(x_) * W) - 10
                y2 = int(max(y_) * H) - 10

                # Perform prediction using the loaded model
                prediction = model.predict([np.asarray(data_aux)])
                current_char = labels_dict[int(prediction[0])]

                # Draw bounding box and the predicted label on the frame
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 0), 4)
                cv2.putText(frame, current_char, (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 0, 0), 3,
                            cv2.LINE_AA)

        # Display the processed frame
        cv2.imshow("Sign Language Recognition", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'): # Press 'q' to exit
            break

    cap.release()
    cv2.destroyAllWindows()

# ===============================================
# GUI Setup (Tkinter)
# ===============================================

root = tk.Tk()
root.title("Sign Language to Text")
root.geometry("600x400")
root.configure(bg="#f0f0f0")

# Header Label
title = tk.Label(root, text="Sign Language Recognition",
                 font=("Arial", 18, "bold"),
                 bg="#f0f0f0", fg="#333")
title.pack(pady=10)

# Sentence Display Area
sentence_label = tk.Label(root, text="Sentence: ",
                          font=("Arial", 14),
                          bg="#ffffff", fg="#000000",
                          relief="sunken", anchor="w")
sentence_label.pack(fill="x", padx=20, pady=10)

# Button Container
btn_frame = tk.Frame(root, bg="#f0f0f0")
btn_frame.pack(pady=15)

# Common Style for Buttons
btn_style = {
    "font": ("Arial", 12, "bold"),
    "width": 10,
    "height": 2,
    "bg": "#4CAF50",
    "fg": "white",
    "activebackground": "#45a049",
    "relief": "raised",
    "bd": 3
}

# Create UI Buttons
tk.Button(btn_frame, text="Add Char", command=add_char, **btn_style).grid(row=0, column=0, padx=5, pady=5)
tk.Button(btn_frame, text="Space", command=add_space, **btn_style).grid(row=0, column=1, padx=5, pady=5)
tk.Button(btn_frame, text="Delete", command=delete_char, **btn_style).grid(row=0, column=2, padx=5, pady=5)
tk.Button(btn_frame, text="Clear", command=clear_sentence, **btn_style).grid(row=1, column=0, padx=5, pady=5)
tk.Button(btn_frame, text="Speak", command=speak_sentence, **btn_style).grid(row=1, column=1, padx=5, pady=5)

# ===============================================
# Execution: Starting Background Camera Thread
# ===============================================

# Run the camera loop in a separate thread so it doesn't freeze the GUI
threading.Thread(target=camera_loop, daemon=True).start()

# Start the Tkinter main event loop
root.mainloop()
import pickle
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# ==========================================================
# 1. Data Loading and Preparation
# ==========================================================

# Load the preprocessed landmark data from the pickle file
data_dict = pickle.load(open('./data.pickle', 'rb'))

# Convert data and labels into NumPy arrays for efficient processing
data = np.asarray(data_dict['data'])
labels = np.asarray(data_dict['labels'])

# Create a dictionary for mapping labels (0-25) to Characters (A-Z)
labels_dict = {i: chr(ord('A') + i) for i in range(26)}
target_names = [labels_dict[i] for i in range(26)]

# Split the dataset: 80% for training and 20% for testing
# 'stratify=labels' ensures the distribution of signs is equal in both sets
x_train, x_test, y_train, y_test = train_test_split(
    data, 
    labels, 
    test_size=0.2, 
    shuffle=True, 
    stratify=labels
)

# ==========================================================
# 2. Model Training (Random Forest)
# ==========================================================

# Initialize the Random Forest Classifier
# This ensemble model uses multiple decision trees to improve classification accuracy
model = RandomForestClassifier()

# Train the model using the training feature set
model.fit(x_train, y_train)

# Predict the signs for the test set to evaluate performance
y_predict = model.predict(x_test)

# ==========================================================
# 3. Model Evaluation & Performance Metrics
# ==========================================================

# Calculate the overall accuracy of the model
accuracy = accuracy_score(y_predict, y_test)

# Generate a detailed report including Precision, Recall, and F1-score
report = classification_report(y_test, y_predict, target_names=target_names, output_dict=True, zero_division=0)

print("-" * 50)
print(" Overall Classification Metrics Summary:")
print(f"Accuracy Score: {accuracy * 100:.2f}%")
print("-" * 50)
print("Detailed Classification Report (Precision, Recall, F1-Score per class):")
print(classification_report(y_test, y_predict, target_names=target_names, zero_division=0))
print("-" * 50)

# ==========================================================
# 4. Data Visualization (Confusion Matrix & Performance Bar Chart)
# ==========================================================

# Create a figure with two subplots for visual analysis
fig, axes = plt.subplots(nrows=1, ncols=2, figsize=(20, 9))
plt.suptitle('Model Performance Evaluation', fontsize=16)

# --- Subplot A: Confusion Matrix ---
# Visualizes how many times a sign was correctly identified vs. confused with another
cm = confusion_matrix(y_test, y_predict)
sns.heatmap(cm, 
            annot=False, # Set to False for better visibility with 26 classes
            fmt='d', 
            cmap='Blues', 
            xticklabels=target_names, 
            yticklabels=target_names,
            ax=axes[0])
axes[0].set_title('A. Confusion Matrix (Per-Class Performance)')
axes[0].set_xlabel('Predicted Label')
axes[0].set_ylabel('True Label')

# --- Subplot B: Per-Class Performance Bar Chart ---
# Comparing Precision, Recall, and F1-Score for each character
precision_list = [report[label]['precision'] for label in target_names]
recall_list = [report[label]['recall'] for label in target_names]
f1_list = [report[label]['f1-score'] for label in target_names]

x = np.arange(len(target_names))
width = 0.25

rects1 = axes[1].bar(x - width, precision_list, width, label='Precision')
rects2 = axes[1].bar(x, recall_list, width, label='Recall')
rects3 = axes[1].bar(x + width, f1_list, width, label='F1-Score')

axes[1].set_ylabel('Score Value')
axes[1].set_title('B. Precision, Recall, and F1-Score by Class')
axes[1].set_xticks(x)
axes[1].set_xticklabels(target_names)
axes[1].legend()

# Rotate labels 45 degrees for better readability
plt.setp(axes[1].get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

plt.tight_layout(rect=[0, 0, 1, 0.96]) 
plt.show()

# ==========================================================
# 5. Model Export (Serialization)
# ==========================================================

# Save the trained model to a file to be used later in the live recognition script
with open('model.p', 'wb') as f:
    pickle.dump({'model': model}, f)

print(" Updated model saved successfully to model.p")
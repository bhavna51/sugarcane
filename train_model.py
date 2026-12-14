# train_model.py
import os
import cv2
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

DATASET_PATH = "data"   # same as before
MODEL_PATH = "sugarcane_leaf_model.pkl"
CLASS_NAMES = ["Healthy", "Mosaic", "Redrot", "Rust", "Yellow"]

# --- FEATURE EXTRACTION FUNCTION ---
def extract_features(image_path):
    img = cv2.imread(image_path)
    img = cv2.resize(img, (128, 128))  # resize for consistency
    hist = cv2.calcHist([img], [0,1,2], None, [8,8,8], [0,256,0,256,0,256])
    hist = cv2.normalize(hist, hist).flatten()
    return hist

# --- LOAD DATASET ---
features = []
labels = []

for idx, cls in enumerate(CLASS_NAMES):
    folder = os.path.join(DATASET_PATH, cls)
    for file in os.listdir(folder):
        fpath = os.path.join(folder, file)
        feat = extract_features(fpath)
        features.append(feat)
        labels.append(idx)

X = np.array(features)
y = np.array(labels)

# --- TRAIN TEST SPLIT ---
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# --- TRAIN MODEL ---
clf = RandomForestClassifier(n_estimators=100, random_state=42)
clf.fit(X_train, y_train)

# --- SAVE MODEL ---
joblib.dump(clf, MODEL_PATH)
print("✅ Model trained and saved at", MODEL_PATH)

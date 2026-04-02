import os
import cv2
import numpy as np
from sklearn.svm import SVC
import joblib
import random

DATASET_PATH = "chest_xray/train"

X = []
y = []

limit = 1500   # ✅ SAME number for both classes

# LOAD TRAIN DATA (BALANCED)
for label, folder in enumerate(["NORMAL", "PNEUMONIA"]):
    path = os.path.join(DATASET_PATH, folder)

    files = os.listdir(path)
    random.shuffle(files)   # ✅ shuffle for better learning

    for img_name in files[:limit]:   # ✅ FIXED
        img_path = os.path.join(path, img_name)

        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        img = cv2.resize(img, (100, 100))

        X.append(img.flatten())
        y.append(label)

X = np.array(X) / 255.0
y = np.array(y)

print("Training model...")

model = SVC(probability=True)
model.fit(X, y)

joblib.dump(model, "model.pkl")

print("Model trained and saved!")

# ---------------- TESTING ----------------

X_test = []
y_test = []

TEST_PATH = "chest_xray/test"

limit_test = 300   # smaller for testing

for label, folder in enumerate(["NORMAL", "PNEUMONIA"]):
    path = os.path.join(TEST_PATH, folder)

    files = os.listdir(path)
    random.shuffle(files)

    for img_name in files[:limit_test]:   # ✅ FIXED
        img_path = os.path.join(path, img_name)

        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        img = cv2.resize(img, (100, 100))

        X_test.append(img.flatten())
        y_test.append(label)

X_test = np.array(X_test) / 255.0
y_test = np.array(y_test)

accuracy = model.score(X_test, y_test)
print("Test Accuracy:", accuracy)
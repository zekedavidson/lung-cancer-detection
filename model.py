import joblib
import numpy as np
import cv2   # ✅ ADD THIS

def predict_from_image(model, img):
    img = cv2.resize(img, (100, 100))

    if len(img.shape) == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    arr = img.flatten().reshape(1, -1)
    if arr.max() > 1.0:
        arr = arr / 255.0

    pred = model.predict(arr)
    prob = model.predict_proba(arr)
    print("DEBUG → Pred:", pred[0], "Prob:", prob)
    return float(pred[0]), float(prob[0][1])
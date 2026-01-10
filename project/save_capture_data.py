import os
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
import joblib

DATA_PATH = "dataset"
GESTURES = ["light weight buddy","hello","right"]

X, y = [], []

for label, gesture in enumerate(GESTURES):
    folder = os.path.join(DATA_PATH, gesture)
    for file in os.listdir(folder):
        if file.endswith(".npy"):
            X.append(np.load(os.path.join(folder, file)))
            y.append(label)

X, y = np.array(X), np.array(y)

model = KNeighborsClassifier(n_neighbors=3)
model.fit(X, y)

# Save model
joblib.dump(model, "gesture_knn.pkl")
print("Model saved as gesture_knn.pkl")
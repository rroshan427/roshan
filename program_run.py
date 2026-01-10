import cv2
import mediapipe as mp
import numpy as np
import joblib

# -------------------------
GESTURES = ["light weight buddy", "hello", "right"]  # Same order as training
CONFIDENCE_THRESHOLD = 0.6  # Minimum confidence to accept a prediction

# Load trained model
model = joblib.load("gesture_knn.pkl")

# Mediapipe setup
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)
mp_draw = mp.solutions.drawing_utils

def hand_landmarks_to_list(hand):
    """Convert Mediapipe hand landmarks to flat list [x1, y1, ..., x21, y21]"""
    return [coord for lm in hand.landmark for coord in (lm.x, lm.y)]

# Start webcam
cap = cv2.VideoCapture(0)
print("Starting live detection. Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        continue

    frame = cv2.flip(frame, 1)  # Mirror image
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    label = "No Hands"

    if result.multi_hand_landmarks:
        hand = result.multi_hand_landmarks[0]
        mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)

        coords = np.array(hand_landmarks_to_list(hand)).reshape(1, -1)

        # Check prediction
        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(coords)[0]
            max_prob = np.max(probs)
            pred_index = np.argmax(probs)
            if max_prob >= CONFIDENCE_THRESHOLD:
                label = GESTURES[pred_index]
            else:
                label = "Unknown Gesture"
        else:
            label = GESTURES[model.predict(coords)[0]]

    # Display label on screen
    cv2.putText(frame, f"Gesture: {label}", (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)

    cv2.imshow("Gesture Detection", frame)

    # Quit on 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

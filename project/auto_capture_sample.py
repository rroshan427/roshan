import cv2
import mediapipe as mp
import numpy as np
import os

# -------------------------
DATA_PATH = "dataset"
GESTURES = ["light weight buddy","hello","right"]  # Add more gestures if needed
SAMPLES_PER_GESTURE = 100

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)
mp_draw = mp.solutions.drawing_utils

os.makedirs(DATA_PATH, exist_ok=True)

def hand_landmarks_to_list(hand):
    return [coord for lm in hand.landmark for coord in (lm.x, lm.y)]

cap = cv2.VideoCapture(0)

for gesture in GESTURES:
    print(f"\nPrepare to collect data for '{gesture}'. Press SPACEBAR to start...")
    
    # Wait for Spacebar to start this gesture
    while True:
        ret, frame = cap.read()
        if not ret:
            continue
        frame = cv2.flip(frame, 1)
        cv2.putText(frame, f"Press SPACEBAR to start '{gesture}'",
                    (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
        cv2.imshow("Gesture Collection", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == 32:  # Spacebar pressed
            break
        elif key == ord('q'):
            cap.release()
            cv2.destroyAllWindows()
            exit()

    gesture_path = os.path.join(DATA_PATH, gesture)
    os.makedirs(gesture_path, exist_ok=True)
    count = 0

    while count < SAMPLES_PER_GESTURE:
        ret, frame = cap.read()
        if not ret:
            continue
        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands.process(rgb)

        if result.multi_hand_landmarks:
            hand = result.multi_hand_landmarks[0]
            coords = hand_landmarks_to_list(hand)
            np.save(os.path.join(gesture_path, f"{count}.npy"), coords)
            count += 1
            mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)

        cv2.putText(frame, f"{gesture}: {count}/{SAMPLES_PER_GESTURE}",
                    (10,50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
        cv2.imshow("Gesture Collection", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            cap.release()
            cv2.destroyAllWindows()
            exit()

    print(f"Data collection for '{gesture}' completed! Press SPACEBAR to continue to next gesture...")
    
    # Wait for Spacebar to continue to next gesture
    while True:
        ret, frame = cap.read()
        if not ret:
            continue
        frame = cv2.flip(frame, 1)
        cv2.putText(frame, f"Press SPACEBAR to continue...",
                    (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
        cv2.imshow("Gesture Collection", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == 32:  # Spacebar pressed
            break
        elif key == ord('q'):
            cap.release()
            cv2.destroyAllWindows()
            exit()

cap.release()
cv2.destroyAllWindows()
print("All gesture data collection completed!")



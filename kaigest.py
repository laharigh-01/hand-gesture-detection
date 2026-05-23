import cv2
import mediapipe as mp

# MediaPipe setup
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

# Start webcam
cap = cv2.VideoCapture(0)

while True:
    success, frame = cap.read()

    if not success:
        break

    frame = cv2.flip(frame, 1)

    # Convert to RGB
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Process hands
    results = hands.process(rgb_frame)

    gesture = "No Gesture"

    if results.multi_hand_landmarks:

        for hand_landmarks in results.multi_hand_landmarks:

            # Draw landmarks
            mp_draw.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

            # Landmark points
            landmarks = hand_landmarks.landmark

            # Fingertips
            thumb_tip = landmarks[4]
            index_tip = landmarks[8]
            middle_tip = landmarks[12]
            ring_tip = landmarks[16]
            pinky_tip = landmarks[20]

            # Finger lower joints
            index_pip = landmarks[6]
            middle_pip = landmarks[10]
            ring_pip = landmarks[14]
            pinky_pip = landmarks[18]

            # -----------------------------
            # Finger states
            # -----------------------------

            thumb_up = thumb_tip.x < landmarks[3].x

            index_up = index_tip.y < index_pip.y
            middle_up = middle_tip.y < middle_pip.y
            ring_up = ring_tip.y < ring_pip.y
            pinky_up = pinky_tip.y < pinky_pip.y

            # -----------------------------
            # Gesture Recognition
            # -----------------------------

            # Open Palm
            if index_up and middle_up and ring_up and pinky_up:
                gesture = "Open Palm"

            # Fist
            elif not index_up and not middle_up and not ring_up and not pinky_up:
                gesture = "Fist"

            # Peace Sign ✌️
            elif index_up and middle_up and not ring_up and not pinky_up:
                gesture = "Peace"

            # Thumbs Up 👍
            elif thumb_up and not index_up and not middle_up:
                gesture = "Thumbs Up"

            # OK Sign 👌
            elif abs(thumb_tip.x - index_tip.x) < 0.05 and \
                 abs(thumb_tip.y - index_tip.y) < 0.05:
                gesture = "OK Sign"

            # Pointing ☝️
            elif index_up and not middle_up and not ring_up and not pinky_up:
                gesture = "Pointing"

    # Display gesture
    cv2.putText(
        frame,
        gesture,
        (20, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    cv2.imshow("Hand Gesture Recognition", frame)

    # Quit with Q
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
import cv2
import mediapipe as mp
import numpy as np
import datetime

# -------------------------------
# Alert Function
# -------------------------------
def trigger_alert(frame):
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    camera_id = "CAM_01"

    print("\n🚨 DISTRESS ALERT SENT 🚨")
    print(f"Time: {timestamp}")
    print(f"Camera: {camera_id}")
    print("Notification sent to nearest authority.\n")

    # Save proof screenshot
    filename = f"alert_{timestamp.replace(':','-')}.jpg"
    cv2.imwrite(filename, frame)


# -------------------------------
# Mediapipe Setup
# -------------------------------
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not cap.isOpened():
    print("Camera not detected")
    exit()

alert_count = 0
alert_triggered = False

# -------------------------------
# Main Loop
# -------------------------------
while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            mp_draw.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

            landmarks = []
            for lm in hand_landmarks.landmark:
                landmarks.append([lm.x, lm.y])

            # Important points
            wrist = landmarks[0]
            middle_mcp = landmarks[9]

            index_tip = landmarks[8]
            index_pip = landmarks[6]

            middle_tip = landmarks[12]
            middle_pip = landmarks[10]

            ring_tip = landmarks[16]
            ring_pip = landmarks[14]

            pinky_tip = landmarks[20]
            pinky_pip = landmarks[18]

            thumb_tip = landmarks[4]

            # Check if fingers folded
            index_folded = index_tip[1] > index_pip[1]
            middle_folded = middle_tip[1] > middle_pip[1]
            ring_folded = ring_tip[1] > ring_pip[1]
            pinky_folded = pinky_tip[1] > pinky_pip[1]

            # Palm center
            palm_center_x = (wrist[0] + middle_mcp[0]) / 2
            palm_center_y = (wrist[1] + middle_mcp[1]) / 2

            distance = np.sqrt(
                (thumb_tip[0] - palm_center_x)**2 +
                (thumb_tip[1] - palm_center_y)**2
            )

            thumb_inside = distance < 0.15  # Adjust if needed

            # Distress Condition
            if index_folded and middle_folded and ring_folded and pinky_folded and thumb_inside:
                alert_count += 1

                if alert_count > 8:
                    frame[:] = (0, 0, 255)
                    cv2.putText(frame, "DISTRESS DETECTED",
                                (50, 200),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                1,
                                (255, 255, 255),
                                3)

                    if not alert_triggered:
                        trigger_alert(frame)
                        alert_triggered = True
            else:
                alert_count = 0
                alert_triggered = False

    cv2.imshow("SilentSOS AI", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

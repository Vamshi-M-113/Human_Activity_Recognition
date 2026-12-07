import cv2
import math
import time
from collections import deque

from activity_detection import (
    load_classifier,
    create_pose_landmarker,
    predict_frame,
    display_prediction
)
from feature_extraction import check_visibility


def calculate_torso_tilt(landmarks):
    left_shoulder, right_shoulder = landmarks[11], landmarks[12]
    left_hip, right_hip = landmarks[23], landmarks[24]

    shoulder_x = (left_shoulder.x + right_shoulder.x) / 2
    shoulder_y = (left_shoulder.y + right_shoulder.y) / 2
    hip_x = (left_hip.x + right_hip.x) / 2
    hip_y = (left_hip.y + right_hip.y) / 2

    return math.degrees(
        math.atan2(abs(shoulder_x - hip_x), abs(shoulder_y - hip_y) + 1e-8)
    )


def get_posture_status(landmarks, activity):
    if landmarks is None:
        return "Body Not Visible", None

    if not check_visibility(landmarks):
        return "Body Not Clearly Visible", None

    if activity != "sitting":
        return "Posture Monitoring: Sitting Only", None

    tilt = calculate_torso_tilt(landmarks)
    if tilt > 15:
        return "Possible Forward Lean", tilt
    return "Upright Posture", tilt


def main():
    model, model_features = load_classifier()
    landmarker = create_pose_landmarker()
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

    if not cap.isOpened():
        landmarker.close()
        raise RuntimeError("Could not open webcam.")

    previous_landmarks = None
    previous_timestamp = None
    feature_history = deque(maxlen=9)
    probability_history = deque(maxlen=12)

    print("Posture monitoring started. Press Q to quit.")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            frame = cv2.flip(frame, 1)
            timestamp_ms = time.monotonic_ns() // 1_000_000

            frame, activity, confidence, landmarks = predict_frame(
                frame, landmarker, model, model_features, timestamp_ms,
                previous_landmarks, previous_timestamp,
                feature_history, probability_history
            )

            if landmarks is not None and check_visibility(landmarks):
                previous_landmarks = list(landmarks)
                previous_timestamp = timestamp_ms
            else:
                previous_landmarks = None
                previous_timestamp = None
                feature_history.clear()
                probability_history.clear()

            posture, tilt = get_posture_status(landmarks, activity)
            frame = display_prediction(frame, activity, confidence)

            cv2.putText(
                frame, f"Posture: {posture}", (20, 145),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2
            )
            if tilt is not None:
                cv2.putText(
                    frame, f"Torso tilt: {tilt:.1f} deg", (20, 180),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2
                )

            cv2.imshow("Posture Monitoring System", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        landmarker.close()
        cv2.destroyAllWindows()
        print("Posture monitoring stopped.")


if __name__ == "__main__":
    main()

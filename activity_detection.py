
import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import joblib
import time

from collections import deque
from pathlib import Path
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from feature_extraction import extract_features, check_visibility


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "activity_model.pkl"
POSE_MODEL_PATH = BASE_DIR / "models" / "pose_landmarker_full.task"

CAMERA_INDEX = 0
CAMERA_WIDTH = 1280
CAMERA_HEIGHT = 720
VISIBILITY_THRESHOLD = 0.5

FEATURES = [
    "left_knee_angle",
    "right_knee_angle",
    "left_hip_angle",
    "right_hip_angle",
    "left_shoulder_angle",
    "right_shoulder_angle",
    "shoulder_movement",
    "hip_movement",
    "ankle_movement",
    "body_movement"
]

MOVEMENT_FEATURES = [
    "shoulder_movement",
    "hip_movement",
    "ankle_movement",
    "body_movement"
]


def load_classifier():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}. Run train_model.py first."
        )

    saved = joblib.load(MODEL_PATH)
    model = saved["model"]
    model_features = saved["features"]

    if model_features != FEATURES or model.n_features_in_ != len(FEATURES):
        raise ValueError(
            "The model does not match the final 10-feature pipeline. "
            "Run python train_model.py again."
        )

    print("\nModel loaded successfully.")
    print("Classes:", list(model.classes_))
    print("Features:", model_features)
    return model, model_features


def create_pose_landmarker():
    if not POSE_MODEL_PATH.exists():
        raise FileNotFoundError(f"Pose model not found: {POSE_MODEL_PATH}")

    options = vision.PoseLandmarkerOptions(
        base_options=python.BaseOptions(
            model_asset_path=str(POSE_MODEL_PATH)
        ),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5
    )

    return vision.PoseLandmarker.create_from_options(options)


def enhance_low_light(frame):
    """Apply mild luminance enhancement only when the frame is dark."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    brightness = float(np.mean(gray))

    if brightness >= 85:
        return frame

    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    lightness, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    lightness = clahe.apply(lightness)

    enhanced = cv2.merge((lightness, a, b))
    enhanced = cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)

    if brightness < 45:
        gamma = 0.75
        table = np.array(
            [((i / 255.0) ** gamma) * 255 for i in range(256)],
            dtype=np.uint8
        )
        enhanced = cv2.LUT(enhanced, table)

    return enhanced


def draw_landmarks(frame, landmarks):
    h, w = frame.shape[:2]
    connections = mp.tasks.vision.PoseLandmarksConnections.POSE_LANDMARKS

    for connection in connections:
        p1 = landmarks[connection.start]
        p2 = landmarks[connection.end]

        cv2.line(
            frame,
            (int(p1.x * w), int(p1.y * h)),
            (int(p2.x * w), int(p2.y * h)),
            (0, 255, 0),
            2
        )

    for point in landmarks:
        cv2.circle(
            frame,
            (int(point.x * w), int(point.y * h)),
            3,
            (0, 0, 255),
            -1
        )

    return frame


def _median_features(features, feature_history):
    """Median-filter movement measurements to suppress single-frame jitter."""
    if feature_history is None:
        return features

    feature_history.append(features.copy())
    filtered = features.copy()

    for name in MOVEMENT_FEATURES:
        filtered[name] = float(
            np.median([row[name] for row in feature_history])
        )

    for name in FEATURES[:6]:
        filtered[name] = float(
            np.median([row[name] for row in feature_history])
        )

    return filtered


def predict_frame(
    frame,
    landmarker,
    model,
    model_features,
    timestamp_ms,
    previous_landmarks=None,
    previous_timestamp=None,
    feature_history=None,
    probability_history=None
):
    original = frame.copy()
    enhanced = enhance_low_light(frame)

    rgb = cv2.cvtColor(enhanced, cv2.COLOR_BGR2RGB)
    image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb
    )

    result = landmarker.detect_for_video(image, timestamp_ms)

    prediction = "Body Not Detected"
    confidence = 0.0
    current_landmarks = None

    if result.pose_landmarks:
        current_landmarks = result.pose_landmarks[0]
        frame = draw_landmarks(original, current_landmarks)

        if check_visibility(current_landmarks, VISIBILITY_THRESHOLD):
            elapsed = None

            if previous_timestamp is not None:
                elapsed = (timestamp_ms - previous_timestamp) / 1000.0

            features = extract_features(
                current_landmarks,
                previous_landmarks,
                elapsed
            )

            if any(name not in features for name in model_features):
                raise ValueError("Live features do not match trained model.")

            filtered = _median_features(features, feature_history)

            values = [[filtered[name] for name in model_features]]
            input_df = pd.DataFrame(values, columns=model_features)

            if not np.isfinite(input_df.to_numpy()).all():
                raise ValueError("Invalid/NaN feature values from pose extraction.")

            current_probabilities = model.predict_proba(input_df)[0]

            if probability_history is not None:
                probability_history.append(current_probabilities)
                probabilities = np.mean(
                    np.asarray(probability_history),
                    axis=0
                )
            else:
                probabilities = current_probabilities

            best_index = int(np.argmax(probabilities))
            prediction = str(model.classes_[best_index])
            confidence = float(probabilities[best_index])

            # Detect an upright posture.
            upright = (
                filtered["left_knee_angle"] > 165
                and filtered["right_knee_angle"] > 165
                and filtered["left_hip_angle"] > 155
                and filtered["right_hip_angle"] > 155
                and filtered["left_shoulder_angle"] < 35
                and filtered["right_shoulder_angle"] < 35
            )

            # Adjusted stationary thresholds using your live measurements.
            stationary = (
                filtered["ankle_movement"] < 0.075
                and filtered["body_movement"] < 0.060
                and filtered["shoulder_movement"] < 0.080
                and filtered["hip_movement"] < 0.080
            )

            if upright and stationary:
                prediction = "standing"
                standing_index = list(model.classes_).index("standing")
                confidence = float(probabilities[standing_index])

            if int(timestamp_ms) % 1000 < 35:
                print("\nLIVE FEATURES (temporally filtered)")

                for name in model_features:
                    print(f"{name}: {filtered[name]:.4f}")

                print("PROBABILITIES")

                for name, probability in zip(model.classes_, probabilities):
                    print(f"{name}: {probability * 100:.1f}%")

                print(
                    f"FINAL PREDICTION: {prediction.upper()} "
                    f"({confidence * 100:.1f}%)"
                )

        else:
            prediction = "Move Back / Improve Lighting"

    return frame, prediction, confidence, current_landmarks


def display_prediction(frame, prediction, confidence):
    cv2.rectangle(frame, (10, 10), (560, 105), (25, 25, 25), -1)

    cv2.putText(
        frame,
        f"Activity: {prediction.upper()}",
        (22, 48),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.85,
        (0, 255, 0),
        2
    )

    cv2.putText(
        frame,
        f"Confidence: {confidence * 100:.1f}%",
        (22, 84),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2
    )

    return frame


def main():
    print("\nStarting Human Activity Recognition...")

    model, model_features = load_classifier()
    landmarker = create_pose_landmarker()

    camera = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)

    if not camera.isOpened():
        landmarker.close()
        raise RuntimeError("Unable to open webcam.")

    print("Webcam started. Keep the full body in view.")
    print("Press Q to quit.")

    previous_landmarks = None
    previous_timestamp = None

    feature_history = deque(maxlen=9)
    probability_history = deque(maxlen=12)

    try:
        while True:
            ok, frame = camera.read()

            if not ok:
                print("Unable to read webcam frame.")
                break

            frame = cv2.flip(frame, 1)
            timestamp_ms = time.monotonic_ns() // 1_000_000

            frame, activity, confidence, current_landmarks = predict_frame(
                frame,
                landmarker,
                model,
                model_features,
                timestamp_ms,
                previous_landmarks,
                previous_timestamp,
                feature_history,
                probability_history
            )

            if (
                current_landmarks is not None
                and check_visibility(current_landmarks, VISIBILITY_THRESHOLD)
            ):
                previous_landmarks = list(current_landmarks)
                previous_timestamp = timestamp_ms
            else:
                previous_landmarks = None
                previous_timestamp = None
                feature_history.clear()
                probability_history.clear()

            frame = display_prediction(frame, activity, confidence)
            cv2.imshow("Human Activity Recognition", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        camera.release()
        landmarker.close()
        cv2.destroyAllWindows()
        print("Activity detection stopped.")


if __name__ == "__main__":
    main()

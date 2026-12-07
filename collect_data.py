import cv2
import mediapipe as mp
import pandas as pd
import time

from pathlib import Path
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from feature_extraction import extract_features, check_visibility


BASE_DIR = Path(__file__).resolve().parent
POSE_PATH = BASE_DIR / "models" / "pose_landmarker_full.task"
DATA_PATH = BASE_DIR / "data" / "activity_data.csv"

ACTIVITIES = [
    "sitting", "standing", "walking",
    "running", "bending", "squatting"
]

FEATURES = [
    "left_knee_angle", "right_knee_angle",
    "left_hip_angle", "right_hip_angle",
    "left_shoulder_angle", "right_shoulder_angle",
    "shoulder_movement", "hip_movement",
    "ankle_movement", "body_movement"
]
COLUMNS = FEATURES + ["activity"]


def create_landmarker():
    options = vision.PoseLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=str(POSE_PATH)),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5
    )
    return vision.PoseLandmarker.create_from_options(options)


def save_records(records):
    if records:
        pd.DataFrame(records, columns=COLUMNS).to_csv(DATA_PATH, index=False)
        print(f"Saved {len(records)} total records to {DATA_PATH}")


def collect_one(activity, landmarker, camera, records):
    print(f"\nPrepare for {activity.upper()}. Starting in 5 seconds.")
    start = time.time()

    while time.time() - start < 5:
        ok, frame = camera.read()
        if not ok:
            return False
        frame = cv2.flip(frame, 1)
        cv2.putText(
            frame, f"{activity.upper()} - Starting soon",
            (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2
        )
        cv2.imshow("Data Collection", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            return False

    start = time.time()
    previous = None
    previous_ms = None
    valid_frames = 0
    added = 0

    while time.time() - start < 30:
        ok, frame = camera.read()
        if not ok:
            break

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        timestamp_ms = time.monotonic_ns() // 1_000_000
        result = landmarker.detect_for_video(image, timestamp_ms)

        if result.pose_landmarks and check_visibility(result.pose_landmarks[0]):
            landmarks = result.pose_landmarks[0]
            elapsed = (
                (timestamp_ms - previous_ms) / 1000.0
                if previous_ms is not None else None
            )
            features = extract_features(landmarks, previous, elapsed)

            valid_frames += 1
            if valid_frames % 5 == 0:
                row = {name: features[name] for name in FEATURES}
                row["activity"] = activity
                records.append(row)
                added += 1

            previous = list(landmarks)
            previous_ms = timestamp_ms
        else:
            previous = None
            previous_ms = None

        remaining = max(0, 30 - int(time.time() - start))
        cv2.putText(
            frame, f"{activity.upper()} | Samples: {added} | Left: {remaining}s",
            (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2
        )
        cv2.imshow("Data Collection", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    save_records(records)
    print(f"{activity}: added {added} samples.")
    return True


def main():
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)

    records = []
    if DATA_PATH.exists():
        old = pd.read_csv(DATA_PATH)
        if all(col in old.columns for col in COLUMNS):
            records = old[COLUMNS].dropna().to_dict("records")
        else:
            raise ValueError(
                "Existing CSV does not contain the final 10-feature format. "
                "Keep a backup before collecting new data."
            )

    landmarker = create_landmarker()
    camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    if not camera.isOpened():
        landmarker.close()
        raise RuntimeError("Could not open webcam.")

    print("Enter one of the six activity names. Type exit to finish.")
    try:
        while True:
            activity = input(
                "\nActivity (sitting/standing/walking/running/bending/squatting): "
            ).strip().lower()

            if activity == "exit":
                break
            if activity not in ACTIVITIES:
                print("Invalid activity name.")
                continue

            if not collect_one(activity, landmarker, camera, records):
                break
    finally:
        save_records(records)
        camera.release()
        landmarker.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

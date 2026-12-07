import numpy as np


def calculate_angle(a, b, c):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    c = np.asarray(c, dtype=float)

    radians = (
        np.arctan2(c[1] - b[1], c[0] - b[0])
        - np.arctan2(a[1] - b[1], a[0] - b[0])
    )

    angle = abs(np.degrees(radians))
    return 360.0 - angle if angle > 180.0 else angle


def calculate_distance(point1, point2):
    return float(np.linalg.norm(np.asarray(point2) - np.asarray(point1)))


def check_visibility(landmarks, threshold=0.5):
    important = [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]
    return all(
        getattr(landmarks[i], "visibility", 0.0) >= threshold
        for i in important
    )


def calculate_movement(current, previous, indices, elapsed_seconds):
    if previous is None or elapsed_seconds is None or elapsed_seconds <= 0:
        return 0.0

    distances = []
    for i in indices:
        p1 = (current[i].x, current[i].y)
        p0 = (previous[i].x, previous[i].y)
        distances.append(calculate_distance(p0, p1))

    return float(np.mean(distances) / elapsed_seconds)


def extract_features(landmarks, previous_landmarks=None, elapsed_seconds=None):
    # Six joint angles
    left_knee = calculate_angle(
        [landmarks[23].x, landmarks[23].y],
        [landmarks[25].x, landmarks[25].y],
        [landmarks[27].x, landmarks[27].y]
    )
    right_knee = calculate_angle(
        [landmarks[24].x, landmarks[24].y],
        [landmarks[26].x, landmarks[26].y],
        [landmarks[28].x, landmarks[28].y]
    )
    left_hip = calculate_angle(
        [landmarks[11].x, landmarks[11].y],
        [landmarks[23].x, landmarks[23].y],
        [landmarks[25].x, landmarks[25].y]
    )
    right_hip = calculate_angle(
        [landmarks[12].x, landmarks[12].y],
        [landmarks[24].x, landmarks[24].y],
        [landmarks[26].x, landmarks[26].y]
    )
    left_shoulder = calculate_angle(
        [landmarks[13].x, landmarks[13].y],
        [landmarks[11].x, landmarks[11].y],
        [landmarks[23].x, landmarks[23].y]
    )
    right_shoulder = calculate_angle(
        [landmarks[14].x, landmarks[14].y],
        [landmarks[12].x, landmarks[12].y],
        [landmarks[24].x, landmarks[24].y]
    )

    shoulder_mid = (
        (landmarks[11].x + landmarks[12].x) / 2,
        (landmarks[11].y + landmarks[12].y) / 2
    )
    hip_mid = (
        (landmarks[23].x + landmarks[24].x) / 2,
        (landmarks[23].y + landmarks[24].y) / 2
    )
    torso_height = calculate_distance(shoulder_mid, hip_mid)
    safe_torso_height = max(torso_height, 1e-6)

    # Movement is already normalized by torso height here.
    # DO NOT divide these values by torso_height again in train_model.py.
    shoulder_movement = calculate_movement(
        landmarks, previous_landmarks, [11, 12], elapsed_seconds
    ) / safe_torso_height
    hip_movement = calculate_movement(
        landmarks, previous_landmarks, [23, 24], elapsed_seconds
    ) / safe_torso_height
    ankle_movement = calculate_movement(
        landmarks, previous_landmarks, [27, 28], elapsed_seconds
    ) / safe_torso_height
    body_movement = calculate_movement(
        landmarks, previous_landmarks, [11, 12, 23, 24, 27, 28],
        elapsed_seconds
    ) / safe_torso_height

    return {
        "left_knee_angle": left_knee,
        "right_knee_angle": right_knee,
        "left_hip_angle": left_hip,
        "right_hip_angle": right_hip,
        "left_shoulder_angle": left_shoulder,
        "right_shoulder_angle": right_shoulder,
        "shoulder_movement": shoulder_movement,
        "hip_movement": hip_movement,
        "ankle_movement": ankle_movement,
        "body_movement": body_movement
    }

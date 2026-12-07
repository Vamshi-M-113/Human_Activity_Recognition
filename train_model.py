import joblib
import pandas as pd

from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)
from sklearn.model_selection import train_test_split


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "activity_data.csv"
MODEL_PATH = BASE_DIR / "models" / "activity_model.pkl"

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

EXPECTED_ACTIVITIES = {
    "sitting", "standing", "walking",
    "running", "bending", "squatting"
}


def main():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)
    print("Original dataset shape:", df.shape)

    missing_columns = [c for c in FEATURES + ["activity"] if c not in df.columns]
    if missing_columns:
        raise ValueError(f"Dataset is missing columns: {missing_columns}")

    # Keep only valid six-class records. The feature values in this CSV
    # were already normalized by feature_extraction.py.
    df = df[FEATURES + ["activity"]].copy()
    df = df.dropna()
    df = df[df["activity"].isin(EXPECTED_ACTIVITIES)]
    df = df[(df[FEATURES].abs() < 1e6).all(axis=1)]

    if set(df["activity"].unique()) != EXPECTED_ACTIVITIES:
        raise ValueError(
            "Dataset must contain all six activities: "
            + ", ".join(sorted(EXPECTED_ACTIVITIES))
        )

    X = df[FEATURES]
    y = df["activity"]

    print("\nClean dataset shape:", df.shape)
    print("\nActivity counts:")
    print(y.value_counts())

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=300,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    print(f"\nTest accuracy: {accuracy * 100:.2f}%")
    print("\nClassification report:")
    print(classification_report(y_test, predictions, zero_division=0))
    print("\nConfusion matrix (class order shown below):")
    print(model.classes_)
    print(confusion_matrix(y_test, predictions, labels=model.classes_))

    importance = pd.DataFrame({
        "Feature": FEATURES,
        "Importance": model.feature_importances_
    }).sort_values("Importance", ascending=False)

    print("\nFeature importance:")
    print(importance.to_string(index=False))

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": model,
            "features": FEATURES,
            "activities": sorted(EXPECTED_ACTIVITIES),
            "normalization": "movement_features_already_torso_normalized"
        },
        MODEL_PATH
    )

    print(f"\nModel saved: {MODEL_PATH}")
    print("\nIMPORTANT: movement features were NOT divided by torso_height again.")


if __name__ == "__main__":
    main()

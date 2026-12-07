
import time
import threading
from pathlib import Path

import cv2
import pandas as pd
import streamlit as st

from av import VideoFrame
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase

from activity_detection import (
    load_classifier,
    create_pose_landmarker,
    predict_frame
)

from posture_monitor import get_posture_status


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "data" / "activity_data.csv"
MODEL_PATH = BASE_DIR / "models" / "activity_model.pkl"


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Human Activity Recognition",
    page_icon="🏃",
    layout="wide",
    initial_sidebar_state="expanded"
)


# --------------------------------------------------
# CUSTOM DESIGN
# --------------------------------------------------

st.markdown("""
<style>

.stApp {
    background: linear-gradient(135deg, #0b1120, #14283c);
    color: #f1f5f9;
}

[data-testid="stSidebar"] {
    background-color: #101d2d;
    border-right: 1px solid #263b50;
}

h1, h2, h3, h4, p, label {
    color: #f1f5f9;
}

.main-title {
    font-size: 32px;
    font-weight: 800;
    color: #60d5fa;
}

.subtitle {
    color: #a9bfd3;
    margin-bottom: 25px;
}

.info-card {
    background: #1b3045;
    padding: 20px;
    border-radius: 14px;
    border: 1px solid #304b63;
    margin-bottom: 12px;
}

.info-card h3 {
    color: #60d5fa;
}

.info-card p {
    color: #d3e1ed;
}

[data-testid="stMetric"] {
    background: #1b3045;
    border: 1px solid #304b63;
    padding: 16px;
    border-radius: 13px;
}

[data-testid="stMetricValue"] {
    color: #60d5fa;
}

.stButton > button {
    background: #0891b2;
    color: white;
    border-radius: 9px;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# ACTIVITY LIST
# --------------------------------------------------

activity_names = [
    "🪑 Sitting",
    "🧍 Standing",
    "🚶 Walking",
    "🏃 Running",
    "🙇 Bending",
    "🦵 Squatting"
]


# --------------------------------------------------
# LOAD MODEL AND DATASET
# --------------------------------------------------

@st.cache_resource
def get_model():

    model, model_features = load_classifier()

    return model, model_features


@st.cache_data
def load_dataset():

    if DATA_PATH.exists():
        return pd.read_csv(DATA_PATH)

    return None


# --------------------------------------------------
# LIVE VIDEO PROCESSOR
# --------------------------------------------------

class ActivityVideoProcessor(VideoProcessorBase):

    def __init__(self):

        self.model, self.model_features = get_model()

        self.landmarker = create_pose_landmarker()

        self.lock = threading.Lock()

    def recv(self, frame):

        with self.lock:

            try:

                # Convert browser video to OpenCV format.
                image = frame.to_ndarray(format="bgr24")

                timestamp_ms = (
                    time.monotonic_ns() // 1_000_000
                )

                # Activity recognition.
                (
                    result_frame,
                    activity,
                    confidence,
                    landmarks
                ) = predict_frame(
                    image,
                    self.landmarker,
                    self.model,
                    self.model_features,
                    timestamp_ms
                )

                # Posture monitoring.
                posture, tilt = get_posture_status(
                    landmarks,
                    activity
                )

                # --------------------------------------
                # COMPACT PREDICTION PANEL
                # --------------------------------------

                panel_width = min(
                    390,
                    max(100, result_frame.shape[1] - 20)
                )

                panel_height = 105

                # Small background panel.
                cv2.rectangle(
                    result_frame,
                    (10, 10),
                    (10 + panel_width, 10 + panel_height),
                    (25, 35, 45),
                    -1
                )

                # Activity.
                cv2.putText(
                    result_frame,
                    f"Activity: {str(activity).upper()}",
                    (22, 38),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (80, 220, 255),
                    2
                )

                # Confidence.
                cv2.putText(
                    result_frame,
                    f"Confidence: {float(confidence):.1%}",
                    (22, 68),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (255, 255, 255),
                    2
                )

                # Posture.
                cv2.putText(
                    result_frame,
                    f"Posture: {str(posture)}",
                    (22, 94),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.50,
                    (100, 255, 150),
                    2
                )

                # Torso tilt at bottom-left.
                if tilt is not None:

                    cv2.putText(
                        result_frame,
                        f"Torso Tilt: {tilt:.1f} degrees",
                        (20, result_frame.shape[0] - 20),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (255, 255, 255),
                        1
                    )

                return VideoFrame.from_ndarray(
                    result_frame,
                    format="bgr24"
                )

            except Exception:

                error_frame = frame.to_ndarray(
                    format="bgr24"
                )

                cv2.putText(
                    error_frame,
                    "Detection Error",
                    (30, 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 0, 255),
                    2
                )

                return VideoFrame.from_ndarray(
                    error_frame,
                    format="bgr24"
                )


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:

    st.markdown("## 🏃 Activity AI")

    st.caption("Human Activity Recognition System")

    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "Dashboard",
            "Live Activity Detection",
            "About Project"
        ]
    )

    st.divider()

    st.markdown("### Supported Activities")

    for activity in activity_names:
        st.write(activity)

    st.divider()

    st.caption("MediaPipe + Random Forest")


# --------------------------------------------------
# APPLICATION HEADER
# --------------------------------------------------

st.markdown(
    '<div class="main-title">'
    'Human Activity Recognition & Posture Monitoring'
    '</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'AI-powered human activity recognition using computer vision '
    'and machine learning.'
    '</div>',
    unsafe_allow_html=True
)


# ==================================================
# DASHBOARD
# ==================================================

if page == "Dashboard":

    st.header("📊 Project Dashboard")

    st.write(
        "Explore dataset information and supported human activities."
    )

    df = load_dataset()

    if df is not None and "activity" in df.columns:

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Dataset Samples",
            f"{len(df):,}"
        )

        c2.metric(
            "Activity Classes",
            df["activity"].nunique()
        )

        c3.metric(
            "Model Features",
            10
        )

        st.divider()

        left, right = st.columns([1.2, 1])

        with left:

            st.subheader("Activity Distribution")

            counts = (
                df["activity"]
                .value_counts()
                .sort_values(ascending=False)
            )

            st.bar_chart(counts)

        with right:

            st.subheader("Dataset Information")

            st.markdown(
                f"""
                <div class="info-card">
                    <h3>Dataset Overview</h3>
                    <p>Total samples: {len(df)}</p>
                    <p>Activities: {df['activity'].nunique()}</p>
                    <p>Total columns: {len(df.columns)}</p>
                    <p>Missing values: {int(df.isnull().sum().sum())}</p>
                </div>
                """,
                unsafe_allow_html=True
            )

            if MODEL_PATH.exists():
                st.success("Trained model available")
            else:
                st.error("Trained model not found")

        with st.expander("View Dataset Preview"):

            st.dataframe(
                df.head(15),
                use_container_width=True
            )

    else:

        st.warning("Dataset file not found.")

    st.divider()

    st.subheader("System Workflow")

    columns = st.columns(5)

    steps = [
        ("📷 Camera", "Video input"),
        ("🦴 MediaPipe", "Pose detection"),
        ("📐 Features", "Feature extraction"),
        ("🤖 Random Forest", "Activity prediction"),
        ("🧍 Monitoring", "Posture checking")
    ]

    for column, (heading, description) in zip(columns, steps):

        with column:

            st.markdown(
                f"""
                <div class="info-card">
                    <h3>{heading}</h3>
                    <p>{description}</p>
                </div>
                """,
                unsafe_allow_html=True
            )


# ==================================================
# LIVE ACTIVITY DETECTION
# ==================================================

elif page == "Live Activity Detection":

    st.header("🎥 Live Activity Detection")

    st.write(
        "Start your webcam to continuously recognize "
        "human activities and monitor posture."
    )

    st.info(
        "Keep your full body visible in the camera. "
        "Ensure sufficient lighting and avoid blocking your body."
    )

    if not MODEL_PATH.exists():

        st.error(
            "Trained model not found. "
            "Check models/activity_model.pkl."
        )

    else:

        st.subheader("Live Webcam")

        webrtc_streamer(
            key="human-activity-recognition",
            video_processor_factory=ActivityVideoProcessor,
            media_stream_constraints={
                "video": True,
                "audio": False
            },
            async_processing=True
        )

        st.caption(
            "Click Start to begin webcam detection "
            "and Stop to end it."
        )

    st.divider()

    st.subheader("Activities Recognized")

    cols = st.columns(3)

    for index, name in enumerate(activity_names):

        with cols[index % 3]:

            st.markdown(
                f"""
                <div class="info-card">
                    <h3>{name}</h3>
                </div>
                """,
                unsafe_allow_html=True
            )


# ==================================================
# ABOUT PROJECT
# ==================================================

elif page == "About Project":

    st.header("ℹ️ About the Project")

    st.markdown("""
    <div class="info-card">
        <h3>Project Overview</h3>
        <p>
        Human Activity Recognition and Posture Monitoring is a
        machine learning and computer vision project that identifies
        human activities using body pose landmarks.
        It also monitors posture using detected body landmarks.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.subheader("Project Objectives")

    st.write("""
    - Recognize six human activities.
    - Extract body angles and movement features.
    - Predict activities using a trained Random Forest model.
    - Monitor posture using MediaPipe landmarks.
    - Display predictions continuously through a webcam.
    """)

    st.divider()

    st.subheader("Supported Activities")

    cols = st.columns(3)

    for index, activity in enumerate(activity_names):

        with cols[index % 3]:

            st.markdown(
                f"""
                <div class="info-card">
                    <h3>{activity}</h3>
                </div>
                """,
                unsafe_allow_html=True
            )

    st.divider()

    st.subheader("Technologies Used")

    st.write(
        "Python | MediaPipe | OpenCV | NumPy | Pandas | "
        "Scikit-learn | Streamlit | Streamlit-WebRTC"
    )

    st.divider()

    st.subheader("System Workflow")

    st.write("""
    1. Capture continuous video from the webcam.
    2. Detect body landmarks using MediaPipe.
    3. Extract body angles and movement features.
    4. Classify the activity using Random Forest.
    5. Monitor posture and display the results.
    """)

    st.divider()

    st.caption(
        "Human Activity Recognition & Posture Monitoring"
    )

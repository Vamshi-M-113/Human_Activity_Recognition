# 🧍 Human Activity Recognition and Posture Monitoring

A Machine Learning and Computer Vision project that recognizes human activities and monitors body posture in real time using **MediaPipe Pose, Random Forest, and OpenCV**. The project identifies six human activities through webcam video and provides posture-related feedback using extracted body landmarks and movement features.

## 🚀 Project Demo Video

👉 Live Application:(https://www.linkedin.com/feed/update/urn:li:activity:7535673135602524160/)

## 📌 Project Overview

This project focuses on developing a real-time Human Activity Recognition and Posture Monitoring system using Computer Vision and Machine Learning techniques.

The system uses MediaPipe Pose to detect human body landmarks from webcam video. Important body joint angles and movement features are extracted from these landmarks and passed to a trained Random Forest classifier to predict the current human activity.

The project covers an end-to-end activity recognition workflow:

**Video Capture → Pose Detection → Feature Extraction → Data Processing → Random Forest Model → Activity Prediction → Posture Monitoring → Streamlit Application**

## 🎯 Objective

The main objective is to develop a real-time system that recognizes human activities and monitors body posture using computer vision and machine learning.

The system recognizes the following six activities:

1. 🪑 Sitting
2. 🧍 Standing
3. 🚶 Walking
4. 🏃 Running
5. 🤸 Bending
6. 🏋️ Squatting

The project also aims to analyze body movements, calculate joint angles, and provide posture-related feedback.

## 🛠️ Technologies Used

- Python
- NumPy
- Pandas
- OpenCV
- MediaPipe
- Scikit-learn
- Random Forest Classifier
- Joblib
- Streamlit
- Streamlit-WebRTC
- Matplotlib
- Jupyter Notebook

## 📊 Dataset

A custom dataset was collected using MediaPipe Pose landmarks and feature extraction techniques.

The dataset contains numerical features representing body posture, joint angles, and body movement, along with their corresponding activity labels.

### Dataset Information

- Total Records: 898
- Total Columns: 14
- Input Features: 13? 

**Note:** The trained model currently uses 10 selected features for classification.

### Activity Distribution

| Activity | Number of Records |
|---|---:|
| Bending | 184 |
| Sitting | 179 |
| Walking | 162 |
| Running | 133 |
| Standing | 120 |
| Squatting | 120 |
| **Total** | **898** |

## 🧹 Data Preprocessing and Feature Extraction

MediaPipe Pose is used to detect important body landmarks from video frames.

The extracted landmarks are used to calculate different body movement and joint-angle features.

### Feature Extraction

The project uses the following 10 features for activity classification:

- Left Knee Angle
- Right Knee Angle
- Left Hip Angle
- Right Hip Angle
- Left Shoulder Angle
- Right Shoulder Angle
- Shoulder Movement
- Hip Movement
- Ankle Movement
- Body Movement

### Preprocessing Steps

- Detect human pose landmarks.
- Extract body coordinates.
- Calculate joint angles.
- Calculate body movement features.
- Prepare numerical features for model prediction.
- Apply temporal filtering to improve prediction stability.

## 🤖 Machine Learning Model – Random Forest

Random Forest Classifier is implemented to recognize human activities based on extracted body features.

Random Forest combines multiple decision trees to make predictions and classify the detected activity into one of the six categories.

### Model Workflow

1. Load the collected activity dataset.
2. Separate input features and activity labels.
3. Split the dataset into training and testing sets.
4. Train the Random Forest Classifier.
5. Evaluate model performance.
6. Save the trained model using Joblib.
7. Use the saved model for real-time activity prediction.

### Model Details

- Algorithm: Random Forest Classifier
- Input: 10 selected pose and movement features
- Output: Six activity classes
- Saved Model: `models/activity_model.pkl`

## 📈 Model Evaluation

The trained Random Forest model was evaluated using test data.

### Evaluation Metrics

- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix
- Classification Report

<badge color="success">97.22% Offline Test Accuracy</badge>

The model achieved approximately **97.22% accuracy** during offline evaluation.

*Note: Actual real-time performance may vary depending on camera position, lighting conditions, body visibility, and movement.*

## 🔍 Real-Time Activity Recognition

The project uses a webcam to continuously capture video frames and recognize human activities.

### Real-Time Detection Workflow

1. Capture live webcam video.
2. Detect body landmarks using MediaPipe Pose.
3. Extract joint angles and movement features.
4. Apply the trained Random Forest model.
5. Predict the human activity.
6. Display the activity and confidence score.
7. Monitor posture and display posture status.

## 🧍 Posture Monitoring

The system also includes posture monitoring to analyze body alignment.

### Posture Monitoring Features

- Analyze body posture using detected landmarks.
- Calculate torso tilt.
- Identify posture-related conditions.
- Display posture status along with activity predictions.

## 🌐 Streamlit Application

A Streamlit web application is developed to provide an interactive interface for Human Activity Recognition and Posture Monitoring.

### Application Features

- Interactive project dashboard.
- Real-time webcam activity detection.
- Live activity prediction.
- Prediction confidence display.
- Posture status monitoring.
- Visual presentation of project information.

### Application Workflow

User opens the Streamlit application

↓

Webcam captures live video

↓

MediaPipe detects body landmarks

↓

Feature extraction and preprocessing

↓

Trained Random Forest model

↓

Activity prediction

↓

Posture monitoring and live display

## 📁 Project Structure

```text
Human_Activity_Recognition/
│
├── data/
│   └── activity_data.csv
│
├── models/
│   ├── activity_model.pkl
│   └── pose_landmarker_full.task
│
├── collect_data.py
├── feature_extraction.py
├── train_model.py
├── activity_detection.py
├── posture_monitor.py
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

## ⚙️ Installation

### 1. Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Move into the Project Directory

```bash
cd Human_Activity_Recognition
```

### 3. Install Required Libraries

```bash
pip install -r requirements.txt
```

## ▶️ Run the Project

### Run Standalone Activity Detection

```bash
python activity_detection.py
```

### Run the Streamlit Application

```bash
python -m streamlit run app.py
```

The application will open in your web browser.

## 📊 Project Features

- 🧍 Real-time human pose detection.
- 🪑 Recognition of six human activities.
- 📐 Joint-angle calculation.
- 🚶 Body movement analysis.
- 🤖 Random Forest classification.
- 📈 Model evaluation and performance analysis.
- 🎥 Continuous webcam-based activity recognition.
- 🩺 Posture monitoring.
- 🌐 Interactive Streamlit dashboard.

## 🔮 Future Improvements

- Improve real-time prediction stability.
- Enhance detection under different lighting conditions.
- Add activity duration tracking.
- Improve posture analysis and feedback.
- Support multiple-person activity recognition.
- Improve webcam processing performance.
- Deploy the application publicly.

## 👨‍💻 Author

**Machapathri Vamshi**

B.Tech Information Technology Graduate | Data Science & Machine Learning

## 🔗 Links

**LinkedIn:** https://www.linkedin.com/in/vamshi-machapathri/

**GitHub:** https://github.com/Vamshi-M-113

**Live Application:** Coming Soon

# Human Activity Recognition - Final Consistent Version

## Six supported activities
- Sitting
- Standing
- Walking
- Running
- Bending
- Squatting

## Important correction
The movement features returned by `feature_extraction.py` are already normalized by torso height. `train_model.py` uses these values directly and does **not** divide them by torso height a second time. Training and live detection therefore use the same feature scale.

## Run the project

Open a terminal in this folder and activate your existing virtual environment. Install requirements if needed:

```bash
pip install -r requirements.txt
```

Train the model using the included dataset:

```bash
python train_model.py
```

Then start webcam recognition:

```bash
python activity_detection.py
```

Press `Q` to stop.

To open the Streamlit dashboard:

```bash
streamlit run app.py
```

For continuous walking/running recognition, use `activity_detection.py`. The Streamlit camera snapshot is a single image and cannot measure motion over time.

## Lighting and camera distance
The detector applies mild brightness/contrast enhancement to dark frames. Joint angles and torso-normalized movement reduce sensitivity to camera distance. Keep the person and the relevant body joints visible. No pose-estimation system can guarantee correct recognition in complete darkness, severe blur, occlusion, or when the body is outside the frame.

## Evaluation note
The reported test accuracy is from a stratified random split of the supplied frame-level dataset. Nearby frames from the same recording can be similar, so this result is not a guarantee of performance on a completely new person, camera, room, or lighting condition. For a stronger real-world evaluation, collect separate recordings for train and test.

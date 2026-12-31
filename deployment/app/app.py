
import os
import tempfile
import subprocess

import cv2
import streamlit as st
import torch

from ultralytics import YOLO
from src.tracking.sort import Sort
from deep_sort_realtime.deepsort_tracker import DeepSort


st.set_page_config(
    page_title="MOT17 Object Tracking",
    page_icon="🎯",
    layout="wide"
)

st.title("MOT17 Multi-Object Tracking")
st.write("Week 4 Internship Project")


@st.cache_resource
def load_model():
    model_path = os.path.abspath(
        os.path.join(os.getcwd(), "models", "yolov8n_mot17_best.pt")
    )

    if not os.path.exists(model_path):
        model_path = os.path.abspath(
            os.path.join(
                os.path.dirname(__file__),
                "..",
                "..",
                "models",
                "yolov8n_mot17_best.pt"
            )
        )

    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Fine-tuned model not found: {model_path}"
        )

    return YOLO(model_path)


def create_tracker(tracker_choice):
    if tracker_choice == "SORT":
        return Sort()

    # Compatibility for PyTorch 2.6+
    original_torch_load = torch.load

    def compatible_torch_load(*args, **kwargs):
        kwargs["weights_only"] = False
        return original_torch_load(*args, **kwargs)

    torch.load = compatible_torch_load

    try:
        tracker = DeepSort(
            max_age=30,
            n_init=2,
            max_iou_distance=0.7,
            max_cosine_distance=0.3,
            embedder="mobilenet",
            half=False,
            bgr=True
        )
    finally:
        torch.load = original_torch_load

    return tracker


def run_tracking(video_path, tracker_choice, confidence):
    model = load_model()
    tracker = create_tracker(tracker_choice)

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        raise RuntimeError("Could not open the uploaded video.")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 25.0

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    output_path = os.path.join(
        tempfile.gettempdir(),
        "mot17_tracked_output.mp4"
    )

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(
        output_path,
        fourcc,
        fps,
        (width, height)
    )

    if not writer.isOpened():
        cap.release()
        raise RuntimeError("Could not create the output video.")

    progress = st.progress(0)
    status = st.empty()

    frame_count = 0

    try:
        while True:
            ret, frame = cap.read()

            if not ret:
                break

            results = model.predict(
                frame,
                conf=confidence,
                classes=[0],
                verbose=False
            )

            detections = []

            for result in results:
                for box in result.boxes:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    score = float(box.conf[0])

                    detections.append([
                        float(x1),
                        float(y1),
                        float(x2),
                        float(y2),
                        score
                    ])

            if tracker_choice == "SORT":
                tracks = tracker.update(detections)

                for track in tracks:
                    x1, y1, x2, y2, track_id = track
                    x1, y1, x2, y2 = map(
                        int, [x1, y1, x2, y2]
                    )

                    cv2.rectangle(
                        frame,
                        (x1, y1),
                        (x2, y2),
                        (0, 255, 0),
                        2
                    )

                    cv2.putText(
                        frame,
                        f"ID: {int(track_id)}",
                        (x1, max(y1 - 10, 20)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 255, 0),
                        2
                    )

            else:
                deep_detections = []

                for detection in detections:
                    x1, y1, x2, y2, score = detection

                    deep_detections.append((
                        [x1, y1, x2 - x1, y2 - y1],
                        score,
                        "person"
                    ))

                tracks = tracker.update_tracks(
                    deep_detections,
                    frame=frame
                )

                for track in tracks:
                    if not track.is_confirmed():
                        continue

                    x1, y1, x2, y2 = map(
                        int, track.to_ltrb()
                    )

                    track_id = track.track_id

                    cv2.rectangle(
                        frame,
                        (x1, y1),
                        (x2, y2),
                        (255, 0, 0),
                        2
                    )

                    cv2.putText(
                        frame,
                        f"ID: {track_id}",
                        (x1, max(y1 - 10, 20)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (255, 0, 0),
                        2
                    )

            writer.write(frame)
            frame_count += 1

            if total_frames > 0:
                progress.progress(
                    min(frame_count / total_frames, 1.0)
                )

            status.text(
                f"Processing frame {frame_count} / {total_frames}"
            )

    finally:
        cap.release()
        writer.release()

    progress.progress(1.0)
    status.success("Tracking completed!")

    return output_path


# Sidebar settings
st.sidebar.header("Tracking Settings")

tracker_choice = st.sidebar.selectbox(
    "Select Tracking Algorithm",
    ["SORT", "DeepSORT"]
)

confidence = st.sidebar.slider(
    "Detection Confidence",
    min_value=0.1,
    max_value=0.9,
    value=0.35,
    step=0.05
)

# Video upload
uploaded_file = st.file_uploader(
    "Upload a video",
    type=["mp4", "avi", "mov", "mkv"]
)

if uploaded_file is not None:
    st.subheader("Original Video")
    st.video(uploaded_file)

    if st.button("Start Object Tracking"):
        input_path = None
        output_path = None
        browser_video = None

        try:
            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=".mp4"
            ) as temp_file:
                temp_file.write(uploaded_file.read())
                input_path = temp_file.name

            with st.spinner("Running object tracking..."):
                output_path = run_tracking(
                    input_path,
                    tracker_choice,
                    confidence
                )

            # Convert MP4V output to browser-compatible H.264
            browser_video = output_path.replace(
                ".mp4",
                "_h264.mp4"
            )

            subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-i", output_path,
                    "-vcodec", "libx264",
                    "-pix_fmt", "yuv420p",
                    "-movflags", "+faststart",
                    "-an",
                    browser_video
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL
            )

            st.subheader("Tracked Output Video")
            st.video(browser_video)

            with open(browser_video, "rb") as video_file:
                st.download_button(
                    label="Download Tracked Video",
                    data=video_file,
                    file_name=f"{tracker_choice}_tracked_output.mp4",
                    mime="video/mp4"
                )

        except Exception as error:
            st.error(f"Tracking failed: {error}")

        finally:
            if input_path and os.path.exists(input_path):
                os.remove(input_path)

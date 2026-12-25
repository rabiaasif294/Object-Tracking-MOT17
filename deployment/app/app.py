
import torch
import cv2
import streamlit as st
import tempfile
import os

from ultralytics import YOLO
from src.tracking.sort import Sort
from deep_sort_realtime.deepsort_tracker import DeepSort


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="MOT17 Object Tracking",
    page_icon="🎯",
    layout="wide"
)

st.title("MOT17 Multi-Object Tracking")
st.write("Week 4 Internship Project")


# --------------------------------------------------
# LOAD YOLO MODEL
# --------------------------------------------------

@st.cache_resource
def load_model():
    return YOLO("yolov8n.pt")


model = load_model()

st.success("YOLOv8n pedestrian detector loaded successfully.")


# --------------------------------------------------
# USER INPUTS
# --------------------------------------------------

algorithm = st.selectbox(
    "Select Tracking Algorithm",
    ["SORT", "DeepSORT"]
)

confidence = st.slider(
    "Detection Confidence",
    min_value=0.10,
    max_value=0.90,
    value=0.35,
    step=0.05
)

uploaded_video = st.file_uploader(
    "Upload a video",
    type=["mp4", "avi", "mov"]
)


# --------------------------------------------------
# VIDEO PROCESSING
# --------------------------------------------------

if uploaded_video:

    input_path = None
    output_path = None
    cap = None
    writer = None

    try:

        # Save uploaded video temporarily
        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=".mp4"
        ) as temp:

            temp.write(uploaded_video.read())
            input_path = temp.name

        cap = cv2.VideoCapture(input_path)

        if not cap.isOpened():
            st.error("Could not open the uploaded video.")
            st.stop()

        # Read video properties
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if fps <= 0:
            fps = 25.0

        # Create output video
        output = tempfile.NamedTemporaryFile(
            delete=False,
            suffix=".mp4"
        )

        output_path = output.name
        output.close()

        writer = cv2.VideoWriter(
            output_path,
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width, height)
        )

        if not writer.isOpened():
            raise RuntimeError("Could not create output video.")

        # --------------------------------------------------
        # INITIALIZE TRACKER
        # --------------------------------------------------

        if algorithm == "SORT":

            tracker = Sort(
                max_age=30,
                min_hits=3,
                iou_threshold=0.3
            )

        else:

            # Compatibility for trusted legacy MobileNet weights
            original_torch_load = torch.load

            try:

                def trusted_checkpoint_load(*args, **kwargs):
                    kwargs.setdefault("weights_only", False)
                    return original_torch_load(*args, **kwargs)

                torch.load = trusted_checkpoint_load

                tracker = DeepSort(
                    max_age=30,
                    n_init=3,
                    max_cosine_distance=0.3,
                    embedder="mobilenet",
                    half=False,
                    bgr=True
                )

            finally:
                torch.load = original_torch_load

        # --------------------------------------------------
        # PROCESS FRAMES
        # --------------------------------------------------

        progress = st.progress(0)
        status = st.empty()
        preview = st.empty()

        frame_count = 0
        unique_ids = set()

        while cap.isOpened():

            ret, frame = cap.read()

            if not ret:
                break

            # YOLO person detection
            predictions = model.predict(
                frame,
                classes=[0],
                conf=confidence,
                imgsz=640,
                verbose=False
            )

            detections = []

            for box in predictions[0].boxes:

                x1, y1, x2, y2 = (
                    box.xyxy[0].cpu().numpy()
                )

                score = float(box.conf[0].cpu())

                if algorithm == "SORT":

                    detections.append(
                        [x1, y1, x2, y2, score]
                    )

                else:

                    detections.append(
                        (
                            [x1, y1, x2 - x1, y2 - y1],
                            score,
                            "person"
                        )
                    )

            # --------------------------------------------------
            # SORT TRACKING
            # --------------------------------------------------

            if algorithm == "SORT":

                tracked = tracker.update(detections)

                for item in tracked:

                    x1, y1, x2, y2, track_id = (
                        item.astype(int)
                    )

                    unique_ids.add(track_id)

                    cv2.rectangle(
                        frame,
                        (x1, y1),
                        (x2, y2),
                        (0, 255, 0),
                        2
                    )

                    cv2.putText(
                        frame,
                        f"Person ID: {track_id}",
                        (x1, max(20, y1 - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 255, 0),
                        2
                    )

            # --------------------------------------------------
            # DEEPSORT TRACKING
            # --------------------------------------------------

            else:

                tracked = tracker.update_tracks(
                    detections,
                    frame=frame
                )

                for track in tracked:

                    if not track.is_confirmed():
                        continue

                    track_id = int(track.track_id)

                    x1, y1, x2, y2 = map(
                        int,
                        track.to_ltrb()
                    )

                    unique_ids.add(track_id)

                    cv2.rectangle(
                        frame,
                        (x1, y1),
                        (x2, y2),
                        (255, 0, 0),
                        2
                    )

                    cv2.putText(
                        frame,
                        f"Person ID: {track_id}",
                        (x1, max(20, y1 - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (255, 0, 0),
                        2
                    )

            # Save processed frame
            writer.write(frame)

            frame_count += 1

            # Update progress and preview
            if frame_count % 10 == 0:

                progress.progress(
                    min(
                        frame_count / max(total_frames, 1),
                        1.0
                    )
                )

                status.write(
                    f"Processed {frame_count}/{total_frames} frames"
                )

                preview.image(
                    cv2.cvtColor(
                        frame,
                        cv2.COLOR_BGR2RGB
                    ),
                    channels="RGB"
                )

        # --------------------------------------------------
        # FINISH PROCESSING
        # --------------------------------------------------

        cap.release()
        cap = None

        writer.release()
        writer = None

        progress.progress(1.0)
        status.success("Video processing completed!")

        # --------------------------------------------------
        # DISPLAY RESULTS
        # --------------------------------------------------

        st.subheader(f"{algorithm} Tracking Results")

        st.write("Frames processed:", frame_count)
        st.write("Unique tracking IDs:", len(unique_ids))

        st.video(output_path)

        filename = f"{algorithm}_output.mp4"

        with open(output_path, "rb") as f:

            st.download_button(
                "Download Tracked Video",
                data=f.read(),
                file_name=filename,
                mime="video/mp4"
            )

    except Exception as e:

        st.error(f"Processing failed: {e}")

    finally:

        if cap is not None:
            cap.release()

        if writer is not None:
            writer.release()

        if input_path and os.path.exists(input_path):
            os.remove(input_path)

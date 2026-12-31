
import argparse
import csv
import time
from pathlib import Path

import cv2
from deep_sort_realtime.deepsort_tracker import DeepSort
from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(
        description="Run YOLO pedestrian detection with DeepSORT."
    )
    parser.add_argument("--source", required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--output", default="results/tracking/deepsort")
    parser.add_argument("--confidence", type=float, default=0.35)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="0")
    args = parser.parse_args()

    source = Path(args.source)
    weights = Path(args.weights)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not source.exists():
        raise FileNotFoundError(f"Video not found: {source}")
    if not weights.exists():
        raise FileNotFoundError(f"Model weights not found: {weights}")

    model = YOLO(str(weights))
    tracker = DeepSort(
        max_age=30,
        n_init=3,
        max_cosine_distance=0.3,
        embedder="mobilenet",
        half=False,
        bgr=True
    )

    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {source}")

    fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))

    output_video = output_dir / f"{source.stem}_deepsort.mp4"
    writer = cv2.VideoWriter(
        str(output_video),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height)
    )

    metrics_file = output_dir / "runtime.csv"
    frame_count = 0
    total_time = 0.0

    with metrics_file.open("w", newline="") as file:
        csv_writer = csv.writer(file)
        csv_writer.writerow(
            ["frame", "pipeline_time_ms", "detections", "tracks"]
        )

        while True:
            success, frame = capture.read()
            if not success:
                break

            start = time.perf_counter()

            results = model.predict(
                frame,
                classes=[0],
                conf=args.confidence,
                imgsz=args.imgsz,
                device=args.device,
                verbose=False
            )

            detections = []
            for box in results[0].boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().tolist()
                score = float(box.conf[0].cpu())
                detections.append(
                    ([x1, y1, x2 - x1, y2 - y1], score, "person")
                )

            tracks = tracker.update_tracks(
                detections, frame=frame
            )

            for track in tracks:
                if not track.is_confirmed():
                    continue

                x1, y1, x2, y2 = map(
                    int, track.to_ltrb()
                )
                track_id = track.track_id

                cv2.rectangle(
                    frame, (x1, y1), (x2, y2),
                    (0, 255, 0), 2
                )
                cv2.putText(
                    frame, f"ID: {track_id}",
                    (x1, max(20, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (0, 255, 0), 2
                )

            elapsed_ms = (time.perf_counter() - start) * 1000
            total_time += elapsed_ms
            frame_count += 1

            csv_writer.writerow(
                [frame_count, round(elapsed_ms, 3),
                 len(detections), len(tracks)]
            )

            writer.write(frame)

            if frame_count % 100 == 0:
                print(f"Processed {frame_count} frames")

    capture.release()
    writer.release()

    average_ms = total_time / frame_count if frame_count else 0
    average_fps = 1000 / average_ms if average_ms else 0

    print("\nDeepSORT processing complete.")
    print(f"Frames: {frame_count}")
    print(f"Average pipeline latency: {average_ms:.3f} ms")
    print(f"Average pipeline FPS: {average_fps:.3f}")
    print(f"Output video: {output_video}")
    print(f"Runtime CSV: {metrics_file}")


if __name__ == "__main__":
    main()

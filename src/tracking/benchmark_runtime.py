
import argparse
import csv
import time
from pathlib import Path

import cv2
from ultralytics import YOLO

from src.tracking.sort import Sort


def main():
    parser = argparse.ArgumentParser(
        description="Benchmark YOLO + SORT pipeline runtime."
    )
    parser.add_argument("--source", required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument(
        "--output", default="results/tracking/sort_benchmark"
    )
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
        raise FileNotFoundError(f"Weights not found: {weights}")

    model = YOLO(str(weights))
    tracker = Sort(
        max_age=30,
        min_hits=3,
        iou_threshold=0.3
    )

    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {source}")

    times = []
    frame_number = 0

    csv_path = output_dir / "runtime.csv"

    with csv_path.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            ["frame", "pipeline_time_ms", "detections", "tracks"]
        )

        while True:
            success, frame = capture.read()
            if not success:
                break

            start = time.perf_counter()

            result = model.predict(
                frame,
                classes=[0],
                conf=args.confidence,
                imgsz=args.imgsz,
                device=args.device,
                verbose=False
            )[0]

            detections = []

            for box in result.boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                score = float(box.conf[0].cpu())
                detections.append([x1, y1, x2, y2, score])

            import numpy as np
            tracks = tracker.update(np.array(detections, dtype=float).reshape(-1, 5))

            elapsed_ms = (time.perf_counter() - start) * 1000
            times.append(elapsed_ms)
            frame_number += 1

            writer.writerow(
                [frame_number, round(elapsed_ms, 3),
                 len(detections), len(tracks)]
            )

            if frame_number % 100 == 0:
                print(f"Processed {frame_number} frames")

    capture.release()

    if times:
        average = sum(times) / len(times)
        ordered = sorted(times)
        p95 = ordered[int(0.95 * (len(ordered) - 1))]
        fps = 1000 / average

        print("\nYOLO + SORT runtime benchmark")
        print(f"Frames: {len(times)}")
        print(f"Average latency: {average:.3f} ms")
        print(f"95th percentile: {p95:.3f} ms")
        print(f"FPS: {fps:.3f}")
        print(f"CSV: {csv_path}")
    else:
        print("No frames were processed.")


if __name__ == "__main__":
    main()

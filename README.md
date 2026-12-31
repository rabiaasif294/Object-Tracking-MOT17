# Object-Tracking-MOT17
### Pedestrian Detection, Multi-Object Tracking and Docker Deployment

A computer vision project implementing pedestrian detection, multi-object tracking, algorithm comparison, model optimization, and Docker-based deployment using the MOT17 dataset.

## 1. Project Overview

The project implements a pedestrian detection and tracking pipeline using:

- YOLOv8n for pedestrian detection.
- SORT and DeepSORT for multi-object tracking.
- TrackEval for tracking evaluation.
- ONNX Runtime for optimized model inference.
- Streamlit for the interactive demo.
- Docker for containerized deployment.

The objective is to detect pedestrians, assign persistent tracking IDs, compare tracking algorithms, evaluate generalization, and deploy the application.

## 2. Dataset

**Dataset:** MOT17  
**Source:** [MOT17 Dataset](https://motchallenge.net/data/MOT17/)  
**Detector variant:** FRCNN

### Sequence Split

| Split | Sequences |
|---|---|
| Training | 02, 04, 05, 09, 10 |
| Validation | 11 |
| Held-out testing | 13 |

### Dataset Statistics

| Split | Images | Bounding Boxes |
|---|---:|---:|
| Training | 3,666 | 91,217 |
| Validation | 900 | 9,436 |
| Testing | 750 | 11,642 |
| **Total** | **5,316** | **112,295** |

The dataset was converted into YOLO format with pedestrian as the target class.

**Testing note:** Sequence 13 is an internal held-out sequence from the MOT17 training data. It is not the official MOTChallenge test set.

## 3. Object Detection

### Model Configuration

- Architecture: YOLOv8n
- Framework: Ultralytics
- Task: Pedestrian detection
- Number of classes: 1
- Training environment: Kaggle GPU (Tesla T4)

Training used early stopping after 21 epochs. The best checkpoint was obtained at epoch 6.

Model checkpoint:

`models/yolov8n_mot17_best.pt`

### Validation Results — Sequence 11

| Metric | Score |
|---|---:|
| Precision | 0.9224 |
| Recall | 0.6423 |
| mAP@50 | 0.7341 |
| mAP@50–95 | 0.5264 |

### Held-out Test Results — Sequence 13

| Metric | Score |
|---|---:|
| Precision | 0.5789 |
| Recall | 0.2780 |
| mAP@50 | 0.3157 |
| mAP@50–95 | 0.1407 |

The held-out results show a substantial performance decrease compared with validation. This indicates that the detector has difficulty generalizing to the unseen sequence.

Evaluation plots, prediction images, and ground-truth comparisons are stored in:

`results/detection_sequence13/sequence13_test/`

## 4. Multi-Object Tracking

Two tracking algorithms were implemented.

### SORT

SORT uses:
- Kalman filtering for motion prediction.
- Hungarian algorithm for detection-to-track association.
- Intersection over Union (IoU) for matching.

### DeepSORT

DeepSORT extends SORT using appearance-based feature embeddings.

It uses:
- Kalman filtering.
- Appearance feature extraction.
- Matching cascade.
- Track confirmation and lifecycle management.

## 5. Tracking Evaluation

Tracking performance was evaluated using TrackEval.

### SORT vs DeepSORT

| Metric | SORT | DeepSORT |
|---|---:|---:|
| HOTA | 42.734 | 40.416 |
| MOTA | 43.179 | 42.800 |
| IDF1 | 48.250 | 45.572 |
| ID Switches | 616 | 588 |
| Runtime (ms/frame) | 1.919 | 177.227 |
| FPS | 521.127 | 5.642 |

### Results Analysis

- SORT achieved higher HOTA, MOTA, and IDF1.
- DeepSORT produced fewer ID switches.
- SORT was significantly faster.
- Appearance feature extraction increased DeepSORT's computational cost.

SORT provided the best overall balance of tracking accuracy and speed in these experiments.

The reported tracker runtimes are tracker-level measurements, not complete video-pipeline FPS.

## 6. ONNX Model Export and Benchmarking

The fine-tuned YOLOv8n model was exported to ONNX format.

### Export Configuration

| Property | Value |
|---|---|
| Input shape | 1 × 3 × 640 × 640 |
| Output shape | 1 × 5 × 8400 |
| ONNX opset | 12 |
| ONNX Runtime | 1.32.0 |
| ONNX model size | Approximately 12.2 MB |

### PyTorch vs ONNX CPU Benchmark

Both models were benchmarked inside Docker using the same 640 × 640 input, 20 warm-up iterations, and 100 measured iterations.

| Metric | PyTorch | ONNX |
|---|---:|---:|
| Average latency | 137.873 ms | 80.290 ms |
| Median latency | 114.239 ms | 64.528 ms |
| P95 latency | 213.154 ms | 230.940 ms |
| FPS | 7.25 | 12.45 |
| CPU usage | 396.9% | 399.9% |
| Process RAM | 356.98 MB | 407.09 MB |

**Benchmark observations:**

- ONNX achieved approximately 1.72× higher average inference throughput.
- Average latency decreased by approximately 41.8%.
- ONNX used approximately 50 MB more process RAM.
- ONNX had a higher P95 latency, indicating less consistent tail latency.

These results measure raw model inference on CPU using synthetic input. They do not represent complete video processing, including image preprocessing, NMS, tracking, and video encoding.

Benchmark evidence:

`results/onnx_benchmark/benchmark_results.txt`

### ONNX Consistency Check

PyTorch and ONNX raw predictions were compared using identical input.

| Check | Result |
|---|---|
| PyTorch output shape | (1, 5, 8400) |
| ONNX output shape | (1, 5, 8400) |
| Maximum absolute difference | 0.0007324219 |
| Mean absolute difference | 0.000012015226 |
| Numerical comparison | Passed |

The outputs were numerically close within the specified tolerance.

Evidence:

`results/onnx_benchmark/consistency_results.txt`

## 7. Failure Analysis

Held-out sequence 13 revealed a substantial performance gap compared with validation sequence 11.

Observed failure patterns include:

- Missed small and distant pedestrians.
- Difficulties separating pedestrians in crowded scenes.
- Missed detections under partial occlusion.
- Low-confidence detections.

### Potential Improvements

- Include more diverse training scenes.
- Improve representation of small pedestrians.
- Increase training data diversity for crowded scenes.
- Experiment with augmentation and training configurations.
- Evaluate different detection confidence thresholds.

The failure analysis is documented in:

`results/detection_sequence13/failure_analysis.txt`

These are observed patterns and potential explanations; their individual causal contributions have not been experimentally isolated.

## 8. Docker Deployment

The application is deployed using Docker and Streamlit.

### Features

- Upload video files.
- Select SORT or DeepSORT.
- Adjust detection confidence.
- Run pedestrian detection and tracking.
- Display bounding boxes and tracking IDs.
- Preview tracked video in the browser.
- Download processed video.

The output video is converted to H.264 for browser-compatible playback.

### Requirements

- Docker Desktop
- Fine-tuned YOLOv8n checkpoint
- Internet connection for initial image build and dependency installation

### Run Locally

Clone the repository:

```bash
git clone https://github.com/rabiaasif294/Object-Tracking-MOT17.git
cd Object-Tracking-MOT17
```

Place the trained checkpoint at:

`models/yolov8n_mot17_best.pt`

Build the Docker image:

```bash
docker build -f deployment/docker/Dockerfile -t mot17-tracking .
```

Run the container:

```bash
docker run -d --name mot17-container -p 8501:8501 mot17-tracking
```

Open:

http://localhost:8501

Stop the container:

```bash
docker stop mot17-container
```

Remove the container:

```bash
docker rm mot17-container
```

## 9. Project Structure

```text
Object-Tracking-MOT17/
├── deployment/
│   ├── app/
│   │   └── app.py
│   ├── docker/
│   │   └── Dockerfile
│   └── requirements.txt
├── models/
│   └── yolov8n_mot17_best.pt
├── src/
│   ├── data_preparation/
│   │   ├── prepare_mot17.py
│   │   └── prepare_test_sequence.py
│   ├── evaluation/
│   │   └── benchmark_onnx.py
│   └── tracking/
│       └── sort.py
├── results/
│   ├── detection_sequence13/
│   └── onnx_benchmark/
├── .dockerignore
├── .gitignore
└── README.md
```

Large model weights and generated datasets are not included in the Git repository.

## 10. Technologies Used

- Python
- PyTorch
- Ultralytics YOLOv8
- ONNX
- ONNX Runtime
- OpenCV
- NumPy
- SciPy
- FilterPy
- DeepSORT
- TrackEval
- Streamlit
- Docker
- Kaggle

## 11. Project Status

Completed work:

- [x] MOT17 dataset preparation and sequence splitting.
- [x] YOLOv8n pedestrian detector training.
- [x] Validation evaluation.
- [x] Held-out sequence 13 evaluation.
- [x] SORT and DeepSORT implementation.
- [x] TrackEval tracking evaluation.
- [x] Runtime comparison of tracking algorithms.
- [x] Docker and Streamlit deployment.
- [x] Browser-compatible tracked video output.
- [x] ONNX model export.
- [x] PyTorch vs ONNX CPU benchmarking.
- [x] ONNX numerical consistency check.
- [x] Held-out detection failure analysis.

## 12. Repository

GitHub: https://github.com/rabiaasif294/Object-Tracking-MOT17

Branch: `week4-tracking-development`

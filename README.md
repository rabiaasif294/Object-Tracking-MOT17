
# Object-Tracking-MOT17
### Computer Vision: Pedestrian Detection, Multi-Object Tracking and Deployment

A computer vision project focused on pedestrian detection, multi-object tracking, algorithm comparison, and Docker-based deployment using the MOT17 dataset.

## 1. Project Overview

This project implements a complete pedestrian detection and tracking pipeline using:

- YOLOv8n for pedestrian detection.
- SORT (Simple Online and Realtime Tracking).
- DeepSORT (Deep Simple Online and Realtime Tracking).
- TrackEval for tracking performance evaluation.
- Streamlit for the interactive demo.
- Docker for containerized deployment.

The objective is to detect pedestrians in video sequences, assign persistent IDs, compare tracking algorithms, and deploy the application.

## 2. Dataset

**Dataset:** MOT17

**Source:** [MOT17 Dataset](https://motchallenge.net/data/MOT17/)

The project uses the FRCNN detector variant.

### Sequence Split

| Split | Sequences |
|---|---|
| Training | 02, 04, 05, 09, 10 |
| Validation | 11 |
| Testing | 13 |

### Dataset Statistics

| Split | Images | Bounding Boxes |
|---|---:|---:|
| Training | 3,666 | 91,217 |
| Validation | 900 | 9,436 |
| Testing | 750 | 11,642 |
| **Total** | **5,316** | **112,295** |

The dataset was converted into YOLO format, with pedestrian as the target class.

## 3. Object Detection

### Model

- Architecture: YOLOv8n
- Framework: Ultralytics
- Task: Pedestrian detection
- Number of classes: 1
- Class: Person
- Training environment: Kaggle GPU (Tesla T4)

The fine-tuned model checkpoint is:

`models/yolov8n_mot17_best.pt`

Training completed with early stopping after 21 epochs, with the best checkpoint obtained at epoch 6.

### Detection Results

The following results are from the validation split (sequence 11).

| Metric | Score |
|---|---:|
| Precision | 0.9224 |
| Recall | 0.6423 |
| mAP@50 | 0.7341 |
| mAP@50–95 | 0.5264 |

**Note:** These are validation results, not held-out test results. Test-set detection metrics will be added after the final evaluation on sequence 13.

### Obtaining the Trained Model

The trained weights are not included in the Git repository because model files are large.

To run the application:

1. Obtain the trained `yolov8n_mot17_best.pt` checkpoint from the project's Kaggle training output.
2. Place the file inside the `models/` directory.
3. Confirm that the filename is exactly `yolov8n_mot17_best.pt`.

Expected location:

`models/yolov8n_mot17_best.pt`

The application loads this fine-tuned checkpoint rather than the original pretrained YOLOv8n model.

## 4. Multi-Object Tracking

Two tracking algorithms were implemented and evaluated.

### SORT

SORT uses:
- Kalman filtering for motion prediction.
- Hungarian algorithm for detection-to-track association.
- Intersection over Union (IoU) for matching.

### DeepSORT

DeepSORT extends SORT with appearance-based feature embeddings to improve object association.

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

- SORT achieved higher HOTA, MOTA, and IDF1 scores.
- DeepSORT produced fewer ID switches.
- SORT was significantly faster than DeepSORT.
- DeepSORT's appearance feature extraction increases computational cost.
- In these experiments, the additional appearance information did not produce better overall tracking metrics.

SORT provided the best overall balance of tracking accuracy and processing speed in the evaluated setup.

## 6. Docker Deployment

The application is deployed using Docker and Streamlit.

### Features

- Upload video files.
- Select SORT or DeepSORT.
- Adjust detection confidence.
- Run pedestrian detection and tracking.
- Display tracking IDs and bounding boxes.
- Preview the tracked video in the browser.
- Download the processed video.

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

Make sure the trained checkpoint is available at:

`models/yolov8n_mot17_best.pt`

Build the Docker image:

```bash
docker build -f deployment/docker/Dockerfile -t mot17-tracking .
```

Run the container:

```bash
docker run -d --name mot17-container -p 8501:8501 mot17-tracking
```

Open the application:

http://localhost:8501

To stop the container:

```bash
docker stop mot17-container
```

To remove it:

```bash
docker rm mot17-container
```

## 7. Project Structure

```text
Object-Tracking-MOT17/
│
├── deployment/
│   ├── app/
│   │   └── app.py
│   ├── docker/
│   │   └── Dockerfile
│   └── requirements.txt
│
├── models/
│   └── yolov8n_mot17_best.pt
│
├── src/
│   ├── data_preparation/
│   └── tracking/
│       └── sort.py
│
├── results/
├── evaluation/
├── .dockerignore
└── README.md
```

The trained model checkpoint is kept locally and is not required to be committed to Git.

## 8. Weeks 3 and 4 Summary

### Week 3: Object Detection and Segmentation

A separate computer vision project covered object detection and semantic segmentation using the PASCAL VOC 2012 dataset.

| Task | Model | Result |
|---|---|---:|
| Object Detection | YOLOv8n | mAP@50: 0.697 |
| Image Segmentation | DeepLabV3-ResNet50 | Mean IoU: 0.6053 |
| Segmentation | DeepLabV3-ResNet50 | Pixel Accuracy: 0.9012 |
| Segmentation | DeepLabV3-ResNet50 | Foreground IoU: 0.5904 |

### Week 4: Multi-Object Tracking

This repository focuses on MOT17 pedestrian detection and tracking.

Completed work includes:
- MOT17 dataset preparation and sequence splitting.
- Fine-tuned YOLOv8n detector training.
- SORT and DeepSORT implementation.
- TrackEval evaluation.
- Runtime benchmarking.
- Docker and Streamlit deployment.
- Browser-compatible tracked video output.

## 9. Remaining Work

The following items are still planned for completion:

- [ ] Evaluate detector precision, recall, and mAP on held-out test sequence 13.
- [ ] Export the fine-tuned YOLOv8n model to ONNX.
- [ ] Benchmark PyTorch and ONNX inference inside Docker.
- [ ] Compare full-pipeline latency, FPS, CPU usage, and RAM usage.
- [ ] Document representative ID switches, occlusions, and crowded-scene failures.
- [ ] Add visual examples and detailed failure analysis.

## 10. Technologies Used

- Python
- PyTorch
- Ultralytics YOLOv8
- OpenCV
- NumPy
- SciPy
- FilterPy
- DeepSORT
- TrackEval
- Streamlit
- Docker
- Kaggle

## 11. Repository

GitHub: https://github.com/rabiaasif294/Object-Tracking-MOT17

Branch: `week4-tracking-development`

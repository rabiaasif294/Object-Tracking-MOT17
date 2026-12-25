# Week 4 - MOT17 Object Tracking

## Completed Work
- MOT17 dataset preparation and sequence-wise splitting.
- YOLOv8n pedestrian detector training and evaluation.
- SORT implementation using Kalman Filter and Hungarian matching.
- DeepSORT implementation using MobileNet Re-identification.
- TrackEval evaluation using HOTA, MOTA and IDF1.
- Runtime benchmarking of SORT and DeepSORT.
- Streamlit application interface.
- Docker configuration and dependencies.

## Combined Tracking Results

| Metric | SORT | DeepSORT |
|---|---:|---:|
| HOTA | 42.734 | 40.416 |
| MOTA | 43.179 | 42.800 |
| IDF1 | 48.250 | 45.572 |
| ID Switches | 616 | 588 |

## Runtime Benchmark

| Metric | SORT | DeepSORT |
|---|---:|---:|
| Average latency (ms) | 1.919 | 177.227 |
| FPS | 521.127 | 5.642 |

Benchmark scope: tracker update only. DeepSORT includes MobileNet
appearance feature extraction. These are not full-pipeline FPS values.

## Deployment Status
- Streamlit interface supports video upload and preview.
- Automatic detection and tracking integration is pending.
- YOLOv8n checkpoint is not currently available.
- ONNX export and Docker testing remain pending.

## Evaluation Limitation
TrackEval results use validation sequence 11 and internal held-out
sequence 13 across DPM, FRCNN and SDP variants. These are not
official MOT17 benchmark test results.

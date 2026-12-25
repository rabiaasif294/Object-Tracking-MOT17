# MOT17 Tracking Deployment

## Current Status
- Streamlit interface created.
- SORT implementation available.
- DeepSORT implementation available.
- Dockerfile prepared.
- YOLO detector integration pending because model weights are unavailable.

## Build Docker Image

    docker build -f deployment/docker/Dockerfile -t mot17-tracking .

## Run Container

    docker run -p 8501:8501 mot17-tracking

Open http://localhost:8501 in your browser.

## Current Application
The interface supports video upload and preview.
Automatic pedestrian detection and tracking are not yet integrated.

## Pending
- Recover trained YOLOv8n checkpoint.
- Integrate detection and tracking into the interface.
- Export detector to ONNX.
- Benchmark the complete Docker pipeline.

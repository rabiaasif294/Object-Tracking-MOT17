
import argparse
from pathlib import Path

from ultralytics import YOLO


def main():
    parser = argparse.ArgumentParser(
        description="Train and evaluate YOLOv8n on MOT17."
    )

    parser.add_argument(
        "--data",
        default="data/MOT17_YOLO_FRCNN/data.yaml"
    )
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="0")
    parser.add_argument(
        "--project",
        default="results/mot17_yolov8n"
    )
    parser.add_argument("--name", default="frcnn_training")
    parser.add_argument("--workers", type=int, default=4)

    args = parser.parse_args()

    data_file = Path(args.data)

    if not data_file.exists():
        raise FileNotFoundError(
            f"Dataset configuration not found: {data_file}"
        )

    print("Loading pretrained YOLOv8n model...")
    model = YOLO("yolov8n.pt")

    print("\nStarting YOLOv8n training...")

    model.train(
        data=str(data_file),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=args.project,
        name=args.name,
        workers=args.workers,
        patience=15,
        save=True,
        plots=True,
        seed=42,
        exist_ok=True
    )

    run_dir = Path(args.project) / args.name
    best_checkpoint = run_dir / "weights" / "best.pt"
    last_checkpoint = run_dir / "weights" / "last.pt"

    if not best_checkpoint.exists():
        raise FileNotFoundError(
            f"Best checkpoint was not created: {best_checkpoint}"
        )

    print("\nEvaluating best checkpoint on validation data...")

    best_model = YOLO(str(best_checkpoint))
    metrics = best_model.val(
        data=str(data_file),
        split="val",
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device
    )

    print("\nValidation metrics:")
    print(f"Precision:  {metrics.box.mp:.4f}")
    print(f"Recall:     {metrics.box.mr:.4f}")
    print(f"mAP50:      {metrics.box.map50:.4f}")
    print(f"mAP50-95:   {metrics.box.map:.4f}")

    print("\nTraining completed.")
    print(f"Best checkpoint: {best_checkpoint.resolve()}")
    print(f"Last checkpoint: {last_checkpoint.resolve()}")


if __name__ == "__main__":
    main()


import argparse
import shutil
from pathlib import Path

import yaml
from PIL import Image


SPLITS = {
    "train": ["02", "04", "05", "09", "10"],
    "val": ["11"],
    "test": ["13"],
}


def prepare_sequence(sequence_dir, split, output_dir):
    image_dir = sequence_dir / "img1"
    gt_file = sequence_dir / "gt" / "gt.txt"

    if not image_dir.exists() or not gt_file.exists():
        raise FileNotFoundError(f"Missing images or GT file: {sequence_dir}")

    annotations = {}

    with gt_file.open("r") as file:
        for line in file:
            values = line.strip().split(",")
            if len(values) < 8:
                continue

            frame = int(float(values[0]))
            x, y, w, h = map(float, values[2:6])
            confidence = float(values[6])
            category = int(float(values[7]))

            if confidence != 1 or category != 1:
                continue

            annotations.setdefault(frame, []).append((x, y, w, h))

    images_out = output_dir / "images" / split
    labels_out = output_dir / "labels" / split
    images_out.mkdir(parents=True, exist_ok=True)
    labels_out.mkdir(parents=True, exist_ok=True)

    image_count = 0
    box_count = 0

    for image_path in sorted(image_dir.glob("*")):
        if image_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue

        try:
            frame = int(image_path.stem)
        except ValueError:
            continue

        with Image.open(image_path) as image:
            width, height = image.size

        label_lines = []

        for x, y, w, h in annotations.get(frame, []):
            x1 = max(0, min(x, width))
            y1 = max(0, min(y, height))
            x2 = max(0, min(x + w, width))
            y2 = max(0, min(y + h, height))

            bw = x2 - x1
            bh = y2 - y1

            if bw <= 0 or bh <= 0:
                continue

            xc = ((x1 + x2) / 2) / width
            yc = ((y1 + y2) / 2) / height
            nw = bw / width
            nh = bh / height

            label_lines.append(
                f"0 {xc:.6f} {yc:.6f} {nw:.6f} {nh:.6f}"
            )

        filename = f"{image_path.parent.parent.name}_{image_path.stem}"

        shutil.copy2(image_path, images_out / f"{filename}{image_path.suffix.lower()}")

        (labels_out / f"{filename}.txt").write_text(
            "\n".join(label_lines)
        )

        image_count += 1
        box_count += len(label_lines)

    return image_count, box_count


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mot17-root", required=True)
    parser.add_argument(
        "--output-dir",
        default="data/MOT17_YOLO_FRCNN"
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    root = Path(args.mot17_root)
    output = Path(args.output_dir)

    if not root.exists():
        raise FileNotFoundError(f"MOT17 root not found: {root}")

    if output.exists():
        if not args.overwrite:
            raise FileExistsError(
                f"{output} already exists. Use --overwrite to replace it."
            )
        shutil.rmtree(output)

    total_images = 0
    total_boxes = 0

    for split, sequence_ids in SPLITS.items():
        for sequence_id in sequence_ids:
            sequence_dir = root / f"MOT17-{sequence_id}-FRCNN"

            images, boxes = prepare_sequence(
                sequence_dir, split, output
            )

            total_images += images
            total_boxes += boxes

            print(
                f"{split}: MOT17-{sequence_id}-FRCNN "
                f"-> {images} images, {boxes} boxes"
            )

    yaml_data = {
        "path": str(output.resolve()).replace("\\", "/"),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": 1,
        "names": ["pedestrian"],
    }

    with (output / "data.yaml").open("w") as file:
        yaml.safe_dump(yaml_data, file, sort_keys=False)

    print("\nDataset preparation complete.")
    print(f"Total images: {total_images}")
    print(f"Total boxes: {total_boxes}")
    print(f"Dataset configuration: {output / 'data.yaml'}")


if __name__ == "__main__":
    main()

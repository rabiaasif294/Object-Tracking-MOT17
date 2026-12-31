
from pathlib import Path
import shutil
import yaml

from src.data_preparation.prepare_mot17 import prepare_sequence


SOURCE = Path(
    r"C:\Users\Rabia\Desktop\archive (2)\MOT17\train\MOT17-13-FRCNN"
)

OUTPUT = Path("data/MOT17_YOLO_TEST")

# Validate source files
if not (SOURCE / "img1").exists():
    raise FileNotFoundError(f"Image directory missing: {SOURCE / 'img1'}")

if not (SOURCE / "gt" / "gt.txt").exists():
    raise FileNotFoundError(f"Ground truth missing: {SOURCE / 'gt' / 'gt.txt'}")

# Recreate test-only output directory
if OUTPUT.exists():
    shutil.rmtree(OUTPUT)

OUTPUT.mkdir(parents=True)

# Prepare only sequence 13
image_count, box_count = prepare_sequence(
    sequence_dir=SOURCE,
    split="test",
    output_dir=OUTPUT,
)

# Create test-only YAML configuration
yaml_data = {
    "path": str(OUTPUT.resolve()).replace("\\", "/"),
    "train": "images/test",
    "val": "images/test",
    "test": "images/test",
    "nc": 1,
    "names": ["pedestrian"],
}

with (OUTPUT / "data.yaml").open("w") as file:
    yaml.safe_dump(yaml_data, file, sort_keys=False)

print("\nSequence 13 preparation complete.")
print(f"Images: {image_count}")
print(f"Ground-truth boxes: {box_count}")
print(f"Dataset configuration: {OUTPUT / 'data.yaml'}")

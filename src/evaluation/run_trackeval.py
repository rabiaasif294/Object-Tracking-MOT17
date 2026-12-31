
import argparse
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate MOT tracking results using TrackEval."
    )

    parser.add_argument("--trackeval-dir", required=True)
    parser.add_argument("--gt-folder", required=True)
    parser.add_argument("--trackers-folder", required=True)
    parser.add_argument("--tracker-name", required=True)
    parser.add_argument("--benchmark", default="MOT17")
    parser.add_argument("--split", default="train")
    parser.add_argument("--sequences", nargs="+", required=True)

    args = parser.parse_args()

    trackeval_dir = Path(args.trackeval_dir).resolve()
    gt_folder = Path(args.gt_folder).resolve()
    trackers_folder = Path(args.trackers_folder).resolve()

    evaluator_script = (
        trackeval_dir / "scripts" / "run_mot_challenge.py"
    )

    if not evaluator_script.exists():
        raise FileNotFoundError(
            f"TrackEval runner not found: {evaluator_script}"
        )

    if not gt_folder.exists():
        raise FileNotFoundError(f"GT folder not found: {gt_folder}")

    if not trackers_folder.exists():
        raise FileNotFoundError(
            f"Trackers folder not found: {trackers_folder}"
        )

    command = [
        sys.executable,
        str(evaluator_script),
        "--BENCHMARK", args.benchmark,
        "--SPLIT_TO_EVAL", args.split,
        "--TRACKERS_TO_EVAL", args.tracker_name,
        "--GT_FOLDER", str(gt_folder),
        "--TRACKERS_FOLDER", str(trackers_folder),
        "--METRICS", "HOTA", "CLEAR", "Identity",
        "--SEQ_INFO", *args.sequences,
    ]

    print("TrackEval command:")
    print(" ".join(command))

    subprocess.run(
        command,
        cwd=str(trackeval_dir),
        check=True
    )

    print("\nTrackEval evaluation completed successfully.")


if __name__ == "__main__":
    main()

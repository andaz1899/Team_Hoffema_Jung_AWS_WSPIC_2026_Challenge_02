import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent

RAW_REQUIRED_DIRS = [
    ROOT / "data/raw/events",
    ROOT / "data/raw/kpi",
    ROOT / "data/raw/Match_Data",
    ROOT / "data/raw/metadata",
    ROOT / "data/raw/skeleton",
]

PIPELINE_STEPS = [
    "src/data_loading/build_situations.py",
    "src/data_loading/build_player_mapping.py",
    "src/data_loading/build_skeleton_windows.py",
    "src/features/extract_features.py",
    "src/modeling/calculate_kpi.py",
    "src/modeling/calculate_sva.py",
]


def check_raw_data() -> None:
    missing = [path for path in RAW_REQUIRED_DIRS if not path.exists()]

    if missing:
        print("\nMissing required raw data folders:")
        for path in missing:
            print(f"  {path}")
        print("\nPlease place the official challenge raw data inside data/raw/ before running the pipeline.")
        raise SystemExit(1)


def run_step(script_path: str) -> None:
    full_path = ROOT / script_path

    if not full_path.exists():
        raise FileNotFoundError(f"Missing pipeline script: {full_path}")

    print("\n=======================================================")
    print(f"RUNNING: {script_path}")
    print("=======================================================")

    subprocess.run(
        [sys.executable, str(full_path)],
        cwd=ROOT,
        check=True,
    )


def main() -> None:
    print("\nSAVE VALUE ADDED PIPELINE")
    print("Repository:", ROOT)

    check_raw_data()

    for step in PIPELINE_STEPS:
        run_step(step)

    print("\n=======================================================")
    print("PIPELINE COMPLETE")
    print("=======================================================")
    print("Final outputs:")
    print("  outputs/sva_leaderboard.csv")
    print("  outputs/sva_saves.csv")
    print("  outputs/sva_goals.csv")
    print("  outputs/sva_review.csv")


if __name__ == "__main__":
    main()

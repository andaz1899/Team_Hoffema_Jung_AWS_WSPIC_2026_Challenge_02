import json
import math
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from project_paths import RAW_DATA_DIR, PROCESSED_DIR, ensure_parent


PARQUET_FILES = {
    "Bayern_Hamburg": "FCB-HSV.parquet",
    "Dortmund_Stuttgart": "BVB-VFB.parquet",
    "Frankfurt_Bayern": "SGE-FCB.parquet",
    "Frankfurt_Union": "SGE-FCU.parquet",
    "Union_Bayern": "FCU-FCB.parquet",
}

FRAMES_BEFORE = 100
FRAMES_AFTER = 150

OUTPUT_DIR = PROCESSED_DIR / "skeleton_windows"
OUTPUT_INDEX = PROCESSED_DIR / "skeleton_index.csv"


def get_skeleton_center(parts):
    if parts is None or len(parts) == 0:
        return None, None

    xs = [p["position_x"] for p in parts]
    ys = [p["position_y"] for p in parts]

    if len(xs) == 0:
        return None, None

    return sum(xs) / len(xs), sum(ys) / len(ys)


def get_phase2_start(match_name):
    prefix = PARQUET_FILES[match_name].split(".")[0]
    metadata_dir = RAW_DATA_DIR / "metadata"

    if not metadata_dir.exists():
        return 0

    for path in metadata_dir.iterdir():
        if path.suffix == ".json" and prefix in path.name:
            with open(path, "r") as f:
                metadata = json.load(f)
            return metadata.get("Phase2StartFrame", 0)

    return 0


def extract_windows_for_match(match_name, parquet_path, situations_group):
    final_results = []

    print(f"  Loading parquet data for {match_name}...")
    table_ball = pq.read_table(parquet_path, columns=["frame_number", "ball"])
    df_ball = table_ball.to_pandas()

    phase2_start = get_phase2_start(match_name)
    if phase2_start == 0:
        phase2_start = df_ball["frame_number"].median()

    ball_x = df_ball["ball"].apply(
        lambda b: b.get("position_x") if isinstance(b, dict) else np.nan
    )
    ball_y = df_ball["ball"].apply(
        lambda b: b.get("position_y") if isinstance(b, dict) else np.nan
    )

    offsets = {"firstHalf": [], "secondHalf": []}

    successful_events = []
    failed_events = []

    print("  -> PASS 1: search synchronized ball/shooter/goalkeeper moment")

    for _, sit in situations_group.iterrows():
        event_id = sit["event_id"]
        half = sit.get("in_game_section")
        gk_x = sit.get("x_position_gk")
        gk_y = sit.get("y_position_gk")
        shooter_x = sit.get("x_position_shooter")
        shooter_y = sit.get("y_position_shooter")
        synced_id = sit.get("synced_frame_id", 0)

        if pd.isna(gk_x) or pd.isna(shooter_x):
            continue

        if half == "firstHalf":
            half_mask = df_ball["frame_number"] < phase2_start
        else:
            half_mask = df_ball["frame_number"] >= phase2_start

        valid_ball_x = ball_x[half_mask]
        valid_ball_y = ball_y[half_mask]

        dist_ball = np.sqrt(
            (valid_ball_x - shooter_x) ** 2
            + (valid_ball_y - shooter_y) ** 2
        )

        best_ball_indices = dist_ball.nsmallest(100).index
        candidate_frames = df_ball.loc[best_ball_indices, "frame_number"].tolist()

        best_frame = None
        best_score = 999.0
        best_target_team = None

        if candidate_frames:
            table_skel = pq.read_table(
                parquet_path,
                filters=[("frame_number", "in", candidate_frames)],
            )
            df_skel = table_skel.to_pandas()

            for _, row in df_skel.iterrows():
                frame = row["frame_number"]
                idx = df_ball.index[df_ball["frame_number"] == frame].tolist()[0]
                d_ball = dist_ball[idx]

                d_gk = 999.0
                d_shooter = 999.0
                target_team = None

                for skel in row["skeletons"]:
                    sx, sy = get_skeleton_center(skel.get("parts", []))

                    if sx is None:
                        continue

                    if skel.get("team") in [0, 1]:
                        dist = math.hypot(sx - gk_x, sy - gk_y)

                        if dist < d_gk:
                            d_gk = dist
                            target_team = skel.get("team")

                    dist_s = math.hypot(sx - shooter_x, sy - shooter_y)

                    if dist_s < d_shooter:
                        d_shooter = dist_s

                if d_gk < 999.0 and d_shooter < 999.0:
                    score = d_ball + d_gk + d_shooter

                    if score < best_score:
                        best_score = score
                        best_frame = frame
                        best_target_team = target_team

        if best_frame is not None and best_score <= 8.0:
            print(f"     OK Event {event_id}: Frame={best_frame} | Score={best_score:.2f}m")
            calculated_offset = best_frame - (synced_id * 2)
            offsets[half].append(calculated_offset)
            successful_events.append((sit, best_frame, best_target_team))
        else:
            failed_events.append(sit)

    print("  -> PASS 2: rescue failed events with calibrated clock and goalkeeper position")

    for sit in failed_events:
        event_id = sit["event_id"]
        half = sit.get("in_game_section")
        gk_x = sit.get("x_position_gk")
        gk_y = sit.get("y_position_gk")
        synced_id = sit.get("synced_frame_id", 0)

        if not offsets[half]:
            print(f"     SKIP Event {event_id}: no time anchor for {half}")
            continue

        median_offset = np.median(offsets[half])
        rough_frame = int(median_offset + (synced_id * 2))

        search_start = rough_frame - 1500
        search_end = rough_frame + 1500

        table_rescue = pq.read_table(
            parquet_path,
            filters=[
                ("frame_number", ">=", search_start),
                ("frame_number", "<=", search_end),
            ],
        )
        df_rescue = table_rescue.to_pandas()

        best_frame = None
        best_gk_dist = 999.0
        best_target_team = None

        for _, row in df_rescue.iterrows():
            frame = row["frame_number"]

            for skel in row["skeletons"]:
                sx, sy = get_skeleton_center(skel.get("parts", []))

                if sx is None:
                    continue

                if skel.get("team") in [0, 1]:
                    dist = math.hypot(sx - gk_x, sy - gk_y)

                    if dist < best_gk_dist:
                        best_gk_dist = dist
                        best_frame = frame
                        best_target_team = skel.get("team")

        if best_frame is not None and best_gk_dist <= 3.0:
            print(
                f"     RESCUED Event {event_id}: Frame={best_frame} | "
                f"GK distance={best_gk_dist:.2f}m"
            )
            successful_events.append((sit, best_frame, best_target_team))
        else:
            print(
                f"     FAIL Event {event_id}: no matching GK found "
                f"(best distance={best_gk_dist:.2f}m)"
            )

    print("  -> EXTRACT FINAL WINDOWS")

    for sit, best_frame, target_team in successful_events:
        event_id = sit["event_id"]
        gk_x = sit.get("x_position_gk")
        gk_y = sit.get("y_position_gk")

        final_min = best_frame - FRAMES_BEFORE
        final_max = best_frame + FRAMES_AFTER

        table_final = pq.read_table(
            parquet_path,
            filters=[
                ("frame_number", ">=", final_min),
                ("frame_number", "<=", final_max),
            ],
        )
        df_final = table_final.to_pandas()

        frames_data = []

        for _, row in df_final.iterrows():
            ball = row["ball"]

            ball_data = {
                "ball_x": ball.get("position_x") if ball else None,
                "ball_y": ball.get("position_y") if ball else None,
                "ball_z": ball.get("position_z") if ball else None,
            }

            gk_data = {"gk_found": False}
            best_dist_ext = 999.0
            best_parts = []

            for skel in row["skeletons"]:
                if skel.get("team") == target_team:
                    parts = skel.get("parts", [])
                    sx, sy = get_skeleton_center(parts)

                    if sx is not None:
                        dist = math.hypot(sx - gk_x, sy - gk_y)

                        if dist < best_dist_ext:
                            best_dist_ext = dist
                            best_parts = parts

            if best_dist_ext < 15.0:
                gk_data["gk_found"] = True
                gk_data["keypoints"] = best_parts

            frames_data.append(
                {
                    "frame_number": row["frame_number"],
                    "rel_frame": row["frame_number"] - best_frame,
                    **ball_data,
                    **gk_data,
                }
            )

        final_results.append((sit, event_id, best_frame, 1, frames_data))

    return final_results


def main():
    situations_path = PROCESSED_DIR / "goalkeeper_situations.csv"

    if not situations_path.exists():
        raise FileNotFoundError(
            f"Missing {situations_path}. Run src/data_loading/build_situations.py first."
        )

    situations = pd.read_csv(situations_path)
    situations = situations[situations["sync_successful"] == True].reset_index(drop=True)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    ensure_parent(OUTPUT_INDEX)

    print("\n=======================================================")
    print("BUILD SKELETON WINDOWS")
    print("=======================================================")
    print(f"Situations: {situations_path}")
    print(f"Raw skeleton dir: {RAW_DATA_DIR / 'skeleton'}")
    print(f"Output dir: {OUTPUT_DIR}")

    results = []
    matches_to_process = [
        match for match in situations["match"].unique()
        if match in PARQUET_FILES
    ]

    for match in matches_to_process:
        group = situations[situations["match"] == match]
        parquet_path = RAW_DATA_DIR / "skeleton" / PARQUET_FILES[match]

        print(f"\nProcessing {match}: {len(group)} synced situations")

        if not parquet_path.exists():
            print(f"Missing parquet: {parquet_path}")
            continue

        extracted = extract_windows_for_match(match, parquet_path, group)

        for sit, event_id, true_save_frame, jersey, frames in extracted:
            out_path = OUTPUT_DIR / f"{match}_{event_id}.pkl"

            with open(out_path, "wb") as f:
                pickle.dump(
                    {
                        "match": match,
                        "event_id": event_id,
                        "frame_center": true_save_frame,
                        "jersey_number": jersey,
                        "frames": frames,
                        "metadata": sit.to_dict(),
                    },
                    f,
                )

            results.append(
                {
                    "match": match,
                    "event_id": event_id,
                    "pkl_path": str(out_path),
                }
            )

    pd.DataFrame(results).to_csv(OUTPUT_INDEX, index=False)

    print("\nDone.")
    print(f"Skeleton windows: {len(results)}")
    print(f"Output index: {OUTPUT_INDEX}")


if __name__ == "__main__":
    main()

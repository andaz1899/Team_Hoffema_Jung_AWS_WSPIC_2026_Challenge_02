from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd

SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from project_paths import RAW_DATA_DIR, PROCESSED_DIR, ensure_parent


MATCHES = [
    "Bayern_Hamburg",
    "Dortmund_Stuttgart",
    "Frankfurt_Bayern",
    "Frankfurt_Union",
    "Union_Bayern",
]


def clean_value(value):
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            pass

    if isinstance(value, (list, dict, np.ndarray)):
        return str(value)

    return value


def safe_float(value):
    if value in [None, ""]:
        return None

    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def build_row(
    match: str,
    event_id: str,
    shot_attrib: dict,
    kpi_attrib: dict,
    saved_node,
    successful_node,
    is_penalty: bool,
    penalty_attrib: dict | None = None,
) -> dict:
    row = {
        "match": match,
        "event_id": event_id,
        "is_penalty": is_penalty,
    }

    # KPI / shot context from official KPI XML
    row["shot_result"] = kpi_attrib.get("ShotResult")
    row["xG"] = safe_float(kpi_attrib.get("xG"))
    row["angle_to_goal"] = safe_float(kpi_attrib.get("AngleToGoal"))
    row["distance_to_goal"] = safe_float(kpi_attrib.get("DistanceToGoal"))
    row["pressure_on_player"] = safe_float(kpi_attrib.get("PressureOnPlayer"))
    row["distance_gk_to_goal"] = safe_float(kpi_attrib.get("DistanceGoalkeeperToGoal"))

    # Keeper and shooter positions from KPI XML
    row["x_position_gk"] = safe_float(kpi_attrib.get("X-PositionGoalkeeper"))
    row["y_position_gk"] = safe_float(kpi_attrib.get("Y-PositionGoalkeeper"))
    row["x_position_shooter"] = safe_float(kpi_attrib.get("X-Position"))
    row["y_position_shooter"] = safe_float(kpi_attrib.get("Y-Position"))

    # Synchronization / game context
    row["synced_frame_id"] = safe_float(kpi_attrib.get("SyncedFrameId"))
    row["sync_successful"] = str(kpi_attrib.get("SyncSuccessful")).lower() == "true"
    row["num_defenders_in_box"] = safe_float(kpi_attrib.get("NumDefendingPlayersInBox"))
    row["num_attackers_in_box"] = safe_float(kpi_attrib.get("NumAttackingPlayersInBox"))
    row["num_defenders_shot_lane"] = safe_float(kpi_attrib.get("NumDefendersInShotLane"))
    row["in_game_section"] = kpi_attrib.get("InGameSection")
    row["defensive_state"] = kpi_attrib.get("DefensiveState")
    row["synced_event_time"] = kpi_attrib.get("SyncedEventTime")

    # Event XML shot attributes
    row["type_of_shot"] = shot_attrib.get("TypeOfShot")
    row["inside_box"] = shot_attrib.get("InsideBox")
    row["chance_evaluation"] = shot_attrib.get("ChanceEvaluation")
    row["significance_evaluation"] = shot_attrib.get("SignificanceEvaluation")
    row["counter_attack"] = shot_attrib.get("CounterAttack")
    row["after_free_kick"] = shot_attrib.get("AfterFreeKick")
    row["player_speed"] = safe_float(shot_attrib.get("PlayerSpeed"))

    # Penalty-specific attributes
    penalty_attrib = penalty_attrib or {}
    row["goalkeeper_movement"] = penalty_attrib.get("GoalkeeperMovement")
    row["penalty_direction"] = penalty_attrib.get("DirectionFirstPenalty")
    row["penalty_result"] = penalty_attrib.get("ResultFirstPenalty")

    # Save metadata only exists for saved shots
    if saved_node is not None:
        row["save_type"] = saved_node.attrib.get("SaveType")
        row["save_result"] = saved_node.attrib.get("SaveResult")
        row["save_evaluation"] = saved_node.attrib.get("SaveEvaluation")
        row["goalkeeper_id"] = saved_node.attrib.get("GoalKeeper")
    else:
        row["save_type"] = None
        row["save_result"] = None
        row["save_evaluation"] = None
        row["goalkeeper_id"] = None

    # Explicit boolean flags for readability/debugging

    return row


def parse_match(match: str) -> list[dict]:
    kpi_path = RAW_DATA_DIR / "kpi" / f"kpi_data_{match}.xml"
    events_path = RAW_DATA_DIR / "events" / f"Events_{match}.xml"

    if not kpi_path.exists():
        raise FileNotFoundError(f"Missing KPI file: {kpi_path}")

    if not events_path.exists():
        raise FileNotFoundError(f"Missing events file: {events_path}")

    kpi_tree = ET.parse(kpi_path)
    kpi_root = kpi_tree.getroot()

    kpi_shots = {}
    for shot in kpi_root.iter("ShotAtGoal"):
        event_id = shot.attrib.get("EventId")
        if event_id:
            kpi_shots[event_id] = dict(shot.attrib)

    event_tree = ET.parse(events_path)
    event_root = event_tree.getroot()

    rows = []

    for event in event_root.iter("Event"):
        event_id = event.attrib.get("EventId")

        for child in event:
            if child.tag == "ShotAtGoal":
                shot_attrib = dict(child.attrib)
                saved_node = child.find("SavedShot")
                successful_node = child.find("SuccessfulShot")

                if saved_node is None and successful_node is None:
                    continue

                rows.append(
                    build_row(
                        match=match,
                        event_id=event_id,
                        shot_attrib=shot_attrib,
                        kpi_attrib=kpi_shots.get(event_id, {}),
                        saved_node=saved_node,
                        successful_node=successful_node,
                        is_penalty=False,
                    )
                )

            elif child.tag == "Penalty":
                penalty_attrib = dict(child.attrib)
                shot_node = child.find("ShotAtGoal")

                if shot_node is None:
                    continue

                shot_attrib = dict(shot_node.attrib)
                saved_node = shot_node.find("SavedShot")
                successful_node = shot_node.find("SuccessfulShot")

                if saved_node is None and successful_node is None:
                    continue

                rows.append(
                    build_row(
                        match=match,
                        event_id=event_id,
                        shot_attrib=shot_attrib,
                        kpi_attrib=kpi_shots.get(event_id, {}),
                        saved_node=saved_node,
                        successful_node=successful_node,
                        is_penalty=True,
                        penalty_attrib=penalty_attrib,
                    )
                )

    return rows


def main() -> None:
    print("\n=======================================================")
    print("BUILD GOALKEEPER SITUATIONS")
    print("=======================================================")
    print(f"Raw data:   {RAW_DATA_DIR}")
    print(f"Output dir: {PROCESSED_DIR}")

    all_rows = []

    for match in MATCHES:
        rows = parse_match(match)
        print(f"{match}: {len(rows)} goalkeeper shot situations")
        all_rows.extend(rows)

    clean_rows = [
        {str(key): clean_value(value) for key, value in row.items()}
        for row in all_rows
    ]

    df = pd.DataFrame.from_records(clean_rows)

    output_path = PROCESSED_DIR / "goalkeeper_situations.csv"
    ensure_parent(output_path)
    df.to_csv(output_path, index=False)

    print("\nDone.")
    print(f"Total situations: {len(df)}")

    if not df.empty and "shot_result" in df.columns:
        print(f"Saved shots:      {(df['shot_result'] == 'savedShot').sum()}")
        print(f"Goals:            {(df['shot_result'] == 'successfulShot').sum()}")

    if not df.empty and "is_penalty" in df.columns:
        print(f"Penalties:        {(df['is_penalty'] == True).sum()}")

    if not df.empty and "sync_successful" in df.columns:
        print(f"Sync successful:  {(df['sync_successful'] == True).sum()}")

    print(f"Output:           {output_path}")


if __name__ == "__main__":
    main()

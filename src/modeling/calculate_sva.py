from pathlib import Path
import sys

import numpy as np
import pandas as pd

SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from project_paths import (
    KPI_SCORES_CSV,
    SVA_LEADERBOARD_CSV,
    SVA_SAVES_CSV,
    SVA_GOALS_CSV,
    SVA_REVIEW_CSV,
    ensure_parent,
)


# Final calibrated SVA configuration from grid-search variant 3591.
SAVE_THREAT_WEIGHT = 0.30
SAVE_EXEC_POWER = 1.20
SAVE_THREAT_POWER = 1.50

GOAL_EXEC_POWER = 1.50
GOAL_THREAT_POWER = 0.80
GOAL_SCALE = 1.20


DISPLAY_COLUMNS = [
    "match",
    "event_id",
    "shot_result",
    "save_evaluation",
    "save_type",
    "technicality_profile",

    "shot_threat",
    "gk_execution",
    "save_value_added",
    "sva_score",
    "sva_save_component",
    "sva_goal_component",
    "sva_label",

    "sva_balance",
    "sva_tv_score",

    "shot_threat_base_score",
    "target_distance_score",
    "reaction_window_s",
    "ball_speed_kmh",
    "relative_max_stretch",
    "max_hand_spread_m",
    "limb_spread_area_proxy_m2",

    "positioning_quality",
    "timing_quality",
    "movement_quality",
    "reach_quality",
    "body_shape_quality",
]


REVIEW_COLUMNS = [
    "match",
    "event_id",
    "shot_result",
    "technicality_profile",
    "shot_threat",
    "gk_execution",
    "save_value_added",
    "sva_score",
    "sva_label",
    "sva_balance",
    "reaction_window_s",
    "ball_speed_kmh",
    "relative_max_stretch",
    "max_hand_spread_m",
    "limb_spread_area_proxy_m2",
]


def calculate_save_component(gk_execution: pd.Series, shot_threat: pd.Series) -> pd.Series:
    return (
        (gk_execution ** SAVE_EXEC_POWER)
        * (
            (1.0 - SAVE_THREAT_WEIGHT)
            + SAVE_THREAT_WEIGHT * (shot_threat ** SAVE_THREAT_POWER)
        )
    ).clip(0.0, 1.0)


def calculate_goal_component(gk_execution: pd.Series, shot_threat: pd.Series) -> pd.Series:
    goal_penalty = -(
        GOAL_SCALE
        * ((1.0 - shot_threat) ** GOAL_THREAT_POWER)
        * ((1.0 - gk_execution) ** GOAL_EXEC_POWER)
    )
    return goal_penalty.clip(-1.0, 0.0)


def label_sva(score: pd.Series) -> pd.Series:
    return pd.cut(
        score,
        bins=[-1.01, -0.30, -0.12, 0.15, 0.55, 1.01],
        labels=[
            "Negative Impact",
            "Below Expected",
            "Neutral",
            "Positive",
            "High Value",
        ],
    )


def calculate_sva() -> None:
    if not KPI_SCORES_CSV.exists():
        raise FileNotFoundError(
            f"Missing input file: {KPI_SCORES_CSV}. "
            "Run src/modeling/calculate_kpi.py first."
        )

    df = pd.read_csv(KPI_SCORES_CSV)

    required_columns = [
        "technicality_score",
        "shot_threat_score",
        "shot_result",
        "match",
        "event_id",
    ]

    missing = [col for col in required_columns if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df["gk_execution"] = pd.to_numeric(df["technicality_score"], errors="coerce")
    df["shot_threat"] = pd.to_numeric(df["shot_threat_score"], errors="coerce")

    is_save = df["shot_result"].astype(str).str.lower().eq("savedshot")
    is_goal = df["shot_result"].astype(str).str.lower().eq("successfulshot")

    df["sva_save_component"] = calculate_save_component(
        df["gk_execution"],
        df["shot_threat"],
    )

    df["sva_goal_component"] = calculate_goal_component(
        df["gk_execution"],
        df["shot_threat"],
    )

    df["sva_score"] = np.select(
        [is_save, is_goal],
        [df["sva_save_component"], df["sva_goal_component"]],
        default=np.nan,
    )

    # Public metric name used in the pitch/project description.
    df["save_value_added"] = df["sva_score"]

    # Helpful diagnostics for interpretation.
    df["sva_balance"] = (df["gk_execution"] - df["shot_threat"]).clip(-1.0, 1.0)
    df["sva_tv_score"] = (
        0.65 * df["gk_execution"] + 0.35 * df["shot_threat"]
    ).clip(0.0, 1.0)

    df["sva_label"] = label_sva(df["sva_score"])

    available_display_columns = [
        col for col in DISPLAY_COLUMNS
        if col in df.columns
    ]

    out = df[available_display_columns].copy()
    out = out.sort_values("sva_score", ascending=False).reset_index(drop=True)

    saves = out[out["shot_result"].astype(str).str.lower().eq("savedshot")].copy()
    goals = out[out["shot_result"].astype(str).str.lower().eq("successfulshot")].copy()

    available_review_columns = [
        col for col in REVIEW_COLUMNS
        if col in out.columns
    ]
    review = out[available_review_columns].copy()

    for path in [SVA_LEADERBOARD_CSV, SVA_SAVES_CSV, SVA_GOALS_CSV, SVA_REVIEW_CSV]:
        ensure_parent(path)

    out.to_csv(SVA_LEADERBOARD_CSV, index=False)
    saves.to_csv(SVA_SAVES_CSV, index=False)
    goals.to_csv(SVA_GOALS_CSV, index=False)
    review.to_csv(SVA_REVIEW_CSV, index=False)

    print("\n=======================================================")
    print("CALCULATE SAVE VALUE ADDED")
    print("=======================================================")
    print(f"Input:       {KPI_SCORES_CSV}")
    print(f"Rows:        {len(out)}")
    print(f"Saves:       {len(saves)}")
    print(f"Goals:       {len(goals)}")
    print("\nFinal SVA config:")
    print(f"  save_threat_weight = {SAVE_THREAT_WEIGHT}")
    print(f"  save_exec_power    = {SAVE_EXEC_POWER}")
    print(f"  save_threat_power  = {SAVE_THREAT_POWER}")
    print(f"  goal_exec_power    = {GOAL_EXEC_POWER}")
    print(f"  goal_threat_power  = {GOAL_THREAT_POWER}")
    print(f"  goal_scale         = {GOAL_SCALE}")

    print("\nTop 10 SVA:")
    print(out.head(10).to_string(index=False))

    print("\nOutputs:")
    print(f"  {SVA_LEADERBOARD_CSV}")
    print(f"  {SVA_SAVES_CSV}")
    print(f"  {SVA_GOALS_CSV}")
    print(f"  {SVA_REVIEW_CSV}")


if __name__ == "__main__":
    calculate_sva()

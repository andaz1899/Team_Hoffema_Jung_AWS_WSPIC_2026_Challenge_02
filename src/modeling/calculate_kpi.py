import os
import numpy as np
import pandas as pd

from pathlib import Path
import sys

SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from project_paths import (
    FEATURES_CSV,
    KPI_SCORES_CSV,
    PROCESSED_DIR,
)

# ============================================================
# CONFIG
# ============================================================

INPUT_CSV = FEATURES_CSV

OUTPUT_CSV = KPI_SCORES_CSV
OUTPUT_SAVES_CSV = PROCESSED_DIR / "kpi_scores_saves.csv"
OUTPUT_GOALS_CSV = PROCESSED_DIR / "kpi_scores_goals.csv"

BAD_EVENTS = [
    "18905200000186",  # Frankfurt_Bayern: GK sammelt Ball auf
    "18903400001378",  # Frankfurt_Union: nichts eigentlich
    "18909700000674",  # Dortmund_Stuttgart: Stürmer getrackt
    "18903400000866",  # Frankfurt_Union: einfache Collection / keine echte Parade
]

EXCLUDE_QUALITY_FLAGS = [
    "invalid_ball_speed",
    "ball_speed_outlier",
    "low_body_frames",
]

# Final selected keeper-centric threat blend.
# 0.70 = original shot threat base
# 0.30 = keeper-/target-centric target distance component
KEEPER_CENTRIC_THREAT_WEIGHT = 0.30


# ============================================================
# HELPERS
# ============================================================

def get_col(df, primary, fallback=None, default=np.nan):
    if primary in df.columns:
        return pd.to_numeric(df[primary], errors="coerce")
    if fallback and fallback in df.columns:
        return pd.to_numeric(df[fallback], errors="coerce")
    return pd.Series(default, index=df.index)


def get_bool_col(df, col, default=False):
    """
    Robust boolean parser for CSV columns.

    Important:
    pandas often reads boolean-like columns from CSV as 1.0 / 0.0.
    The old version did not treat "1.0" as True.
    """
    if col not in df.columns:
        return pd.Series(default, index=df.index)

    s = df[col]

    numeric = pd.to_numeric(s, errors="coerce")
    numeric_mask = numeric.notna()

    out = pd.Series(default, index=df.index)

    out.loc[numeric_mask] = numeric.loc[numeric_mask] != 0

    text = s.astype(str).str.strip().str.lower()
    text_true = text.isin(["true", "1", "1.0", "yes", "y"])
    text_false = text.isin(["false", "0", "0.0", "no", "n", "nan", "none", ""])

    out.loc[~numeric_mask & text_true] = True
    out.loc[~numeric_mask & text_false] = False

    return out.astype(bool)


def normalize(series, min_val, max_val, reverse=False, fill_value=0.5):
    s = pd.to_numeric(series, errors="coerce")

    if max_val == min_val:
        out = pd.Series(fill_value, index=s.index)
    else:
        out = (s.clip(min_val, max_val) - min_val) / (max_val - min_val)

    if reverse:
        out = 1.0 - out

    return out.fillna(fill_value).clip(0.0, 1.0)


def weighted_sum(df, weights):
    out = pd.Series(0.0, index=df.index)

    for col, w in weights.items():
        if col not in df.columns:
            out += w * 0.5
        else:
            out += w * pd.to_numeric(df[col], errors="coerce").fillna(0.5)

    return out.clip(0.0, 1.0)


def contains_bad_quality_flag(flag_string):
    if pd.isna(flag_string):
        return False

    flag_string = str(flag_string)
    return any(flag in flag_string for flag in EXCLUDE_QUALITY_FLAGS)


def dfl_save_eval_to_score(value):
    value = str(value).lower()

    if value in ["exceptional", "outstanding"]:
        return 1.0
    if value in ["average", "good"]:
        return 0.55
    if value in ["easycollection", "easy", "collected"]:
        return 0.20

    return np.nan


# ============================================================
# MAIN
# ============================================================

def calculate_kpi():
    if not INPUT_CSV.exists():
        print(f"KRITISCHER FEHLER: Konnte {INPUT_CSV} nicht finden.")
        return

    df = pd.read_csv(INPUT_CSV)
    print(f"Features geladen: {len(df)} Events.")

    df["event_id"] = df["event_id"].astype(str)

    before = len(df)
    df = df[~df["event_id"].isin(BAD_EVENTS)].copy()
    print(f"Manuelle Ausschlüsse: {before} -> {len(df)} Events")

    if "quality_flags" in df.columns:
        before = len(df)
        df = df[~df["quality_flags"].apply(contains_bad_quality_flag)].copy()
        print(f"Quality-Filter: {before} -> {len(df)} Events")

    # ========================================================
    # RAW FEATURE ACCESS
    # ========================================================

    xg = get_col(df, "xG", default=0.0).fillna(0.0)
    ball_speed_kmh = get_col(df, "ball_speed_kmh")
    reaction_window_s = get_col(df, "reaction_window_s")
    reaction_pressure_raw = get_col(df, "reaction_pressure_raw", fallback="reaction_pressure")

    projected_goal_center_distance = get_col(df, "projected_goal_center_distance")
    projected_inside_goal_frame = get_bool_col(df, "projected_inside_goal_frame", default=False)

    hip_height_at_shot_m = get_col(df, "hip_height_at_shot_m")

    positioning_error_m = get_col(df, "positioning_error_m")

    min_hand_dist = get_col(df, "min_hand_ball_distance_m")
    min_foot_dist = get_col(df, "min_foot_ball_distance_m")
    min_any_limb_dist = get_col(
        df,
        "min_any_limb_ball_distance_m",
        fallback="min_relevant_limb_ball_distance_m",
    )
    min_relevant_limb_dist = get_col(df, "min_relevant_limb_ball_distance_m")

    hand_closing_speed = get_col(df, "hand_to_ball_closing_speed_ms")
    foot_closing_speed = get_col(df, "foot_to_ball_closing_speed_ms")
    nearest_limb_closing_speed = get_col(
        df,
        "nearest_limb_speed_towards_ball_ms",
        fallback="limb_to_ball_closing_speed_ms",
    )

    limb_alignment = get_col(df, "limb_ball_alignment")
    stretch_towards_ball = get_col(df, "stretch_towards_ball_m")
    relative_stretch = get_col(df, "relative_max_stretch")

    peak_lat_vel = get_col(df, "peak_lateral_velocity_ms", fallback="peak_lateral_vel_ms")
    forward_movement = get_col(df, "forward_movement_m")
    movement_towards_ball_speed = get_col(df, "movement_towards_ball_speed_ms")
    correct_side_movement = get_col(df, "correct_side_movement")

    limb_spread_area = get_col(df, "limb_spread_area_proxy_m2", fallback="limb_spread_area_m2")
    body_spread_at_shot = get_col(df, "body_spread_area_at_shot_m2")
    body_expansion_delta = get_col(df, "body_expansion_delta_m2")
    body_expansion_rate = get_col(df, "body_expansion_rate_m2s")
    max_hand_spread = get_col(df, "max_hand_spread_m")
    hand_spread_at_shot = get_col(df, "hand_spread_at_shot_m")
    stance_width_at_shot = get_col(df, "stance_width_at_shot_m")
    set_stability = get_col(df, "set_position_stability_score_raw")

    reaction_latency = get_col(df, "reaction_latency_s")
    pre_shot_pelvis_speed = get_col(df, "pre_shot_pelvis_speed_ms")

    # ========================================================
    # CONTEXT / PROFILE
    # ========================================================

    close_mask = get_bool_col(df, "is_close_range", default=False)

    # Recovery/Nachschuss-Kontext:
    # Keeper ist schon am Boden oder extrem tief.
    df["keeper_grounded_at_shot"] = (hip_height_at_shot_m < 0.25).fillna(False)

    df["technicality_profile"] = np.where(
        df["keeper_grounded_at_shot"],
        "recovery",
        np.where(close_mask, "close_range", "distance"),
    )

    # ========================================================
    # SHOT THREAT SCORE
    # ========================================================

    df["xg_score"] = normalize(xg, 0.0, 1.0)

    df["ball_speed_score"] = normalize(
        ball_speed_kmh,
        min_val=30.0,
        max_val=130.0,
    )

    if reaction_window_s.notna().sum() > 0:
        df["reaction_window_score"] = normalize(
            reaction_window_s,
            min_val=0.15,
            max_val=1.00,
            reverse=True,
        )
    else:
        df["reaction_window_score"] = normalize(
            reaction_pressure_raw,
            min_val=0.5,
            max_val=6.67,
        )

    # Placement:
    # Größere Distanz zur Tormitte = schwerer.
    # Wenn die Projektion klar außerhalb des Torrahmens liegt,
    # wird dieser Placement-Anteil leicht gedämpft.
    df["placement_score"] = normalize(
        projected_goal_center_distance,
        min_val=0.0,
        max_val=3.0,
        fill_value=0.45,
    )

    df["placement_score"] = np.where(
        projected_inside_goal_frame,
        df["placement_score"],
        df["placement_score"] * 0.60,
    )

    # Base Shot Threat:
    # Das ist die ursprüngliche Gefahr des Schusses.
    df["shot_threat_base_score"] = (
        0.35 * df["xg_score"]
        + 0.25 * df["ball_speed_score"]
        + 0.25 * df["reaction_window_score"]
        + 0.15 * df["placement_score"]
    ).clip(0.0, 1.0)

    # Keeper-/target-centric component:
    # Dieser Score hebt Schüsse auf schwierige Zielzonen etwas an.
    # Wichtig: Das ist KEINE eigene öffentliche KPI, sondern ein interner
    # Bestandteil des finalen Shot Threat Scores.
    #
    # Wir nutzen hier bewusst die undämpfte Ziel-Distanz zur Tormitte,
    # damit Fernschüsse in die Ecke / außerhalb der komfortablen Keeper-Zone
    # nicht durch niedrige xG- oder Geschwindigkeitswerte untergehen.
    df["target_distance_score"] = normalize(
        projected_goal_center_distance,
        min_val=0.0,
        max_val=3.0,
        fill_value=0.45,
    )

    df["shot_threat_score"] = (
        (1.0 - KEEPER_CENTRIC_THREAT_WEIGHT) * df["shot_threat_base_score"]
        + KEEPER_CENTRIC_THREAT_WEIGHT * df["target_distance_score"]
    ).clip(0.0, 1.0)

    # ========================================================
    # TECHNICALITY NORMALIZED BUILDING BLOCKS
    # ========================================================

    df["positioning_error_quality"] = normalize(
        positioning_error_m,
        min_val=0.0,
        max_val=2.5,
        reverse=True,
    )

    df["hand_distance_quality"] = normalize(
        min_hand_dist,
        min_val=0.0,
        max_val=2.5,
        reverse=True,
    )

    df["foot_distance_quality"] = normalize(
        min_foot_dist,
        min_val=0.0,
        max_val=2.8,
        reverse=True,
    )

    df["any_limb_distance_quality"] = normalize(
        min_any_limb_dist,
        min_val=0.0,
        max_val=2.5,
        reverse=True,
    )

    df["relevant_limb_distance_quality"] = normalize(
        min_relevant_limb_dist,
        min_val=0.0,
        max_val=2.5,
        reverse=True,
    )

    df["hand_closing_quality"] = normalize(
        hand_closing_speed,
        min_val=0.0,
        max_val=30.0,
    )

    df["foot_closing_quality"] = normalize(
        foot_closing_speed,
        min_val=0.0,
        max_val=30.0,
    )

    df["nearest_limb_closing_quality"] = normalize(
        nearest_limb_closing_speed,
        min_val=0.0,
        max_val=30.0,
    )

    df["limb_alignment_quality"] = normalize(
        limb_alignment,
        min_val=0.60,
        max_val=1.00,
    )

    df["stretch_towards_ball_quality"] = normalize(
        stretch_towards_ball,
        min_val=0.0,
        max_val=1.2,
    )

    df["relative_stretch_quality"] = normalize(
        relative_stretch,
        min_val=0.35,
        max_val=1.10,
    )

    df["lateral_velocity_quality"] = normalize(
        peak_lat_vel,
        min_val=0.0,
        max_val=6.0,
    )

    df["forward_movement_quality"] = normalize(
        forward_movement,
        min_val=0.0,
        max_val=1.5,
    )

    df["movement_towards_ball_quality"] = normalize(
        movement_towards_ball_speed,
        min_val=0.0,
        max_val=3.0,
    )

    df["correct_side_quality"] = normalize(
        correct_side_movement,
        min_val=0.0,
        max_val=1.0,
    )

    df["limb_spread_quality"] = normalize(
        limb_spread_area,
        min_val=0.5,
        max_val=3.5,
    )

    df["body_spread_at_shot_quality"] = normalize(
        body_spread_at_shot,
        min_val=0.5,
        max_val=2.0,
    )

    df["body_expansion_quality"] = normalize(
        body_expansion_delta,
        min_val=0.0,
        max_val=1.5,
    )

    df["body_expansion_rate_quality"] = normalize(
        body_expansion_rate,
        min_val=0.0,
        max_val=2.0,
    )

    df["max_hand_spread_quality"] = normalize(
        max_hand_spread,
        min_val=0.4,
        max_val=1.4,
    )

    df["hand_spread_at_shot_quality"] = normalize(
        hand_spread_at_shot,
        min_val=0.3,
        max_val=1.2,
    )

    df["stance_width_quality"] = normalize(
        stance_width_at_shot,
        min_val=0.3,
        max_val=1.2,
    )

    df["set_stability_quality"] = normalize(
        set_stability,
        min_val=0.0,
        max_val=1.0,
    )

    # Nicht direkt "je schneller desto besser", nur Debug/leicht nutzbar.
    df["reaction_latency_context_score"] = normalize(
        reaction_latency,
        min_val=0.0,
        max_val=0.8,
    )

    df["pre_shot_stillness_quality"] = normalize(
        pre_shot_pelvis_speed,
        min_val=0.0,
        max_val=2.0,
        reverse=True,
    )

    # ========================================================
    # TECHNICALITY SUBSCORES
    # ========================================================

    # 1) Positioning
    df["positioning_quality"] = weighted_sum(df, {
        "positioning_error_quality": 0.65,
        "limb_alignment_quality": 0.25,
        "set_stability_quality": 0.10,
    })

    # 2) Timing
    df["timing_quality"] = weighted_sum(df, {
        "hand_distance_quality": 0.30,
        "any_limb_distance_quality": 0.25,
        "nearest_limb_closing_quality": 0.25,
        "limb_alignment_quality": 0.20,
    })

    # 3) Movement: profilabhängig
    movement_distance = weighted_sum(df, {
        "lateral_velocity_quality": 0.30,
        "stretch_towards_ball_quality": 0.25,
        "limb_alignment_quality": 0.25,
        "correct_side_quality": 0.20,
    })

    movement_close = weighted_sum(df, {
        "forward_movement_quality": 0.30,
        "movement_towards_ball_quality": 0.25,
        "nearest_limb_closing_quality": 0.25,
        "correct_side_quality": 0.20,
    })

    movement_recovery = weighted_sum(df, {
        "nearest_limb_closing_quality": 0.35,
        "limb_alignment_quality": 0.25,
        "stretch_towards_ball_quality": 0.20,
        "any_limb_distance_quality": 0.20,
    })

    df["movement_quality"] = np.select(
        [
            df["technicality_profile"].eq("recovery"),
            df["technicality_profile"].eq("close_range"),
        ],
        [
            movement_recovery,
            movement_close,
        ],
        default=movement_distance,
    )

    # 4) Reach
    df["reach_quality"] = weighted_sum(df, {
        "stretch_towards_ball_quality": 0.30,
        "limb_alignment_quality": 0.25,
        "hand_distance_quality": 0.20,
        "any_limb_distance_quality": 0.15,
        "relative_stretch_quality": 0.10,
    })

    # 5) Body Shape: profilabhängig
    body_shape_distance = weighted_sum(df, {
        "relative_stretch_quality": 0.30,
        "max_hand_spread_quality": 0.20,
        "body_expansion_quality": 0.20,
        "limb_spread_quality": 0.20,
        "set_stability_quality": 0.10,
    })

    body_shape_close = weighted_sum(df, {
        "limb_spread_quality": 0.30,
        "max_hand_spread_quality": 0.25,
        "body_expansion_quality": 0.20,
        "stance_width_quality": 0.15,
        "forward_movement_quality": 0.10,
    })

    body_shape_recovery = weighted_sum(df, {
        "limb_spread_quality": 0.25,
        "max_hand_spread_quality": 0.20,
        "body_expansion_quality": 0.20,
        "any_limb_distance_quality": 0.20,
        "limb_alignment_quality": 0.15,
    })

    df["body_shape_quality"] = np.select(
        [
            df["technicality_profile"].eq("recovery"),
            df["technicality_profile"].eq("close_range"),
        ],
        [
            body_shape_recovery,
            body_shape_close,
        ],
        default=body_shape_distance,
    )

    # ========================================================
    # FINAL PURE TECHNICALITY SCORE BY PROFILE
    # ========================================================

    technicality_distance = (
        0.20 * df["positioning_quality"]
        + 0.15 * df["timing_quality"]
        + 0.25 * df["movement_quality"]
        + 0.30 * df["reach_quality"]
        + 0.10 * df["body_shape_quality"]
    )

    technicality_close = (
        0.15 * df["positioning_quality"]
        + 0.15 * df["timing_quality"]
        + 0.20 * df["movement_quality"]
        + 0.20 * df["reach_quality"]
        + 0.30 * df["body_shape_quality"]
    )

    technicality_recovery = (
        0.08 * df["positioning_quality"]
        + 0.22 * df["timing_quality"]
        + 0.15 * df["movement_quality"]
        + 0.30 * df["reach_quality"]
        + 0.25 * df["body_shape_quality"]
    )

    df["technicality_score_pure"] = np.select(
        [
            df["technicality_profile"].eq("recovery"),
            df["technicality_profile"].eq("close_range"),
        ],
        [
            technicality_recovery,
            technicality_close,
        ],
        default=technicality_distance,
    )

    df["technicality_score_pure"] = (
        pd.Series(df["technicality_score_pure"], index=df.index)
        .clip(0.0, 1.0)
    )

    # Aktuell bleibt der öffentliche Technicality Score identisch zum Pure Score.
    df["technicality_score"] = df["technicality_score_pure"].copy()

    # ========================================================
    # DFL SAVE EVAL DEBUG ONLY
    # ========================================================

    if "save_evaluation" in df.columns:
        df["dfl_save_eval_score"] = df["save_evaluation"].apply(dfl_save_eval_to_score)
    else:
        df["dfl_save_eval_score"] = np.nan

    # ========================================================
    # ROUNDING / OUTPUT
    # ========================================================

    score_cols = [
        "xg_score",
        "ball_speed_score",
        "reaction_window_score",
        "placement_score",
        "shot_threat_base_score",
        "target_distance_score",
        "shot_threat_score",

        "keeper_grounded_at_shot",

        "positioning_error_quality",
        "hand_distance_quality",
        "foot_distance_quality",
        "any_limb_distance_quality",
        "relevant_limb_distance_quality",
        "hand_closing_quality",
        "foot_closing_quality",
        "nearest_limb_closing_quality",
        "limb_alignment_quality",
        "stretch_towards_ball_quality",
        "relative_stretch_quality",
        "lateral_velocity_quality",
        "forward_movement_quality",
        "movement_towards_ball_quality",
        "correct_side_quality",
        "limb_spread_quality",
        "body_spread_at_shot_quality",
        "body_expansion_quality",
        "body_expansion_rate_quality",
        "max_hand_spread_quality",
        "hand_spread_at_shot_quality",
        "stance_width_quality",
        "set_stability_quality",
        "reaction_latency_context_score",
        "pre_shot_stillness_quality",

        "positioning_quality",
        "timing_quality",
        "movement_quality",
        "reach_quality",
        "body_shape_quality",
        "technicality_score_pure",
        "technicality_score",
        "dfl_save_eval_score",
    ]

    for col in score_cols:
        if col in df.columns and df[col].dtype != bool:
            df[col] = pd.to_numeric(df[col], errors="coerce").round(3)

    df = df.sort_values("technicality_score", ascending=False).reset_index(drop=True)

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(OUTPUT_CSV, index=False)

    if "shot_result" in df.columns:
        saves = df[df["shot_result"].astype(str).str.lower().eq("savedshot")].copy()
        goals = df[df["shot_result"].astype(str).str.lower().eq("successfulshot")].copy()

        saves.to_csv(OUTPUT_SAVES_CSV, index=False)
        goals.to_csv(OUTPUT_GOALS_CSV, index=False)
    else:
        saves = pd.DataFrame()
        goals = pd.DataFrame()

    display_cols = [
        "match",
        "event_id",
        "shot_result",
        "save_evaluation",
        "technicality_profile",
        "keeper_grounded_at_shot",

        "shot_threat_base_score",
        "target_distance_score",
        "shot_threat_score",

        "positioning_quality",
        "timing_quality",
        "movement_quality",
        "reach_quality",
        "body_shape_quality",
        "technicality_score_pure",
        "technicality_score",
        "dfl_save_eval_score",
    ]

    available_display_cols = [c for c in display_cols if c in df.columns]

    print("\n=======================================================")
    print("TOP 10 TECHNICALITY OVERALL")
    print("=======================================================")
    print(df[available_display_cols].head(10).to_string(index=False))

    if not saves.empty:
        print("\n=======================================================")
        print("TOP 10 SAVES NACH TECHNICALITY")
        print("=======================================================")
        print(saves[available_display_cols].head(10).to_string(index=False))

    if not goals.empty:
        print("\n=======================================================")
        print("BOTTOM 10 GOALS NACH TECHNICALITY")
        print("=======================================================")
        print(goals[available_display_cols].tail(10).to_string(index=False))

    print("\nProfile Counts:")
    print(df["technicality_profile"].value_counts(dropna=False).to_string())

    print("\nGespeichert:")
    print(f"  {OUTPUT_CSV}")
    print(f"  {OUTPUT_SAVES_CSV}")
    print(f"  {OUTPUT_GOALS_CSV}")


if __name__ == "__main__":
    calculate_kpi()
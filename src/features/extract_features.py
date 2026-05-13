import os
import glob
import pickle
import traceback
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

SRC_DIR = Path(__file__).resolve().parents[1]
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from project_paths import (
    PROCESSED_DIR,
    FEATURES_CSV,
)

# ============================================================
# CONFIG
# ============================================================

PKL_DIR = PROCESSED_DIR / "skeleton_windows"
OUTPUT_CSV = FEATURES_CSV

FPS = 50.0
DT = 1.0 / FPS

METRIC_FRAMES_AFTER = 60          # 1.2s nach Schuss
BALL_SPEED_LOOKAHEAD = 8          # erste 8 Frames nach Schuss
FORWARD_FRAMES_AFTER = 20         # 0.4s
REACTION_SEARCH_FRAMES = 30       # 0.6s
PRE_SHOT_STABILITY_FRAMES = 20    # 0.4s vor Schuss

MIN_REACTION_WINDOW_S = 0.15

GOAL_X_NEG = -52.5
GOAL_X_POS = 52.5
GOAL_HALF_WIDTH = 3.66
GOAL_HEIGHT = 2.44


# ============================================================
# JOINT MAPPING
# ============================================================

JOINT_ID_MAP: Dict[str, List[Any]] = {
    "head": [2],              # nose als Kopf-Proxy
    "neck": [5],
    "pelvis": [12],

    "left_shoulder": [4],
    "right_shoulder": [6],
    "left_elbow": [7],
    "right_elbow": [8],
    "left_wrist": [9],
    "right_wrist": [10],

    "left_hip": [11],
    "right_hip": [13],
    "left_knee": [14],
    "right_knee": [15],
    "left_ankle": [16],
    "right_ankle": [17],
    "left_heel": [18],
    "left_toe": [19],
    "right_heel": [20],
    "right_toe": [21],
}


# ============================================================
# BASIC HELPERS
# ============================================================

def safe_float(val: Any) -> float:
    if val is None:
        return np.nan
    try:
        f_val = float(np.squeeze(val))
        return np.nan if math.isnan(f_val) else f_val
    except Exception:
        return np.nan


def is_valid_point(arr: Any) -> bool:
    return isinstance(arr, np.ndarray) and arr.shape == (3,) and np.all(np.isfinite(arr))


def valid_ball_point(p: Any) -> bool:
    return isinstance(p, np.ndarray) and p.shape == (3,) and np.all(np.isfinite(p))


def point_line_distance_2d(p: np.ndarray, p1: np.ndarray, p2: np.ndarray) -> float:
    if not (is_valid_point(p) and is_valid_point(p1) and is_valid_point(p2)):
        return np.nan

    p = np.array(p[:2], dtype=float)
    p1 = np.array(p1[:2], dtype=float)
    p2 = np.array(p2[:2], dtype=float)

    den = np.linalg.norm(p2 - p1)
    if den == 0:
        return np.nan

    return float(
        abs((p2[0] - p1[0]) * (p1[1] - p[1]) - (p1[0] - p[0]) * (p2[1] - p1[1])) / den
    )


def normalize_joint_name(raw_name: Any) -> Any:
    if raw_name is None:
        return None

    try:
        if str(raw_name).strip().lstrip("-").isdigit():
            return int(raw_name)
    except Exception:
        pass

    return str(raw_name)


def keypoint_to_point(kp: Dict[str, Any]) -> Optional[np.ndarray]:
    x = safe_float(kp.get("position_x"))
    y = safe_float(kp.get("position_y"))
    z = safe_float(kp.get("position_z"))

    arr = np.array([x, y, z], dtype=float)
    if is_valid_point(arr):
        return arr
    return None


def extract_points(keypoints: Any) -> List[Tuple[Any, np.ndarray]]:
    if keypoints is None:
        return []

    points = []
    for kp in keypoints:
        raw_name = kp.get("type", kp.get("name", kp.get("part", None)))
        name = normalize_joint_name(raw_name)
        point = keypoint_to_point(kp)
        if point is not None:
            points.append((name, point))

    return points


def get_joint_by_mapping(points: List[Tuple[Any, np.ndarray]], joint_key: str) -> Optional[np.ndarray]:
    wanted = set(JOINT_ID_MAP.get(joint_key, []))
    if not wanted:
        return None

    for name, p in points:
        if name in wanted:
            return p

    return None


def valid_points(points: List[Optional[np.ndarray]]) -> List[np.ndarray]:
    return [p for p in points if is_valid_point(p)]


def distance_between(a: Optional[np.ndarray], b: Optional[np.ndarray]) -> float:
    if not is_valid_point(a) or not is_valid_point(b):
        return np.nan
    return float(np.linalg.norm(a - b))


def lateral_distance_between(a: Optional[np.ndarray], b: Optional[np.ndarray]) -> float:
    if not is_valid_point(a) or not is_valid_point(b):
        return np.nan
    return float(abs(a[1] - b[1]))


def min_distance_to_points(ball_pos: np.ndarray, points: List[np.ndarray]) -> float:
    if not valid_ball_point(ball_pos):
        return np.nan

    dists = [
        float(np.linalg.norm(ball_pos - p))
        for p in points
        if is_valid_point(p)
    ]

    if not dists:
        return np.nan

    return float(np.nanmin(dists))


def geometry_fallback(points: List[Tuple[Any, np.ndarray]]) -> Dict[str, Any]:
    if not points:
        return {
            "pelvis": None,
            "head": None,
            "feet": [],
            "hands": [],
            "hands_or_extreme_limbs": [],
            "used_fallback": True,
        }

    arr = np.array([p for _, p in points], dtype=float)

    center = np.median(arr, axis=0)
    head = arr[np.argmax(arr[:, 2])]

    feet_count = min(4, len(arr))
    feet_idx = np.argsort(arr[:, 2])[:feet_count]
    feet = [arr[i] for i in feet_idx]

    dists = np.linalg.norm(arr - center, axis=1)
    limb_count = min(8, len(arr))
    limb_idx = np.argsort(dists)[-limb_count:]
    limbs = [arr[i] for i in limb_idx]

    return {
        "pelvis": center,
        "head": head,
        "feet": feet,
        "hands": [],
        "hands_or_extreme_limbs": limbs,
        "used_fallback": True,
    }


def get_body_parts(keypoints: Any) -> Dict[str, Any]:
    points = extract_points(keypoints)
    if not points:
        return {
            "pelvis": None,
            "head": None,

            "left_shoulder": None,
            "right_shoulder": None,
            "left_hip": None,
            "right_hip": None,

            "left_wrist": None,
            "right_wrist": None,
            "left_ankle": None,
            "right_ankle": None,
            "left_heel": None,
            "left_toe": None,
            "right_heel": None,
            "right_toe": None,

            "hands": [],
            "feet": [],
            "relevant_limbs": [],
            "all_extremities": [],

            "used_fallback": True,
            "num_points": 0,
        }

    pelvis = get_joint_by_mapping(points, "pelvis")
    head = get_joint_by_mapping(points, "head")

    left_shoulder = get_joint_by_mapping(points, "left_shoulder")
    right_shoulder = get_joint_by_mapping(points, "right_shoulder")
    left_hip = get_joint_by_mapping(points, "left_hip")
    right_hip = get_joint_by_mapping(points, "right_hip")

    left_wrist = get_joint_by_mapping(points, "left_wrist")
    right_wrist = get_joint_by_mapping(points, "right_wrist")
    left_ankle = get_joint_by_mapping(points, "left_ankle")
    right_ankle = get_joint_by_mapping(points, "right_ankle")
    left_heel = get_joint_by_mapping(points, "left_heel")
    left_toe = get_joint_by_mapping(points, "left_toe")
    right_heel = get_joint_by_mapping(points, "right_heel")
    right_toe = get_joint_by_mapping(points, "right_toe")

    hands = valid_points([left_wrist, right_wrist])

    feet = valid_points([
        left_ankle,
        right_ankle,
        left_heel,
        left_toe,
        right_heel,
        right_toe,
    ])

    relevant_limbs = valid_points([
        left_wrist,
        right_wrist,
        left_ankle,
        right_ankle,
    ])

    all_extremities = valid_points([
        left_wrist,
        right_wrist,
        left_ankle,
        right_ankle,
        left_heel,
        left_toe,
        right_heel,
        right_toe,
    ])

    if is_valid_point(pelvis) and len(relevant_limbs) >= 2:
        return {
            "pelvis": pelvis,
            "head": head,

            "left_shoulder": left_shoulder,
            "right_shoulder": right_shoulder,
            "left_hip": left_hip,
            "right_hip": right_hip,

            "left_wrist": left_wrist,
            "right_wrist": right_wrist,
            "left_ankle": left_ankle,
            "right_ankle": right_ankle,
            "left_heel": left_heel,
            "left_toe": left_toe,
            "right_heel": right_heel,
            "right_toe": right_toe,

            "hands": hands,
            "feet": feet,
            "relevant_limbs": relevant_limbs,
            "all_extremities": all_extremities,

            "used_fallback": False,
            "num_points": len(points),
        }

    fb = geometry_fallback(points)
    return {
        "pelvis": fb["pelvis"],
        "head": fb["head"],

        "left_shoulder": None,
        "right_shoulder": None,
        "left_hip": None,
        "right_hip": None,

        "left_wrist": None,
        "right_wrist": None,
        "left_ankle": None,
        "right_ankle": None,
        "left_heel": None,
        "left_toe": None,
        "right_heel": None,
        "right_toe": None,

        "hands": fb["hands"],
        "feet": fb["feet"],
        "relevant_limbs": fb["hands_or_extreme_limbs"],
        "all_extremities": fb["hands_or_extreme_limbs"],

        "used_fallback": True,
        "num_points": len(points),
    }


def get_ball_array(frames: List[Dict[str, Any]]) -> np.ndarray:
    ball = []
    for fr in frames:
        bx = safe_float(fr.get("ball_x"))
        by = safe_float(fr.get("ball_y"))
        bz = safe_float(fr.get("ball_z"))
        ball.append([bx, by, bz])
    return np.array(ball, dtype=float)


def get_metric_indices(frames: List[Dict[str, Any]], synced_idx: int) -> List[int]:
    end_idx = min(len(frames), synced_idx + METRIC_FRAMES_AFTER + 1)
    return list(range(synced_idx, end_idx))


def defended_goal_from_gk_x(gk_x: float) -> float:
    return GOAL_X_NEG if gk_x < 0 else GOAL_X_POS


def median_ball_velocity(ball_3d: np.ndarray, start_idx: int, lookahead: int) -> Tuple[float, np.ndarray]:
    velocities = []
    end_idx = min(start_idx + lookahead, len(ball_3d) - 1)

    for i in range(start_idx, end_idx):
        p0 = ball_3d[i]
        p1 = ball_3d[i + 1]

        if valid_ball_point(p0) and valid_ball_point(p1):
            v = (p1 - p0) / DT
            speed = np.linalg.norm(v)

            if np.isfinite(speed) and 0.5 <= speed <= 45.0:
                velocities.append(v)

    if not velocities:
        return np.nan, np.array([np.nan, np.nan, np.nan])

    vel_arr = np.array(velocities)
    median_v = np.median(vel_arr, axis=0)
    median_speed = float(np.linalg.norm(median_v))

    return median_speed, median_v


def get_pelvis_series(frames: List[Dict[str, Any]]) -> List[Optional[np.ndarray]]:
    pelvis_series = []
    for fr in frames:
        body = get_body_parts(fr.get("keypoints", []))
        pelvis_series.append(body["pelvis"])
    return pelvis_series


def closest_limb_distance(body: Dict[str, Any], ball_pos: np.ndarray) -> float:
    return min_distance_to_points(ball_pos, body["relevant_limbs"])


def body_spread_area(body: Dict[str, Any]) -> float:
    points = []

    if is_valid_point(body["head"]):
        points.append(body["head"])

    for p in body["relevant_limbs"]:
        if is_valid_point(p):
            points.append(p)

    if len(points) < 3:
        return np.nan

    arr = np.array(points)
    lateral_width = float(np.nanmax(arr[:, 1]) - np.nanmin(arr[:, 1]))
    vertical_height = float(np.nanmax(arr[:, 2]) - np.nanmin(arr[:, 2]))

    area = lateral_width * vertical_height
    return area if np.isfinite(area) else np.nan


# ============================================================
# FEATURE HELPERS
# ============================================================

def estimate_goal_line_intersection(ball_f0: np.ndarray, ball_velocity: np.ndarray, goal_x: float) -> Dict[str, float]:
    out = {
        "projected_goal_y": np.nan,
        "projected_goal_z": np.nan,
        "projected_goal_center_distance": np.nan,
        "projected_inside_goal_frame": np.nan,
    }

    if not valid_ball_point(ball_f0) or not valid_ball_point(ball_velocity):
        return out

    vx = ball_velocity[0]
    if not np.isfinite(vx) or abs(vx) < 0.1:
        return out

    t = (goal_x - ball_f0[0]) / vx

    if not np.isfinite(t) or t <= 0 or t > 3.0:
        return out

    projected = ball_f0 + ball_velocity * t
    y = projected[1]
    z = projected[2]

    out["projected_goal_y"] = float(y)
    out["projected_goal_z"] = float(z)

    center_dist = math.sqrt((y - 0.0) ** 2 + (z - GOAL_HEIGHT / 2) ** 2)
    out["projected_goal_center_distance"] = float(center_dist)

    inside = abs(y) <= GOAL_HALF_WIDTH and 0.0 <= z <= GOAL_HEIGHT
    out["projected_inside_goal_frame"] = float(inside)

    return out


def calculate_reaction_latency(
    frames: List[Dict[str, Any]],
    synced_idx: int,
    pelvis_f0: np.ndarray,
) -> Tuple[float, float]:
    pelvis_series = get_pelvis_series(frames)

    pre_start = max(1, synced_idx - PRE_SHOT_STABILITY_FRAMES)
    pre_speeds = []

    for i in range(pre_start, synced_idx):
        p0 = pelvis_series[i - 1]
        p1 = pelvis_series[i]

        if is_valid_point(p0) and is_valid_point(p1):
            v = np.linalg.norm(p1[:2] - p0[:2]) / DT
            if np.isfinite(v) and v <= 12.0:
                pre_speeds.append(v)

    baseline = np.median(pre_speeds) if pre_speeds else 0.0
    threshold = max(0.8, baseline + 0.6)

    search_end = min(len(frames), synced_idx + REACTION_SEARCH_FRAMES + 1)
    post_speeds = []
    latency_s = np.nan

    for i in range(synced_idx + 1, search_end):
        p0 = pelvis_series[i - 1]
        p1 = pelvis_series[i]

        if is_valid_point(p0) and is_valid_point(p1):
            v = np.linalg.norm(p1[:2] - p0[:2]) / DT
            if np.isfinite(v) and v <= 12.0:
                post_speeds.append(v)

                if np.isnan(latency_s) and v >= threshold:
                    latency_s = (i - synced_idx) / FPS

    max_early_speed = float(np.max(post_speeds)) if post_speeds else np.nan

    return latency_s, max_early_speed


def calculate_directional_movement_features(
    frames: List[Dict[str, Any]],
    ball_3d: np.ndarray,
    synced_idx: int,
    pelvis_f0: np.ndarray,
) -> Dict[str, float]:
    out = {
        "movement_towards_ball_m": np.nan,
        "movement_towards_ball_speed_ms": np.nan,
        "correct_side_movement": np.nan,
        "lateral_displacement_m": np.nan,
    }

    ball_f0 = ball_3d[synced_idx]
    if not valid_ball_point(ball_f0) or not is_valid_point(pelvis_f0):
        return out

    vec_to_ball = ball_f0[:2] - pelvis_f0[:2]
    norm = np.linalg.norm(vec_to_ball)

    if norm <= 0:
        return out

    unit_to_ball = vec_to_ball / norm
    target_side = np.sign(ball_f0[1] - pelvis_f0[1])

    pelvis_series = get_pelvis_series(frames)
    end_idx = min(len(frames), synced_idx + FORWARD_FRAMES_AFTER + 1)

    best_proj = 0.0
    best_speed = 0.0
    lateral_disp = 0.0

    for i in range(synced_idx + 1, end_idx):
        p = pelvis_series[i]
        if not is_valid_point(p):
            continue

        move = p[:2] - pelvis_f0[:2]
        proj = float(np.dot(move, unit_to_ball))

        if proj > best_proj:
            best_proj = proj
            best_speed = proj / ((i - synced_idx) / FPS)

        lateral_disp = float(p[1] - pelvis_f0[1])

    movement_side = np.sign(lateral_disp)
    correct_side = float(target_side == movement_side) if target_side != 0 and movement_side != 0 else np.nan

    out["movement_towards_ball_m"] = best_proj
    out["movement_towards_ball_speed_ms"] = best_speed
    out["correct_side_movement"] = correct_side
    out["lateral_displacement_m"] = lateral_disp

    return out


def calculate_group_distance_dynamics(times: List[float], dists: List[float]) -> Dict[str, float]:
    out = {
        "min_distance_m": np.nan,
        "time_to_min_distance_s": np.nan,
        "closing_speed_ms": np.nan,
    }

    clean = [
        (float(t), float(d))
        for t, d in zip(times, dists)
        if np.isfinite(t) and np.isfinite(d)
    ]

    if not clean:
        return out

    t_arr = np.array([x[0] for x in clean], dtype=float)
    d_arr = np.array([x[1] for x in clean], dtype=float)

    min_idx = int(np.argmin(d_arr))
    out["min_distance_m"] = float(d_arr[min_idx])
    out["time_to_min_distance_s"] = float(t_arr[min_idx])

    if len(d_arr) >= 5:
        start_d = float(np.nanmedian(d_arr[:3]))
        end_idx = min(15, len(d_arr))
        end_d = float(np.nanmin(d_arr[:end_idx]))
        t_span = max(float(t_arr[end_idx - 1] - t_arr[0]), DT)

        closing_speed = (start_d - end_d) / t_span
        out["closing_speed_ms"] = float(max(0.0, closing_speed))

    return out


def calculate_limb_ball_dynamics(
    frames: List[Dict[str, Any]],
    ball_3d: np.ndarray,
    synced_idx: int,
) -> Dict[str, float]:
    out = {
        "min_relevant_limb_ball_distance_m": np.nan,
        "limb_to_ball_closing_speed_ms": np.nan,
        "time_to_min_limb_distance_s": np.nan,

        "min_hand_ball_distance_m": np.nan,
        "min_foot_ball_distance_m": np.nan,
        "min_any_limb_ball_distance_m": np.nan,
        "hand_to_ball_closing_speed_ms": np.nan,
        "foot_to_ball_closing_speed_ms": np.nan,
        "nearest_limb_speed_towards_ball_ms": np.nan,
        "time_to_best_hand_distance_s": np.nan,
        "time_to_best_foot_distance_s": np.nan,
    }

    metric_indices = get_metric_indices(frames, synced_idx)

    rel_times = []
    relevant_dists = []
    hand_dists = []
    foot_dists = []
    any_dists = []

    for idx in metric_indices:
        body = get_body_parts(frames[idx].get("keypoints", []))
        ball_pos = ball_3d[idx]
        rel_time = (idx - synced_idx) / FPS

        rel_times.append(rel_time)
        relevant_dists.append(min_distance_to_points(ball_pos, body["relevant_limbs"]))
        hand_dists.append(min_distance_to_points(ball_pos, body["hands"]))
        foot_dists.append(min_distance_to_points(ball_pos, body["feet"]))

        any_points = body["all_extremities"]
        if not any_points:
            any_points = body["relevant_limbs"]
        any_dists.append(min_distance_to_points(ball_pos, any_points))

    relevant_dyn = calculate_group_distance_dynamics(rel_times, relevant_dists)
    hand_dyn = calculate_group_distance_dynamics(rel_times, hand_dists)
    foot_dyn = calculate_group_distance_dynamics(rel_times, foot_dists)
    any_dyn = calculate_group_distance_dynamics(rel_times, any_dists)

    out["min_relevant_limb_ball_distance_m"] = relevant_dyn["min_distance_m"]
    out["time_to_min_limb_distance_s"] = relevant_dyn["time_to_min_distance_s"]
    out["limb_to_ball_closing_speed_ms"] = relevant_dyn["closing_speed_ms"]

    out["min_hand_ball_distance_m"] = hand_dyn["min_distance_m"]
    out["hand_to_ball_closing_speed_ms"] = hand_dyn["closing_speed_ms"]
    out["time_to_best_hand_distance_s"] = hand_dyn["time_to_min_distance_s"]

    out["min_foot_ball_distance_m"] = foot_dyn["min_distance_m"]
    out["foot_to_ball_closing_speed_ms"] = foot_dyn["closing_speed_ms"]
    out["time_to_best_foot_distance_s"] = foot_dyn["time_to_min_distance_s"]

    out["min_any_limb_ball_distance_m"] = any_dyn["min_distance_m"]

    closing_candidates = [
        relevant_dyn["closing_speed_ms"],
        hand_dyn["closing_speed_ms"],
        foot_dyn["closing_speed_ms"],
        any_dyn["closing_speed_ms"],
    ]
    closing_candidates = [x for x in closing_candidates if np.isfinite(x)]

    if closing_candidates:
        out["nearest_limb_speed_towards_ball_ms"] = float(np.max(closing_candidates))

    return out


def calculate_body_expansion_features(
    frames: List[Dict[str, Any]],
    synced_idx: int,
) -> Dict[str, float]:
    out = {
        "body_spread_area_at_shot_m2": np.nan,
        "limb_spread_area_proxy_m2": np.nan,
        "body_expansion_delta_m2": np.nan,
        "time_to_max_body_spread_s": np.nan,
        "body_expansion_rate_m2s": np.nan,
    }

    f0_body = get_body_parts(frames[synced_idx].get("keypoints", []))
    area_f0 = body_spread_area(f0_body)
    out["body_spread_area_at_shot_m2"] = area_f0

    max_area = np.nan
    time_to_max = np.nan

    for idx in get_metric_indices(frames, synced_idx):
        body = get_body_parts(frames[idx].get("keypoints", []))
        area = body_spread_area(body)

        if np.isfinite(area):
            if not np.isfinite(max_area) or area > max_area:
                max_area = area
                time_to_max = (idx - synced_idx) / FPS

    out["limb_spread_area_proxy_m2"] = max_area
    out["time_to_max_body_spread_s"] = time_to_max

    if np.isfinite(area_f0) and np.isfinite(max_area):
        delta = max_area - area_f0
        out["body_expansion_delta_m2"] = delta

        if np.isfinite(time_to_max) and time_to_max > 0:
            out["body_expansion_rate_m2s"] = delta / time_to_max

    return out


def calculate_shape_at_shot_features(
    frames: List[Dict[str, Any]],
    synced_idx: int,
) -> Dict[str, float]:
    out = {
        "stance_width_at_shot_m": np.nan,
        "hand_spread_at_shot_m": np.nan,
        "max_hand_spread_m": np.nan,
        "hip_height_at_shot_m": np.nan,
        "shoulder_width_at_shot_m": np.nan,
    }

    body_f0 = get_body_parts(frames[synced_idx].get("keypoints", []))

    # Stance: primär Knöchelbreite, fallback Fußpunkte-Lateralspanne.
    stance = lateral_distance_between(body_f0["left_ankle"], body_f0["right_ankle"])
    if not np.isfinite(stance) and len(body_f0["feet"]) >= 2:
        feet_arr = np.array(body_f0["feet"], dtype=float)
        stance = float(np.nanmax(feet_arr[:, 1]) - np.nanmin(feet_arr[:, 1]))
    out["stance_width_at_shot_m"] = stance

    # Hand spread: Distanz zwischen beiden Handgelenken.
    out["hand_spread_at_shot_m"] = distance_between(
        body_f0["left_wrist"],
        body_f0["right_wrist"],
    )

    # Shoulder width: Distanz zwischen Schultern.
    out["shoulder_width_at_shot_m"] = distance_between(
        body_f0["left_shoulder"],
        body_f0["right_shoulder"],
    )

    # Hip height: bevorzugt mittlere Hüfthöhe, sonst Pelvis-Z.
    hip_points = valid_points([body_f0["left_hip"], body_f0["right_hip"]])
    if hip_points:
        out["hip_height_at_shot_m"] = float(np.mean([p[2] for p in hip_points]))
    elif is_valid_point(body_f0["pelvis"]):
        out["hip_height_at_shot_m"] = float(body_f0["pelvis"][2])

    # Max hand spread nach Schuss.
    max_hand_spread = np.nan

    for idx in get_metric_indices(frames, synced_idx):
        body = get_body_parts(frames[idx].get("keypoints", []))
        hand_spread = distance_between(body["left_wrist"], body["right_wrist"])

        if np.isfinite(hand_spread):
            if not np.isfinite(max_hand_spread) or hand_spread > max_hand_spread:
                max_hand_spread = hand_spread

    out["max_hand_spread_m"] = max_hand_spread

    return out


def calculate_set_position_stability(
    frames: List[Dict[str, Any]],
    synced_idx: int,
) -> Dict[str, float]:
    out = {
        "pre_shot_pelvis_speed_ms": np.nan,
        "set_position_stability_score_raw": np.nan,
    }

    pelvis_series = get_pelvis_series(frames)

    start = max(1, synced_idx - PRE_SHOT_STABILITY_FRAMES)
    speeds = []

    for i in range(start, synced_idx):
        p0 = pelvis_series[i - 1]
        p1 = pelvis_series[i]

        if is_valid_point(p0) and is_valid_point(p1):
            v = np.linalg.norm(p1[:2] - p0[:2]) / DT
            if np.isfinite(v) and v <= 12.0:
                speeds.append(v)

    if not speeds:
        return out

    med_speed = float(np.median(speeds))
    out["pre_shot_pelvis_speed_ms"] = med_speed
    out["set_position_stability_score_raw"] = float(1.0 - np.clip(med_speed / 3.0, 0.0, 1.0))

    return out


def calculate_ball_oriented_limb_features(
    frames: List[Dict[str, Any]],
    ball_3d: np.ndarray,
    synced_idx: int,
) -> Dict[str, float]:
    """
    Misst, ob eine Extremität wirklich in Richtung Ball ausgerichtet ist.
    """
    out = {
        "limb_ball_alignment": np.nan,
        "stretch_towards_ball_m": np.nan,
        "time_to_best_limb_alignment_s": np.nan,
    }

    best_alignment = -999.0
    best_stretch_towards_ball = 0.0
    best_time = np.nan

    for idx in get_metric_indices(frames, synced_idx):
        body = get_body_parts(frames[idx].get("keypoints", []))
        pelvis = body["pelvis"]
        limbs = body["relevant_limbs"]
        ball_pos = ball_3d[idx]

        if not is_valid_point(pelvis) or not valid_ball_point(ball_pos):
            continue

        vec_ball = ball_pos - pelvis
        norm_ball = np.linalg.norm(vec_ball)

        if not np.isfinite(norm_ball) or norm_ball <= 0:
            continue

        unit_ball = vec_ball / norm_ball

        for limb in limbs:
            if not is_valid_point(limb):
                continue

            vec_limb = limb - pelvis
            limb_len = np.linalg.norm(vec_limb)

            if not np.isfinite(limb_len) or limb_len <= 0:
                continue

            unit_limb = vec_limb / limb_len

            alignment = float(np.dot(unit_limb, unit_ball))
            alignment = float(np.clip(alignment, -1.0, 1.0))

            stretch_towards_ball = limb_len * max(alignment, 0.0)

            if alignment > best_alignment:
                best_alignment = alignment
                best_time = (idx - synced_idx) / FPS

            if stretch_towards_ball > best_stretch_towards_ball:
                best_stretch_towards_ball = stretch_towards_ball

    if best_alignment > -999.0:
        out["limb_ball_alignment"] = best_alignment
        out["stretch_towards_ball_m"] = best_stretch_towards_ball
        out["time_to_best_limb_alignment_s"] = best_time

    return out


# ============================================================
# MAIN EVENT PROCESSING
# ============================================================

def process_event(filepath: str) -> Optional[Dict[str, Any]]:
    with open(filepath, "rb") as f:
        data = pickle.load(f)

    frames = data.get("frames", [])
    if not frames:
        return None

    synced_idx = None
    for i, fr in enumerate(frames):
        if fr.get("rel_frame") == 0:
            synced_idx = i
            break

    if synced_idx is None:
        return None

    ball_3d = get_ball_array(frames)

    f0_body = get_body_parts(frames[synced_idx].get("keypoints", []))
    pelvis_f0 = f0_body["pelvis"]

    if not is_valid_point(pelvis_f0):
        return None

    ball_f0 = ball_3d[synced_idx]
    if not valid_ball_point(ball_f0):
        return None

    metadata = data.get("metadata", {})

    xg = safe_float(metadata.get("xG", np.nan))
    distance_to_goal = safe_float(metadata.get("distance_to_goal", metadata.get("DistanceToGoal", np.nan)))
    angle_to_goal = safe_float(metadata.get("angle_to_goal", metadata.get("AngleToGoal", np.nan)))
    pressure_on_player = safe_float(metadata.get("pressure_on_player", metadata.get("PressureOnPlayer", np.nan)))
    player_speed = safe_float(metadata.get("player_speed", metadata.get("PlayerSpeed", np.nan)))
    distance_gk_to_goal = safe_float(metadata.get("distance_gk_to_goal", metadata.get("DistanceGoalkeeperToGoal", np.nan)))

    shot_result = metadata.get("shot_result", metadata.get("ShotResult", None))
    save_evaluation = metadata.get("save_evaluation", metadata.get("SaveEvaluation", None))
    save_type = metadata.get("save_type", metadata.get("SaveType", None))
    event_id = str(data.get("event_id", metadata.get("event_id", "unknown")))

    # --------------------------------------------------------
    # Shot Threat features
    # --------------------------------------------------------

    ball_speed_ms, ball_velocity = median_ball_velocity(ball_3d, synced_idx, BALL_SPEED_LOOKAHEAD)
    ball_speed_kmh = ball_speed_ms * 3.6 if np.isfinite(ball_speed_ms) else np.nan

    ball_vx_ms = float(ball_velocity[0]) if np.isfinite(ball_velocity[0]) else np.nan
    ball_vy_ms = float(ball_velocity[1]) if np.isfinite(ball_velocity[1]) else np.nan
    ball_vz_ms = float(ball_velocity[2]) if np.isfinite(ball_velocity[2]) else np.nan

    ball_lateral_speed_ms = abs(ball_vy_ms) if np.isfinite(ball_vy_ms) else np.nan
    ball_vertical_speed_ms = abs(ball_vz_ms) if np.isfinite(ball_vz_ms) else np.nan

    dist_ball_gk = float(np.linalg.norm(ball_f0 - pelvis_f0))

    if np.isfinite(ball_speed_ms) and ball_speed_ms > 0:
        reaction_window_s = dist_ball_gk / ball_speed_ms
        reaction_pressure_raw = 1.0 / max(reaction_window_s, MIN_REACTION_WINDOW_S)
    else:
        reaction_window_s = np.nan
        reaction_pressure_raw = np.nan

    is_close_range = dist_ball_gk < 7.0

    goal_x = defended_goal_from_gk_x(float(pelvis_f0[0]))
    goal_center = np.array([goal_x, 0.0, 0.0], dtype=float)

    placement = estimate_goal_line_intersection(ball_f0, ball_velocity, goal_x)

    ball_height_at_shot_m = float(ball_f0[2])
    ball_lateral_offset_from_gk_m = abs(float(ball_f0[1] - pelvis_f0[1]))
    ball_vertical_offset_from_gk_m = abs(float(ball_f0[2] - pelvis_f0[2]))

    if np.isfinite(ball_speed_ms) and ball_speed_ms > 0 and np.isfinite(ball_vx_ms):
        ball_directness_to_goal = abs(ball_vx_ms) / ball_speed_ms
    else:
        ball_directness_to_goal = np.nan

    # --------------------------------------------------------
    # Technicality base features
    # --------------------------------------------------------

    positioning_error = point_line_distance_2d(pelvis_f0, ball_f0, goal_center)

    metric_indices = get_metric_indices(frames, synced_idx)

    max_stretch = np.nan
    time_to_max_stretch_s = np.nan
    body_height_candidates = []
    y_vels = []
    fallback_count = 0
    valid_body_frames = 0

    prev_pelvis = None

    for idx in metric_indices:
        fr = frames[idx]
        body = get_body_parts(fr.get("keypoints", []))
        pelvis = body["pelvis"]
        head = body["head"]
        limbs = body["relevant_limbs"]
        feet = body["feet"]

        if body["used_fallback"]:
            fallback_count += 1

        if not is_valid_point(pelvis):
            continue

        valid_body_frames += 1

        for limb in limbs:
            if is_valid_point(limb):
                stretch = float(np.linalg.norm(limb - pelvis))
                if np.isfinite(stretch):
                    if not np.isfinite(max_stretch) or stretch > max_stretch:
                        max_stretch = stretch
                        time_to_max_stretch_s = (idx - synced_idx) / FPS

        if is_valid_point(head) and feet:
            for foot in feet:
                if is_valid_point(foot):
                    h = float(np.linalg.norm(head - foot))
                    if np.isfinite(h) and 0.8 <= h <= 2.5:
                        body_height_candidates.append(h)

        if prev_pelvis is not None and is_valid_point(prev_pelvis):
            v_y = abs(float(pelvis[1] - prev_pelvis[1])) / DT
            if np.isfinite(v_y) and v_y <= 15.0:
                y_vels.append(v_y)

        prev_pelvis = pelvis

    body_height = float(np.percentile(body_height_candidates, 95)) if body_height_candidates else np.nan

    if np.isfinite(max_stretch) and np.isfinite(body_height) and body_height > 0:
        relative_max_stretch = max_stretch / body_height
    else:
        relative_max_stretch = np.nan

    if len(y_vels) >= 3:
        y_vels_smooth = np.convolve(y_vels, np.ones(3) / 3, mode="valid")
        peak_lateral_vel = float(np.max(y_vels_smooth))
    elif y_vels:
        peak_lateral_vel = float(np.max(y_vels))
    else:
        peak_lateral_vel = np.nan

    movement_features = calculate_directional_movement_features(frames, ball_3d, synced_idx, pelvis_f0)
    limb_dynamics = calculate_limb_ball_dynamics(frames, ball_3d, synced_idx)
    body_expansion = calculate_body_expansion_features(frames, synced_idx)
    shape_features = calculate_shape_at_shot_features(frames, synced_idx)
    stability = calculate_set_position_stability(frames, synced_idx)
    reaction_latency_s, max_early_pelvis_speed_ms = calculate_reaction_latency(frames, synced_idx, pelvis_f0)
    ball_oriented_limb = calculate_ball_oriented_limb_features(frames, ball_3d, synced_idx)

    # --------------------------------------------------------
    # Quality/debug
    # --------------------------------------------------------

    fallback_ratio = fallback_count / max(len(metric_indices), 1)
    valid_body_ratio = valid_body_frames / max(len(metric_indices), 1)

    quality_flags = []
    if fallback_ratio > 0.8:
        quality_flags.append("fallback_joints")
    if valid_body_ratio < 0.7:
        quality_flags.append("low_body_frames")
    if not np.isfinite(ball_speed_ms):
        quality_flags.append("invalid_ball_speed")
    if np.isfinite(ball_speed_kmh) and ball_speed_kmh > 160:
        quality_flags.append("ball_speed_outlier")
    if (
        np.isfinite(limb_dynamics["min_relevant_limb_ball_distance_m"])
        and limb_dynamics["min_relevant_limb_ball_distance_m"] > 8
    ):
        quality_flags.append("limb_ball_far")

    # --------------------------------------------------------
    # Output
    # --------------------------------------------------------

    return {
        "match": str(data.get("match", metadata.get("match", "unknown"))),
        "event_id": event_id,
        "shot_result": shot_result,
        "save_evaluation": save_evaluation,
        "save_type": save_type,

        # Existing metadata / event context
        "xG": round(xg, 4) if np.isfinite(xg) else np.nan,
        "distance_to_goal": round(distance_to_goal, 3) if np.isfinite(distance_to_goal) else np.nan,
        "angle_to_goal": round(angle_to_goal, 3) if np.isfinite(angle_to_goal) else np.nan,
        "pressure_on_player": round(pressure_on_player, 3) if np.isfinite(pressure_on_player) else np.nan,
        "player_speed": round(player_speed, 3) if np.isfinite(player_speed) else np.nan,
        "distance_gk_to_goal": round(distance_gk_to_goal, 3) if np.isfinite(distance_gk_to_goal) else np.nan,

        # Shot Threat raw
        "dist_ball_gk_m": round(dist_ball_gk, 3),
        "is_close_range": bool(is_close_range),
        "ball_speed_ms": round(ball_speed_ms, 3) if np.isfinite(ball_speed_ms) else np.nan,
        "ball_speed_kmh": round(ball_speed_kmh, 1) if np.isfinite(ball_speed_kmh) else np.nan,
        "ball_vx_ms": round(ball_vx_ms, 3) if np.isfinite(ball_vx_ms) else np.nan,
        "ball_vy_ms": round(ball_vy_ms, 3) if np.isfinite(ball_vy_ms) else np.nan,
        "ball_vz_ms": round(ball_vz_ms, 3) if np.isfinite(ball_vz_ms) else np.nan,
        "ball_lateral_speed_ms": round(ball_lateral_speed_ms, 3) if np.isfinite(ball_lateral_speed_ms) else np.nan,
        "ball_vertical_speed_ms": round(ball_vertical_speed_ms, 3) if np.isfinite(ball_vertical_speed_ms) else np.nan,
        "ball_directness_to_goal": round(ball_directness_to_goal, 3) if np.isfinite(ball_directness_to_goal) else np.nan,
        "reaction_window_s": round(reaction_window_s, 3) if np.isfinite(reaction_window_s) else np.nan,
        "reaction_pressure_raw": round(reaction_pressure_raw, 3) if np.isfinite(reaction_pressure_raw) else np.nan,
        "ball_height_at_shot_m": round(ball_height_at_shot_m, 3) if np.isfinite(ball_height_at_shot_m) else np.nan,
        "ball_lateral_offset_from_gk_m": round(ball_lateral_offset_from_gk_m, 3),
        "ball_vertical_offset_from_gk_m": round(ball_vertical_offset_from_gk_m, 3),
        "projected_goal_y": round(placement["projected_goal_y"], 3) if np.isfinite(placement["projected_goal_y"]) else np.nan,
        "projected_goal_z": round(placement["projected_goal_z"], 3) if np.isfinite(placement["projected_goal_z"]) else np.nan,
        "projected_goal_center_distance": round(placement["projected_goal_center_distance"], 3) if np.isfinite(placement["projected_goal_center_distance"]) else np.nan,
        "projected_inside_goal_frame": placement["projected_inside_goal_frame"],

        # Technicality raw - existing
        "positioning_error_m": round(positioning_error, 3) if np.isfinite(positioning_error) else np.nan,
        "min_relevant_limb_ball_distance_m": round(limb_dynamics["min_relevant_limb_ball_distance_m"], 3) if np.isfinite(limb_dynamics["min_relevant_limb_ball_distance_m"]) else np.nan,
        "body_height_proxy_m": round(body_height, 3) if np.isfinite(body_height) else np.nan,
        "relative_max_stretch": round(relative_max_stretch, 3) if np.isfinite(relative_max_stretch) else np.nan,
        "time_to_max_stretch_s": round(time_to_max_stretch_s, 3) if np.isfinite(time_to_max_stretch_s) else np.nan,
        "peak_lateral_velocity_ms": round(peak_lateral_vel, 3) if np.isfinite(peak_lateral_vel) else np.nan,
        "limb_spread_area_proxy_m2": round(body_expansion["limb_spread_area_proxy_m2"], 3) if np.isfinite(body_expansion["limb_spread_area_proxy_m2"]) else np.nan,
        "body_spread_area_at_shot_m2": round(body_expansion["body_spread_area_at_shot_m2"], 3) if np.isfinite(body_expansion["body_spread_area_at_shot_m2"]) else np.nan,
        "body_expansion_delta_m2": round(body_expansion["body_expansion_delta_m2"], 3) if np.isfinite(body_expansion["body_expansion_delta_m2"]) else np.nan,
        "time_to_max_body_spread_s": round(body_expansion["time_to_max_body_spread_s"], 3) if np.isfinite(body_expansion["time_to_max_body_spread_s"]) else np.nan,
        "body_expansion_rate_m2s": round(body_expansion["body_expansion_rate_m2s"], 3) if np.isfinite(body_expansion["body_expansion_rate_m2s"]) else np.nan,
        "forward_movement_m": round(movement_features["movement_towards_ball_m"], 3) if np.isfinite(movement_features["movement_towards_ball_m"]) else np.nan,
        "movement_towards_ball_speed_ms": round(movement_features["movement_towards_ball_speed_ms"], 3) if np.isfinite(movement_features["movement_towards_ball_speed_ms"]) else np.nan,
        "correct_side_movement": movement_features["correct_side_movement"],
        "lateral_displacement_m": round(movement_features["lateral_displacement_m"], 3) if np.isfinite(movement_features["lateral_displacement_m"]) else np.nan,
        "limb_to_ball_closing_speed_ms": round(limb_dynamics["limb_to_ball_closing_speed_ms"], 3) if np.isfinite(limb_dynamics["limb_to_ball_closing_speed_ms"]) else np.nan,
        "time_to_min_limb_distance_s": round(limb_dynamics["time_to_min_limb_distance_s"], 3) if np.isfinite(limb_dynamics["time_to_min_limb_distance_s"]) else np.nan,
        "reaction_latency_s": round(reaction_latency_s, 3) if np.isfinite(reaction_latency_s) else np.nan,
        "max_early_pelvis_speed_ms": round(max_early_pelvis_speed_ms, 3) if np.isfinite(max_early_pelvis_speed_ms) else np.nan,
        "pre_shot_pelvis_speed_ms": round(stability["pre_shot_pelvis_speed_ms"], 3) if np.isfinite(stability["pre_shot_pelvis_speed_ms"]) else np.nan,
        "set_position_stability_score_raw": round(stability["set_position_stability_score_raw"], 3) if np.isfinite(stability["set_position_stability_score_raw"]) else np.nan,
        "limb_ball_alignment": round(ball_oriented_limb["limb_ball_alignment"], 3) if np.isfinite(ball_oriented_limb["limb_ball_alignment"]) else np.nan,
        "stretch_towards_ball_m": round(ball_oriented_limb["stretch_towards_ball_m"], 3) if np.isfinite(ball_oriented_limb["stretch_towards_ball_m"]) else np.nan,
        "time_to_best_limb_alignment_s": round(ball_oriented_limb["time_to_best_limb_alignment_s"], 3) if np.isfinite(ball_oriented_limb["time_to_best_limb_alignment_s"]) else np.nan,

        # Technicality raw - new hand/foot/shape features
        "min_hand_ball_distance_m": round(limb_dynamics["min_hand_ball_distance_m"], 3) if np.isfinite(limb_dynamics["min_hand_ball_distance_m"]) else np.nan,
        "min_foot_ball_distance_m": round(limb_dynamics["min_foot_ball_distance_m"], 3) if np.isfinite(limb_dynamics["min_foot_ball_distance_m"]) else np.nan,
        "min_any_limb_ball_distance_m": round(limb_dynamics["min_any_limb_ball_distance_m"], 3) if np.isfinite(limb_dynamics["min_any_limb_ball_distance_m"]) else np.nan,
        "hand_to_ball_closing_speed_ms": round(limb_dynamics["hand_to_ball_closing_speed_ms"], 3) if np.isfinite(limb_dynamics["hand_to_ball_closing_speed_ms"]) else np.nan,
        "foot_to_ball_closing_speed_ms": round(limb_dynamics["foot_to_ball_closing_speed_ms"], 3) if np.isfinite(limb_dynamics["foot_to_ball_closing_speed_ms"]) else np.nan,
        "nearest_limb_speed_towards_ball_ms": round(limb_dynamics["nearest_limb_speed_towards_ball_ms"], 3) if np.isfinite(limb_dynamics["nearest_limb_speed_towards_ball_ms"]) else np.nan,
        "time_to_best_hand_distance_s": round(limb_dynamics["time_to_best_hand_distance_s"], 3) if np.isfinite(limb_dynamics["time_to_best_hand_distance_s"]) else np.nan,
        "time_to_best_foot_distance_s": round(limb_dynamics["time_to_best_foot_distance_s"], 3) if np.isfinite(limb_dynamics["time_to_best_foot_distance_s"]) else np.nan,
        "stance_width_at_shot_m": round(shape_features["stance_width_at_shot_m"], 3) if np.isfinite(shape_features["stance_width_at_shot_m"]) else np.nan,
        "hand_spread_at_shot_m": round(shape_features["hand_spread_at_shot_m"], 3) if np.isfinite(shape_features["hand_spread_at_shot_m"]) else np.nan,
        "max_hand_spread_m": round(shape_features["max_hand_spread_m"], 3) if np.isfinite(shape_features["max_hand_spread_m"]) else np.nan,
        "hip_height_at_shot_m": round(shape_features["hip_height_at_shot_m"], 3) if np.isfinite(shape_features["hip_height_at_shot_m"]) else np.nan,
        "shoulder_width_at_shot_m": round(shape_features["shoulder_width_at_shot_m"], 3) if np.isfinite(shape_features["shoulder_width_at_shot_m"]) else np.nan,

        # Debug
        "used_fallback_at_frame0": bool(f0_body["used_fallback"]),
        "fallback_ratio": round(fallback_ratio, 3),
        "valid_body_ratio": round(valid_body_ratio, 3),
        "num_keypoints_frame0": int(f0_body["num_points"]),
        "quality_flags": "|".join(quality_flags),
        "source_pkl": os.path.basename(filepath),
    }


# ============================================================
# MAIN
# ============================================================

def main():
    pkl_files = sorted(glob.glob(str(PKL_DIR / "*.pkl")))
    print(f"PKL_DIR: {PKL_DIR}")
    print(f"Gefunden: {len(pkl_files)} .pkl Dateien. Starte Extraktion...")

    results = []
    failed = 0

    for f in pkl_files:
        try:
            res = process_event(f)
            if res is not None:
                results.append(res)
            else:
                failed += 1
                print(f"⚠️ Übersprungen: {os.path.basename(f)}")
        except Exception:
            failed += 1
            print(f"\n❌ Fehler bei {os.path.basename(f)}:")
            traceback.print_exc()

    df = pd.DataFrame(results)

    if df.empty:
        print("\nKeine Events konnten extrahiert werden.")
        return

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_CSV, index=False)

    print(f"\n✅ Erfolgreich! {len(df)} Events extrahiert.")
    print(f"⚠️ Übersprungen/Fehler: {failed}")
    print(f"Gespeichert unter: {OUTPUT_CSV}")

    print("\nErste 5 Zeilen:")
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 1800)
    print(df.head())

    print("\nNeue Feature-Spalten:")
    new_cols = [
        "min_hand_ball_distance_m",
        "min_foot_ball_distance_m",
        "min_any_limb_ball_distance_m",
        "hand_to_ball_closing_speed_ms",
        "foot_to_ball_closing_speed_ms",
        "nearest_limb_speed_towards_ball_ms",
        "stance_width_at_shot_m",
        "hand_spread_at_shot_m",
        "max_hand_spread_m",
        "hip_height_at_shot_m",
        "shoulder_width_at_shot_m",
        "time_to_max_stretch_s",
    ]

    existing_new_cols = [c for c in new_cols if c in df.columns]
    print(df[existing_new_cols].describe().round(3))

    print("\nQuality Flags:")
    print(df["quality_flags"].value_counts(dropna=False).head(20))


if __name__ == "__main__":
    main()
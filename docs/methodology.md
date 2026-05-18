# Methodology

This document describes the methodology behind **Save Value Added (SVA)**, a biomechanical goalkeeper evaluation metric based on Bundesliga 3D tracking data.

The full pipeline can be reproduced from the official raw challenge data by running:

```bash
python run_pipeline.py
```

The main output is:

```text
outputs/sva_leaderboard.csv
```

---

# 1. Pipeline overview

The pipeline consists of six steps:

1. Build goalkeeper shot situations from event and KPI data.
2. Build player mappings from match information files.
3. Extract goalkeeper-centered 3D skeleton windows from raw tracking parquet files.
4. Extract biomechanical goalkeeper features.
5. Convert raw features into Shot Threat and GK Execution scores.
6. Calculate the final Save Value Added score.

```text
raw event/KPI/skeleton data
→ goalkeeper situations
→ skeleton windows
→ biomechanical features
→ KPI scores
→ SVA outputs
```

---

# 2. Shot situations

The pipeline first identifies relevant goalkeeper shot situations from the raw event and KPI data.

The generated situation table contains contextual information such as:

- `match`
- `event_id`
- `shot_result`
- `xG`
- `distance_to_goal`
- `angle_to_goal`
- `pressure_on_player`
- `distance_gk_to_goal`
- goalkeeper and shooter coordinates
- synchronized frame information

Only synchronized situations are used for skeleton window extraction.

---

# 3. Skeleton window extraction

For each synchronized shot situation, the pipeline extracts a goalkeeper-centered tracking window from the raw skeleton parquet files.

The synchronization searches for the frame where ball position, shooter position, and goalkeeper position best match the event/KPI metadata.

Each generated skeleton window contains:

- ball position per frame,
- goalkeeper keypoints per frame,
- relative frame index,
- original event metadata.

These skeleton windows are intermediate files and are not committed to the repository.

---

# 4. Raw biomechanical features

The feature extraction step converts each skeleton window into numerical features.

## Ball and shot features

### `ball_speed_ms`

Ball speed in meters per second, computed from consecutive ball positions after the shot:

```python
v = (p1 - p0) / DT
speed = np.linalg.norm(v)
```

The final value is based on the median valid velocity vector after the shot.

### `ball_speed_kmh`

Ball speed in kilometers per hour:

```python
ball_speed_kmh = ball_speed_ms * 3.6
```

### `reaction_window_s`

Estimated time available for the goalkeeper to react:

```python
reaction_window_s = dist_ball_gk / ball_speed_ms
```

where `dist_ball_gk` is the 3D distance between the ball and goalkeeper pelvis at the shot frame.

### `reaction_pressure_raw`

Inverse reaction window:

```python
reaction_pressure_raw = 1.0 / max(reaction_window_s, 0.15)
```

### `projected_goal_center_distance`

The ball trajectory is projected to the goal line. The distance between this projected point and the center of the goal is calculated as:

```python
center_dist = sqrt((projected_y - 0.0)^2 + (projected_z - GOAL_HEIGHT / 2)^2)
```

This measures how far from the central goalkeeper zone the shot is heading.

### `projected_inside_goal_frame`

Boolean flag indicating whether the projected trajectory intersects the goal frame:

```python
inside = abs(y) <= GOAL_HALF_WIDTH and 0.0 <= z <= GOAL_HEIGHT
```

---

# 5. Goalkeeper positioning and movement features

### `positioning_error_m`

2D distance between the goalkeeper pelvis and the ideal line from ball to goal center:

```python
positioning_error = point_line_distance_2d(pelvis_f0, ball_f0, goal_center)
```

Lower values indicate better positioning.

### `min_hand_ball_distance_m`

Minimum distance between either goalkeeper hand and the ball over the post-shot window.

### `min_foot_ball_distance_m`

Minimum distance between goalkeeper foot points and the ball over the post-shot window.

### `min_any_limb_ball_distance_m`

Minimum distance between any relevant extremity and the ball.

### `relative_max_stretch`

Maximum goalkeeper limb stretch relative to estimated body height:

```python
relative_max_stretch = max_stretch / body_height
```

### `peak_lateral_velocity_ms`

Maximum smoothed lateral pelvis velocity after the shot.

### `forward_movement_m`

Maximum projected movement of the goalkeeper toward the ball:

```python
move = pelvis_t - pelvis_f0
forward_movement = dot(move, unit_vector_to_ball)
```

### `correct_side_movement`

Whether the goalkeeper moved laterally toward the side of the ball:

```python
correct_side = target_side == movement_side
```

### `nearest_limb_speed_towards_ball_ms`

Maximum closing speed between the ball and relevant goalkeeper limbs.

`closing_speed` is computed as a conservative early-window proxy:

```python
start_d = median distance over the first 3 frames
end_d = minimum distance within the first 15 frames
time_span = time between the first frame and the end of this early window
closing_speed = (start_d - end_d) / time_span
```

---

# 6. Body shape and reach features

### `limb_spread_area_proxy_m2`

Proxy for the goalkeeper's covered area, based on lateral width and vertical height of relevant body points:

```python
area = lateral_width * vertical_height
```

### `body_expansion_delta_m2`

Increase in body spread area after the shot:

```python
body_expansion_delta = max_body_spread_area - body_spread_area_at_shot
```

### `max_hand_spread_m`

Maximum distance between both wrists after the shot.

### `stance_width_at_shot_m`

Lateral distance between feet or ankles at the shot frame.

### `hip_height_at_shot_m`

Height of the goalkeeper hip/pelvis at the shot frame.

### `limb_ball_alignment`

Alignment between the vector from pelvis to ball and the vector from pelvis to limb:

```python
alignment = dot(unit_limb_vector, unit_ball_vector)
```

Values close to `1` indicate that a limb is extended directly toward the ball.

`limb_alignment_quality` uses a strict threshold: only alignment values above 0.60 are rewarded. Values below 0.60 are clipped to 0 because the metric is intended to reward limbs that are clearly oriented toward the ball, not merely any body movement.

### `stretch_towards_ball_m`

Effective stretch in the direction of the ball:

```python
stretch_towards_ball = limb_length * max(alignment, 0.0)
```

---

# 7. Technicality profiles

Each event is assigned one of three technicality profiles:

```text
distance
close_range
recovery
```

The profile is selected as follows:

```python
keeper_grounded_at_shot = hip_height_at_shot_m < 0.25

technicality_profile =
    "recovery"    if keeper_grounded_at_shot
    "close_range" if is_close_range
    "distance"    otherwise
```

The profile changes how movement and body-shape quality are weighted.

---

# 8. Normalization

Most raw features are converted to scores in the range `[0, 1]`.

General normalization:

```python
score = (value - min_val) / (max_val - min_val)
score = clip(score, 0.0, 1.0)
```

For metrics where lower is better, the score is reversed:

```python
score = 1.0 - score
```

Missing values are filled with a neutral default, usually `0.5`.

---

# 9. Shot Threat

Shot Threat describes how dangerous the shot is from the goalkeeper's perspective.

## Components

### `xg_score`

`xG` is already a probability in `[0, 1]`, so it is used directly:

```python
xg_score = xG
```

### `ball_speed_score`

Normalized ball speed:

```python
ball_speed_score = normalize(ball_speed_kmh, 30.0, 130.0)
```

### `reaction_window_score`

Shorter reaction windows are more dangerous:

```python
reaction_window_score = normalize(
    reaction_window_s,
    min_val=0.15,
    max_val=1.00,
    reverse=True
)
```

### `placement_score`

Distance of the projected target from the goal center:

```python
placement_score = normalize(
    projected_goal_center_distance,
    min_val=0.0,
    max_val=3.0,
    fill_value=0.45
)
```

If the projection is outside the goal frame, placement is dampened:

```python
placement_score = placement_score * 0.60
```

## Base Shot Threat

```text
shot_threat_base_score =
    0.35 * xg_score
  + 0.25 * ball_speed_score
  + 0.25 * reaction_window_score
  + 0.15 * placement_score
```

## Target distance component

A separate keeper-/target-centric placement component is used:

```python
target_distance_score = normalize(
    projected_goal_center_distance,
    min_val=0.0,
    max_val=3.0,
    fill_value=0.45
)
```

## Final Shot Threat

```text
shot_threat_score =
    0.70 * shot_threat_base_score
  + 0.30 * target_distance_score
```

Interpretation:

```text
0 = low shot threat
1 = high shot threat
```

---

# 10. GK Execution

GK Execution describes the goalkeeper's biomechanical and positional execution.

It is built from five sub-scores:

```text
positioning_quality
timing_quality
movement_quality
reach_quality
body_shape_quality
```

---

## 10.1 Positioning quality

```text
positioning_quality =
    0.65 * positioning_error_quality
  + 0.25 * limb_alignment_quality
  + 0.10 * set_stability_quality
```

---

## 10.2 Timing quality

```text
timing_quality =
    0.30 * hand_distance_quality
  + 0.25 * any_limb_distance_quality
  + 0.25 * nearest_limb_closing_quality
  + 0.20 * limb_alignment_quality
```

---

## 10.3 Movement quality

Movement quality depends on the technicality profile.

### Distance profile

```text
movement_quality =
    0.30 * lateral_velocity_quality
  + 0.25 * stretch_towards_ball_quality
  + 0.25 * limb_alignment_quality
  + 0.20 * correct_side_quality
```

### Close-range profile

```text
movement_quality =
    0.30 * forward_movement_quality
  + 0.25 * movement_towards_ball_quality
  + 0.25 * nearest_limb_closing_quality
  + 0.20 * correct_side_quality
```

### Recovery profile

```text
movement_quality =
    0.35 * nearest_limb_closing_quality
  + 0.25 * limb_alignment_quality
  + 0.20 * stretch_towards_ball_quality
  + 0.20 * any_limb_distance_quality
```

---

## 10.4 Reach quality

```text
reach_quality =
    0.30 * stretch_towards_ball_quality
  + 0.25 * limb_alignment_quality
  + 0.20 * hand_distance_quality
  + 0.15 * any_limb_distance_quality
  + 0.10 * relative_stretch_quality
```

---

## 10.5 Body shape quality

Body shape quality depends on the technicality profile.

### Distance profile

```text
body_shape_quality =
    0.30 * relative_stretch_quality
  + 0.20 * max_hand_spread_quality
  + 0.20 * body_expansion_quality
  + 0.20 * limb_spread_quality
  + 0.10 * set_stability_quality
```

### Close-range profile

```text
body_shape_quality =
    0.30 * limb_spread_quality
  + 0.25 * max_hand_spread_quality
  + 0.20 * body_expansion_quality
  + 0.15 * stance_width_quality
  + 0.10 * forward_movement_quality
```

### Recovery profile

```text
body_shape_quality =
    0.25 * limb_spread_quality
  + 0.20 * max_hand_spread_quality
  + 0.20 * body_expansion_quality
  + 0.20 * any_limb_distance_quality
  + 0.15 * limb_alignment_quality
```

---

# 11. Final GK Execution score

The final technicality score depends on the technicality profile.

## Distance profile

```text
technicality_score =
    0.20 * positioning_quality
  + 0.15 * timing_quality
  + 0.25 * movement_quality
  + 0.30 * reach_quality
  + 0.10 * body_shape_quality
```

## Close-range profile

```text
technicality_score =
    0.15 * positioning_quality
  + 0.15 * timing_quality
  + 0.20 * movement_quality
  + 0.20 * reach_quality
  + 0.30 * body_shape_quality
```

## Recovery profile

```text
technicality_score =
    0.08 * positioning_quality
  + 0.22 * timing_quality
  + 0.15 * movement_quality
  + 0.30 * reach_quality
  + 0.25 * body_shape_quality
```

In the final SVA step, this score is renamed:

```python
gk_execution = technicality_score
```

Interpretation:

```text
0 = poor goalkeeper execution
1 = strong goalkeeper execution
```

---

# 12. Save Value Added

SVA combines Shot Threat and GK Execution.

```python
shot_threat = shot_threat_score
gk_execution = technicality_score
```

## 12.1 Save component

For saved shots:

```text
sva_save_component =
    gk_execution^1.20
  * (0.70 + 0.30 * shot_threat^1.50)
```

Interpretation:

- high execution increases SVA,
- high shot threat further increases the value of a save.

## 12.2 Goal component

For goals conceded:

```text
sva_goal_component =
  -1.20
  * (1 - shot_threat)^0.80
  * (1 - gk_execution)^1.50
```

Interpretation:

- weak execution leads to negative value,
- the penalty is stronger when the shot was more saveable.

The value is clipped to:

```text
[-1.0, 0.0]
```

## 12.3 Final SVA score

```python
if shot_result == "savedShot":
    sva_score = sva_save_component

if shot_result == "successfulShot":
    sva_score = sva_goal_component
```

The public output name is:

```python
save_value_added = sva_score
```

Interpretation:

```text
positive SVA = goalkeeper added value
near-zero SVA = roughly neutral
negative SVA = goalkeeper lost value
```

---

# 13. SVA labels

The final SVA score is mapped to labels:

```text
[-1.01, -0.30]  Negative Impact
[-0.30, -0.12]  Below Expected
[-0.12,  0.15]  Neutral
[ 0.15,  0.55]  Positive
[ 0.55,  1.01]  High Value
```

---

# 14. Output files

The pipeline creates four final output files.

## `outputs/sva_leaderboard.csv`

Main output containing all evaluated events.

## `outputs/sva_saves.csv`

Subset containing only saved shots.

## `outputs/sva_goals.csv`

Subset containing only goals conceded.

## `outputs/sva_review.csv`

Compact review file with fewer columns for manual inspection.

---

# 15. Reproducibility

The repository does not include raw challenge data or generated outputs.

To reproduce the results:

1. Place official raw challenge data into `data/raw/`.
2. Install requirements.
3. Run:

```bash
python run_pipeline.py
```

The pipeline then regenerates all intermediate files and final outputs.
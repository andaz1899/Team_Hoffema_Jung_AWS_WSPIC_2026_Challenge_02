# Save Value Added (SVA)

This repository contains a reproducible pipeline for calculating **Save Value Added (SVA)**, a biomechanical goalkeeper evaluation metric based on Bundesliga 3D tracking data.

The metric combines shot context, goalkeeper 3D skeleton features, technical execution quality, and the final Save Value Added score.

## Project idea

Traditional goalkeeper evaluation often focuses on binary outcomes: saved shot or goal conceded.

SVA tries to go one step deeper by asking:

> Did the goalkeeper add value in this specific shot situation?

The metric is based on two main components:

1. **Shot Threat**  
   How difficult or dangerous the shot situation was.

2. **GK Execution**  
   How well the goalkeeper executed biomechanically and positionally.

For saved shots, strong execution in difficult situations receives a positive SVA score.

For goals conceded, weak execution in more saveable situations receives a negative SVA score.

## Example results

**High Value Save — Bayern vs Hamburg (Event 18902400001197)**

| Metric | Value |
|--------|-------|
| Shot | 103.6 km/h from 26m, xG 0.03 |
| Reaction window | 0.83s |
| Shot Threat | 0.533 |
| GK Execution | 0.851 |
| **SVA** | **+0.67 → High Value** |

Despite a low xG, the shot carried high speed and was placed far from goal center (target distance score: 1.0). The goalkeeper showed excellent positioning (0.95), strong timing (0.91), and decisive lateral reach — resulting in a top SVA score.

**Below Expected Goal — Dortmund vs Stuttgart (Event 18909700001498)**

| Metric | Value |
|--------|-------|
| Shot | 5.1 km/h from distance, low threat |
| Reaction window | 7.18s |
| Shot Threat | 0.173 |
| GK Execution | 0.573 |
| **SVA** | **-0.29 → Below Expected** |

Despite a very low shot threat (slow ball, long reaction time), the goalkeeper's execution was mediocre — insufficient movement quality (0.67) and poor timing (0.37) for a situation that should have been comfortably saved. SVA penalizes this: conceding an easy goal costs more than conceding a difficult one.

## Repository structure

```text
data/
  raw/                 local-only official challenge raw data, not committed
  processed/           generated intermediate files, not committed

src/
  data_loading/
    build_situations.py
    build_player_mapping.py
    build_skeleton_windows.py

  features/
    extract_features.py

  modeling/
    calculate_kpi.py
    calculate_sva.py

outputs/               generated final SVA outputs, not committed
run_pipeline.py         end-to-end pipeline runner
requirements.txt
```

## Raw data

The official challenge raw data is not included in this repository.

Before running the pipeline, place the raw data into:

```text
data/raw/events/
data/raw/kpi/
data/raw/Match_Data/
data/raw/metadata/
data/raw/skeleton/
```

Expected skeleton tracking files:

```text
data/raw/skeleton/FCB-HSV.parquet
data/raw/skeleton/BVB-VFB.parquet
data/raw/skeleton/SGE-FCB.parquet
data/raw/skeleton/SGE-FCU.parquet
data/raw/skeleton/FCU-FCB.parquet
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run the full pipeline

```bash
python run_pipeline.py
```

The final outputs are written to:

```text
outputs/sva_leaderboard.csv
outputs/sva_saves.csv
outputs/sva_goals.csv
outputs/sva_review.csv
```

## Pipeline steps

`run_pipeline.py` executes the full workflow:

1. Build goalkeeper shot situations from event and KPI data.
2. Build player mappings from match information files.
3. Extract goalkeeper-centered skeleton windows from raw tracking parquet files.
4. Extract 3D biomechanical goalkeeper features.
5. Calculate Shot Threat and GK Execution scores.
6. Calculate final Save Value Added outputs.

## Main output

The main output is:

```text
outputs/sva_leaderboard.csv
```

Important columns include:

```text
shot_threat
gk_execution
sva_score
sva_label
sva_balance
technicality_profile
positioning_quality
timing_quality
movement_quality
reach_quality
body_shape_quality
```

## Frame synchronization

The official `SyncedFrameId` provided in the challenge data does not reliably link event timestamps to skeleton tracking frames. Without a working synchronization, no biomechanical features can be extracted.

To solve this, I developed a custom triangulation-based synchronization: for each shot event, the pipeline takes the known coordinates of the shooter, goalkeeper, and ball from the event/KPI XML data and searches the parquet skeleton files for the frame where all three positions best match simultaneously. A scoring function minimizes the combined positional error across all three objects.

This approach successfully synchronizes the goalkeeping events and can be reused as a general-purpose tool for linking any DFL event data with skeleton tracking frames — independent of the SVA metric itself.

## Reproducibility

Starting from the official raw challenge data placed in `data/raw/`, the full pipeline can be reproduced with:

```bash
python run_pipeline.py
```
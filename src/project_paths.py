from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
OUTPUTS_DIR = ROOT_DIR / "outputs"
REPORTS_DIR = ROOT_DIR / "reports"

SKELETONS_DIR = RAW_DATA_DIR / "skeletons"

MANUAL_RATINGS_CSV = PROCESSED_DIR / "manual_ratings.csv"

FEATURES_CSV = PROCESSED_DIR / "features.csv"
KPI_SCORES_CSV = PROCESSED_DIR / "kpi_scores.csv"

SVA_LEADERBOARD_CSV = OUTPUTS_DIR / "sva_leaderboard.csv"
SVA_SAVES_CSV = OUTPUTS_DIR / "sva_saves.csv"
SVA_GOALS_CSV = OUTPUTS_DIR / "sva_goals.csv"
SVA_REVIEW_CSV = OUTPUTS_DIR / "sva_review.csv"


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

"""
Generate presentation and video figures for the SVA project.

Outputs PNGs to reports/figures/.

Requirements: pip install matplotlib
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path

# ============================================================
# CONFIG
# ============================================================

INPUT_CSV = Path("outputs/sva_leaderboard.csv")
OUTPUT_DIR = Path("reports/figures")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

LABEL_COLORS = {
    "High Value": "#2ecc71",
    "Positive": "#82e0aa",
    "Neutral": "#f7dc6f",
    "Below Expected": "#f0b27a",
    "Negative Impact": "#e74c3c",
}

LABEL_ORDER = ["High Value", "Positive", "Neutral", "Below Expected", "Negative Impact"]


def load_data():
    df = pd.read_csv(INPUT_CSV)
    df["sva_label"] = pd.Categorical(df["sva_label"], categories=LABEL_ORDER, ordered=True)
    return df


# ============================================================
# FIGURE 1: Scatter — Shot Threat vs GK Execution
# ============================================================

def fig_scatter_threat_vs_execution(df):
    fig, ax = plt.subplots(figsize=(10, 7))

    for label in LABEL_ORDER:
        subset = df[df["sva_label"] == label]
        if subset.empty:
            continue
        ax.scatter(
            subset["shot_threat"],
            subset["gk_execution"],
            c=LABEL_COLORS[label],
            s=80,
            alpha=0.85,
            edgecolors="white",
            linewidth=0.5,
            label=label,
            zorder=3,
        )

    # Diagonal reference line (execution = threat)
    ax.plot([0, 1], [0, 1], ls="--", color="#bbb", lw=1, zorder=1)
    ax.text(0.82, 0.75, "execution = threat", fontsize=8, color="#999", rotation=38)

    ax.set_xlabel("Shot Threat", fontsize=12)
    ax.set_ylabel("GK Execution", fontsize=12)
    ax.set_title("Save Value Added — Shot Threat vs GK Execution", fontsize=14, fontweight="bold")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.legend(loc="lower right", framealpha=0.9)
    ax.grid(True, alpha=0.2)

    # Annotate top save and chosen negative example
    top_save = df[df["shot_result"].str.lower() == "savedshot"].sort_values("sva_score", ascending=False).iloc[0]
    neg_example = df[df["event_id"].astype(str) == "18909700001498"].iloc[0]

    ax.annotate(
        f"Best Save\nSVA: {top_save['sva_score']:.2f}",
        xy=(top_save["shot_threat"], top_save["gk_execution"]),
        xytext=(top_save["shot_threat"] + 0.08, top_save["gk_execution"] - 0.06),
        fontsize=8,
        arrowprops=dict(arrowstyle="->", color="#333"),
    )

    ax.annotate(
        f"Negative Example\nSVA: {neg_example['sva_score']:.2f}",
        xy=(neg_example["shot_threat"], neg_example["gk_execution"]),
        xytext=(neg_example["shot_threat"] + 0.12, neg_example["gk_execution"] - 0.10),
        fontsize=8,
        arrowprops=dict(arrowstyle="->", color="#333"),
    )

    plt.tight_layout()
    path = OUTPUT_DIR / "scatter_threat_vs_execution.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


# ============================================================
# FIGURE 2: SVA Distribution Bar Chart
# ============================================================

def fig_sva_distribution(df):
    counts = df["sva_label"].value_counts().reindex(LABEL_ORDER).fillna(0).astype(int)

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(
        counts.index,
        counts.values,
        color=[LABEL_COLORS[l] for l in counts.index],
        edgecolor="white",
        linewidth=0.8,
    )

    for bar, count in zip(bars, counts.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.3,
            str(count),
            ha="center",
            fontsize=11,
            fontweight="bold",
        )

    ax.set_ylabel("Number of Events", fontsize=11)
    ax.set_title("SVA Label Distribution", fontsize=14, fontweight="bold")
    ax.set_ylim(0, counts.max() + 3)
    ax.grid(axis="y", alpha=0.2)
    ax.set_axisbelow(True)

    plt.tight_layout()
    path = OUTPUT_DIR / "sva_distribution.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


# ============================================================
# FIGURE 3: Radar Plot — Top Save vs Worst Goal
# ============================================================

def fig_radar_comparison(df):
    categories = [
        "positioning_quality",
        "timing_quality",
        "movement_quality",
        "reach_quality",
        "body_shape_quality",
    ]
    labels = ["Positioning", "Timing", "Movement", "Reach", "Body Shape"]

    top_save = df[df["shot_result"].str.lower() == "savedshot"].sort_values("sva_score", ascending=False).iloc[0]
    neg_example = df[df["event_id"].astype(str) == "18909700001498"].iloc[0]

    values_save = [top_save[c] for c in categories]
    values_goal = [neg_example[c] for c in categories]

    # Close the polygon
    angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False).tolist()
    angles += angles[:1]
    values_save += values_save[:1]
    values_goal += values_goal[:1]

    fig, ax = plt.subplots(figsize=(7, 7), subplot_kw=dict(polar=True))

    ax.plot(angles, values_save, "o-", color="#2ecc71", linewidth=2, label=f"Best Save (SVA: {top_save['sva_score']:.2f})")
    ax.fill(angles, values_save, alpha=0.15, color="#2ecc71")

    ax.plot(angles, values_goal, "o-", color="#e74c3c", linewidth=2, label=f"Neg. Example (SVA: {neg_example['sva_score']:.2f})")
    ax.fill(angles, values_goal, alpha=0.15, color="#e74c3c")

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylim(0, 1)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels(["0.2", "0.4", "0.6", "0.8", "1.0"], fontsize=8, color="#666")
    ax.set_title("GK Execution Profile Comparison", fontsize=13, fontweight="bold", pad=20)
    ax.legend(loc="lower right", bbox_to_anchor=(1.15, -0.05), fontsize=9)

    plt.tight_layout()
    path = OUTPUT_DIR / "radar_comparison.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


# ============================================================
# FIGURE 4: Pipeline Flowchart
# ============================================================

def fig_pipeline_flowchart():
    fig, ax = plt.subplots(figsize=(16, 5.5))
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 5.5)
    ax.axis("off")

    # Step definitions: (title, subtitle_lines, x_center)
    steps = [
        {
            "title": "Raw Data",
            "lines": ["5 Bundesliga matches", "Events + KPI", "3D skeletons"],
            "x": 1.5,
        },
        {
            "title": "Goalkeeper\nSituations",
            "lines": ["48 evaluated", "shot events"],
            "x": 4.0,
        },
        {
            "title": "Skeleton\nWindows",
            "lines": ["goalkeeper-centered", "50 fps", "21 keypoints"],
            "x": 6.5,
        },
        {
            "title": "Biomechanical\nFeatures",
            "lines": ["25+ features"],
            "x": 9.0,
        },
    ]

    box_w = 2.0
    box_h = 3.8
    y_center = 2.9

    # Draw first 4 boxes
    for step in steps:
        x = step["x"]
        rect = mpatches.FancyBboxPatch(
            (x - box_w / 2, y_center - box_h / 2),
            box_w, box_h,
            boxstyle="round,pad=0.12",
            facecolor="#f8f9fa",
            edgecolor="#2c3e50",
            linewidth=1.5,
        )
        ax.add_patch(rect)
        # Title
        ax.text(x, y_center + box_h / 2 - 0.7, step["title"],
                ha="center", va="center", fontsize=9, fontweight="bold")
        # Subtitle lines
        subtitle = "\n".join(step["lines"])
        ax.text(x, y_center - 0.4, subtitle,
                ha="center", va="center", fontsize=7.5, color="#555")

    # Box 5: Shot Threat + GK Execution (wider, with two inner boxes)
    x5 = 11.8
    box5_w = 3.2
    rect5 = mpatches.FancyBboxPatch(
        (x5 - box5_w / 2, y_center - box_h / 2),
        box5_w, box_h,
        boxstyle="round,pad=0.12",
        facecolor="#f8f9fa",
        edgecolor="#2c3e50",
        linewidth=1.5,
    )
    ax.add_patch(rect5)
    ax.text(x5, y_center + box_h / 2 - 0.5, "Shot Threat +\nGK Execution",
            ha="center", va="center", fontsize=9, fontweight="bold")

    # Inner box: Shot Threat
    inner_w = 2.6
    inner_h = 1.1
    inner_y_top = y_center + 0.15
    rect_st = mpatches.FancyBboxPatch(
        (x5 - inner_w / 2, inner_y_top - inner_h),
        inner_w, inner_h,
        boxstyle="round,pad=0.08",
        facecolor="#fadbd8",
        edgecolor="#e74c3c",
        linewidth=1.0,
    )
    ax.add_patch(rect_st)
    ax.text(x5, inner_y_top - 0.3, "Shot Threat [0–1]", ha="center", va="center", fontsize=8, fontweight="bold", color="#c0392b")
    ax.text(x5, inner_y_top - 0.7, "xG • ball speed • reaction\nwindow • placement", ha="center", va="center", fontsize=7, color="#666")

    # Inner box: GK Execution
    inner_y_bot = inner_y_top - inner_h - 0.25
    rect_gk = mpatches.FancyBboxPatch(
        (x5 - inner_w / 2, inner_y_bot - inner_h),
        inner_w, inner_h,
        boxstyle="round,pad=0.08",
        facecolor="#d5f5e3",
        edgecolor="#27ae60",
        linewidth=1.0,
    )
    ax.add_patch(rect_gk)
    ax.text(x5, inner_y_bot - 0.3, "GK Execution [0–1]", ha="center", va="center", fontsize=8, fontweight="bold", color="#1e8449")
    ax.text(x5, inner_y_bot - 0.7, "positioning • timing • movement\nreach • body shape", ha="center", va="center", fontsize=7, color="#666")

    # Box 6: SVA (highlighted)
    x6 = 14.8
    box6_w = 2.0
    rect6 = mpatches.FancyBboxPatch(
        (x6 - box6_w / 2, y_center - box_h / 2),
        box6_w, box_h,
        boxstyle="round,pad=0.12",
        facecolor="#d6eaf8",
        edgecolor="#2980b9",
        linewidth=2.5,
    )
    ax.add_patch(rect6)
    ax.text(x6, y_center + box_h / 2 - 0.6, "Save Value\nAdded (SVA)",
            ha="center", va="center", fontsize=9, fontweight="bold", color="#1a5276")
    ax.text(x6, y_center + 0.1, "[-1.0 to +1.0]",
            ha="center", va="center", fontsize=8, color="#1a5276")
    ax.text(x6, y_center - 0.6, "+SVA", ha="center", va="center", fontsize=8, fontweight="bold", color="#27ae60")
    ax.text(x6, y_center - 1.0, "saves with high execution\nin difficult situations",
            ha="center", va="center", fontsize=6.5, color="#555")
    ax.text(x6, y_center - 1.5, "−SVA", ha="center", va="center", fontsize=8, fontweight="bold", color="#e74c3c")
    ax.text(x6, y_center - 1.9, "goals with poor execution\nin saveable situations",
            ha="center", va="center", fontsize=6.5, color="#555")

    # Arrows between all boxes
    all_x = [s["x"] for s in steps] + [x5, x6]
    all_w = [box_w] * 4 + [box5_w, box6_w]

    for i in range(len(all_x) - 1):
        x_start = all_x[i] + all_w[i] / 2 + 0.05
        x_end = all_x[i + 1] - all_w[i + 1] / 2 - 0.05
        ax.annotate(
            "",
            xy=(x_end, y_center),
            xytext=(x_start, y_center),
            arrowprops=dict(arrowstyle="->", color="#2c3e50", lw=2),
        )

    ax.set_title("Save Value Added Pipeline", fontsize=14, fontweight="bold", pad=15)

    plt.tight_layout()
    path = OUTPUT_DIR / "pipeline_flowchart.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


# ============================================================
# FIGURE 5: SVA Formula Diagram
# ============================================================

def fig_sva_formula():
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4)
    ax.axis("off")

    # Shot Threat box
    rect1 = mpatches.FancyBboxPatch(
        (0.5, 1.0), 3.0, 2.0,
        boxstyle="round,pad=0.15",
        facecolor="#fadbd8",
        edgecolor="#e74c3c",
        linewidth=2,
    )
    ax.add_patch(rect1)
    ax.text(2.0, 2.4, "Shot Threat", ha="center", fontsize=12, fontweight="bold", color="#c0392b")
    ax.text(2.0, 1.8, "xG\nBall Speed\nReaction Window\nPlacement", ha="center", fontsize=9, color="#666")

    # GK Execution box
    rect2 = mpatches.FancyBboxPatch(
        (6.5, 1.0), 3.0, 2.0,
        boxstyle="round,pad=0.15",
        facecolor="#d5f5e3",
        edgecolor="#27ae60",
        linewidth=2,
    )
    ax.add_patch(rect2)
    ax.text(8.0, 2.4, "GK Execution", ha="center", fontsize=12, fontweight="bold", color="#1e8449")
    ax.text(8.0, 1.8, "Positioning\nTiming\nMovement\nReach\nBody Shape", ha="center", fontsize=9, color="#666")

    # SVA result
    rect3 = mpatches.FancyBboxPatch(
        (3.8, 0.2), 2.4, 1.0,
        boxstyle="round,pad=0.15",
        facecolor="#d6eaf8",
        edgecolor="#2980b9",
        linewidth=2,
    )
    ax.add_patch(rect3)
    ax.text(5.0, 0.7, "SVA Score", ha="center", fontsize=13, fontweight="bold", color="#1a5276")

    # Arrows to SVA
    ax.annotate("", xy=(4.0, 1.0), xytext=(3.0, 1.0),
                arrowprops=dict(arrowstyle="->", color="#333", lw=2))
    ax.annotate("", xy=(6.0, 1.0), xytext=(7.0, 1.0),
                arrowprops=dict(arrowstyle="->", color="#333", lw=2))

    ax.set_title("SVA = f(Shot Threat, GK Execution)", fontsize=14, fontweight="bold", y=0.95)

    plt.tight_layout()
    path = OUTPUT_DIR / "sva_formula_diagram.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


# ============================================================
# FIGURE 6: Leaderboard Table (Top 10)
# ============================================================

def fig_leaderboard_table(df):
    top10 = df.head(10).copy()
    top10["match_short"] = top10["match"].str.replace("_", " – ")

    table_data = []
    for _, row in top10.iterrows():
        table_data.append([
            row["match_short"],
            row["shot_result"].replace("savedShot", "Save").replace("successfulShot", "Goal"),
            f"{row['ball_speed_kmh']:.0f} km/h",
            f"{row['reaction_window_s']:.2f}s",
            f"{row['shot_threat']:.3f}",
            f"{row['gk_execution']:.3f}",
            f"{row['sva_score']:.3f}",
            row["sva_label"],
        ])

    col_labels = ["Match", "Result", "Speed", "Reaction", "Threat", "Execution", "SVA", "Label"]

    fig, ax = plt.subplots(figsize=(12, 4.5))
    ax.axis("off")

    table = ax.table(
        cellText=table_data,
        colLabels=col_labels,
        loc="center",
        cellLoc="center",
    )

    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1.0, 1.5)

    # Style header
    for j in range(len(col_labels)):
        cell = table[0, j]
        cell.set_facecolor("#2c3e50")
        cell.set_text_props(color="white", fontweight="bold")

    # Color SVA label cells
    for i, row in enumerate(table_data):
        label = row[-1]
        color = LABEL_COLORS.get(label, "#ffffff")
        table[i + 1, len(col_labels) - 1].set_facecolor(color)
        table[i + 1, len(col_labels) - 1].set_text_props(fontweight="bold")

    ax.set_title("SVA Leaderboard — Top 10", fontsize=14, fontweight="bold", pad=20)

    plt.tight_layout()
    path = OUTPUT_DIR / "leaderboard_top10.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


# ============================================================
# FIGURE 7: Example Event Breakdown
# ============================================================

def fig_example_event(df):
    top_save = df[df["shot_result"].str.lower() == "savedshot"].sort_values("sva_score", ascending=False).iloc[0]
    neg_example = df[df["event_id"].astype(str) == "18909700001498"].iloc[0]

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    # Top left: Best save metrics
    ax = axes[0, 0]
    ax.axis("off")
    metrics = [
        ("Match", top_save["match"].replace("_", " – ")),
        ("Shot Speed", f"{top_save['ball_speed_kmh']:.0f} km/h"),
        ("Reaction Window", f"{top_save['reaction_window_s']:.2f}s"),
        ("Shot Threat", f"{top_save['shot_threat']:.3f}"),
        ("GK Execution", f"{top_save['gk_execution']:.3f}"),
        ("SVA Score", f"{top_save['sva_score']:.3f}"),
        ("Label", top_save["sva_label"]),
    ]
    y_pos = 0.9
    for label, value in metrics:
        ax.text(0.1, y_pos, f"{label}:", fontsize=10, fontweight="bold", transform=ax.transAxes)
        ax.text(0.6, y_pos, str(value), fontsize=10, transform=ax.transAxes)
        y_pos -= 0.12
    ax.set_title("Best Save — Event Breakdown", fontsize=11, fontweight="bold")

    # Top right: Best save sub-scores
    ax2 = axes[0, 1]
    categories = ["positioning_quality", "timing_quality", "movement_quality", "reach_quality", "body_shape_quality"]
    labels_cat = ["Positioning", "Timing", "Movement", "Reach", "Body Shape"]
    values = [top_save[c] for c in categories]
    colors = ["#2ecc71" if v >= 0.7 else "#f39c12" if v >= 0.5 else "#e74c3c" for v in values]
    bars = ax2.barh(labels_cat, values, color=colors, edgecolor="white", height=0.6)
    ax2.set_xlim(0, 1)
    ax2.set_xlabel("Quality Score (0–1)", fontsize=9)
    ax2.set_title("GK Execution Sub-Scores", fontsize=11, fontweight="bold")
    ax2.grid(axis="x", alpha=0.2)
    ax2.set_axisbelow(True)
    for bar, val in zip(bars, values):
        ax2.text(val + 0.02, bar.get_y() + bar.get_height() / 2, f"{val:.2f}", va="center", fontsize=9)

    # Bottom left: Negative example metrics
    ax3 = axes[1, 0]
    ax3.axis("off")
    metrics_neg = [
        ("Match", neg_example["match"].replace("_", " – ")),
        ("Shot Speed", f"{neg_example['ball_speed_kmh']:.0f} km/h"),
        ("Reaction Window", f"{neg_example['reaction_window_s']:.2f}s"),
        ("Shot Threat", f"{neg_example['shot_threat']:.3f}"),
        ("GK Execution", f"{neg_example['gk_execution']:.3f}"),
        ("SVA Score", f"{neg_example['sva_score']:.3f}"),
        ("Label", neg_example["sva_label"]),
    ]
    y_pos = 0.9
    for label, value in metrics_neg:
        ax3.text(0.1, y_pos, f"{label}:", fontsize=10, fontweight="bold", transform=ax3.transAxes)
        ax3.text(0.6, y_pos, str(value), fontsize=10, transform=ax3.transAxes)
        y_pos -= 0.12
    ax3.set_title("Negative Example — Event Breakdown", fontsize=11, fontweight="bold")

    # Bottom right: Negative example sub-scores
    ax4 = axes[1, 1]
    values_neg = [neg_example[c] for c in categories]
    colors_neg = ["#2ecc71" if v >= 0.7 else "#f39c12" if v >= 0.5 else "#e74c3c" for v in values_neg]
    bars_neg = ax4.barh(labels_cat, values_neg, color=colors_neg, edgecolor="white", height=0.6)
    ax4.set_xlim(0, 1)
    ax4.set_xlabel("Quality Score (0–1)", fontsize=9)
    ax4.set_title("GK Execution Sub-Scores", fontsize=11, fontweight="bold")
    ax4.grid(axis="x", alpha=0.2)
    ax4.set_axisbelow(True)
    for bar, val in zip(bars_neg, values_neg):
        ax4.text(val + 0.02, bar.get_y() + bar.get_height() / 2, f"{val:.2f}", va="center", fontsize=9)

    plt.tight_layout()
    path = OUTPUT_DIR / "example_event_breakdown.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


# ============================================================
# MAIN
# ============================================================

def main():
    print("\nGenerating presentation figures...")
    print(f"Input:  {INPUT_CSV}")
    print(f"Output: {OUTPUT_DIR}/\n")

    df = load_data()

    fig_scatter_threat_vs_execution(df)
    fig_sva_distribution(df)
    fig_radar_comparison(df)
    fig_pipeline_flowchart()
    fig_sva_formula()
    fig_leaderboard_table(df)
    fig_example_event(df)

    print(f"\nDone! {7} figures generated in {OUTPUT_DIR}/")


if __name__ == "__main__":
    main()

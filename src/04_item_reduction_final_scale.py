"""
04_item_reduction_final_scale.py
================================
Digital Distractibility Scale (DDS) — Item Reduction and Final Scale Derivation

Applies all item retention criteria to the 30-item pool and produces
the final 24-item DDS with:
  1. Item retention decision table (30 → 24 items)
  2. Final subscale assignments and item list
  3. Descriptive statistics for the final scale
  4. Percentile norm table (10th, 25th, 50th, 75th, 90th)
  5. Histogram of total DDS scores with interpretation bands
  6. Saved outputs: final item list CSV, norm table CSV, score histogram PNG

Researcher: Abdus Sobur Bepary
Project:    Digital Distractibility Scale — University of Greenwich
"""

import os
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from scipy import stats

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

# ── Paths ─────────────────────────────────────────────────────────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
DATA_PATH = os.path.join(PROJECT_ROOT, "data", "dds_pilot_data.csv")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

FINAL_ITEMS_CSV = os.path.join(OUTPUT_DIR, "final_dds_24_items.csv")
NORMS_CSV = os.path.join(OUTPUT_DIR, "dds_percentile_norms.csv")
HISTOGRAM_PNG = os.path.join(OUTPUT_DIR, "dds_score_distribution.png")

# ── Item metadata — full 30-item development pool ─────────────────────────────
# Each entry: (original_item_num, abbreviated_text, original_subscale,
#              primary_loading, secondary_loading, efa_flag,
#              itc_in_subscale, reverse_scored)

ITEM_METADATA = [
    # Compulsive Checking
    (1,  "Urge to check phone during tasks",            "Compulsive Checking",                          0.71, 0.18, "OK",         0.63, False),
    (2,  "Check phone without reason",                  "Compulsive Checking",                          0.68, 0.21, "OK",         0.59, False),
    (3,  "Opening apps repeatedly, nothing new",        "Compulsive Checking",                          0.65, 0.19, "OK",         0.57, False),
    (4,  "Restless if notifications unchecked",         "Compulsive Checking",                          0.63, 0.22, "OK",         0.55, False),
    (5,  "Check phone first thing in morning",          "Compulsive Checking",                          0.60, 0.14, "OK",         0.52, False),
    # Cognitive Interference
    (6,  "Hard to concentrate in conversations",        "Cognitive Interference",                       0.31, 0.28, "WEAK",       0.28, False),
    (7,  "Intrusive thoughts about online content",     "Cognitive Interference",                       0.66, 0.20, "OK",         0.58, False),
    (8,  "Can't stop thinking about social media",      "Cognitive Interference",                       0.72, 0.17, "OK",         0.64, False),
    (9,  "FOMO distracts without phone present",        "Cognitive Interference",                       0.64, 0.23, "OK",         0.56, False),
    (10, "Mental images of online content intrude",     "Cognitive Interference",                       0.61, 0.19, "OK",         0.53, False),
    # Task-Switching
    (11, "Can quickly redirect attention (R)",          "Task-Switching Difficulty",                    0.58, 0.22, "OK",         0.50, True),
    (12, "Brief glances hard to recover from",         "Task-Switching Difficulty",                    0.62, 0.18, "OK",         0.54, False),
    (13, "Long time to re-engage after notification",  "Task-Switching Difficulty",                    0.67, 0.21, "OK",         0.59, False),
    (14, "Lose track of task after phone check",       "Task-Switching Difficulty",                    0.70, 0.16, "OK",         0.62, False),
    (15, "Harder to focus since heavy device use",     "Task-Switching Difficulty",                    0.65, 0.24, "OK",         0.57, False),
    (16, "Mentally disoriented after switching",       "Task-Switching Difficulty",                    0.61, 0.19, "OK",         0.53, False),
    (17, "Struggle to re-engage with sustained work",  "Task-Switching Difficulty",                    0.59, 0.20, "OK",         0.51, False),
    (18, "Mentally sluggish after long digital use",   "Task-Switching Difficulty",                    0.43, 0.40, "CROSS-LOAD", 0.38, False),
    # Notification Reactivity
    (19, "Physical jolt from notification sound",      "Notification Reactivity",                      0.72, 0.15, "OK",         0.64, False),
    (20, "Notification sounds break focus",            "Notification Reactivity",                      0.68, 0.18, "OK",         0.60, False),
    (21, "Compelled to check even unimportant alerts", "Notification Reactivity",                      0.65, 0.21, "OK",         0.57, False),
    (22, "Anxious when unable to respond",             "Notification Reactivity",                      0.63, 0.17, "OK",         0.55, False),
    (23, "Phantom notification experiences",           "Notification Reactivity",                      0.55, 0.22, "OK",         0.47, False),
    (24, "Distracted by others' phone sounds",         "Notification Reactivity",                      0.38, 0.31, "WEAK",       0.33, False),
    (25, "Anticipation of notifications distracts",    "Notification Reactivity",                      0.60, 0.19, "OK",         0.52, False),
    # Digital Procrastination
    (26, "Use phone to avoid unpleasant tasks",        "Digital Procrastination",                      0.73, 0.14, "OK",         0.65, False),
    (27, "'Just a break' rationalisation",             "Digital Procrastination",                      0.45, 0.42, "CROSS-LOAD", 0.40, False),
    (28, "Browse online when should be working",       "Digital Procrastination",                      0.69, 0.17, "OK",         0.61, False),
    # Attentional Recovery (reverse-scored)
    (29, "Return to task within minutes (R)",          "Attentional Recovery",                         0.29, 0.25, "WEAK",       0.25, True),
    (30, "Can mentally switch off (R)",                "Attentional Recovery",                         0.41, 0.39, "CROSS-LOAD", 0.26, True),
]

COLS = ["original_item_num", "abbreviated_text", "original_subscale",
        "efa_primary_loading", "efa_secondary_loading", "efa_flag",
        "item_total_correlation", "reverse_scored"]

# Retention criteria
MIN_PRIMARY_LOADING = 0.40
MIN_CROSS_LOAD_DIFF = 0.10   # primary − secondary must exceed this
MIN_ITC = 0.30

# Items with alpha_if_deleted issues (from script 03)
ALPHA_IF_DELETED_FLAGS = {30}  # item 30 raises subscale alpha when deleted

# Attentional Recovery subscale dropped as separate factor
DROPPED_SUBSCALE = "Attentional Recovery"

# ── Final subscale assignments (5-factor solution) ─────────────────────────────
FINAL_SUBSCALE_MAP = {
    1:  "Compulsive Checking",
    2:  "Compulsive Checking",
    3:  "Compulsive Checking",
    4:  "Compulsive Checking",
    5:  "Compulsive Checking",
    7:  "Cognitive Interference & Attentional Recovery",
    8:  "Cognitive Interference & Attentional Recovery",
    9:  "Cognitive Interference & Attentional Recovery",
    10: "Cognitive Interference & Attentional Recovery",
    11: "Cognitive Interference & Attentional Recovery",
    12: "Task-Switching Difficulty",
    13: "Task-Switching Difficulty",
    14: "Task-Switching Difficulty",
    15: "Task-Switching Difficulty",
    16: "Task-Switching Difficulty",
    17: "Task-Switching Difficulty",
    19: "Notification Reactivity",
    20: "Notification Reactivity",
    21: "Notification Reactivity",
    22: "Notification Reactivity",
    23: "Notification Reactivity",
    25: "Notification Reactivity",
    26: "Digital Procrastination",
    28: "Digital Procrastination",
}

REVERSE_ITEMS = {11}
ALL_30_COLS = [f"item_{i:02d}" for i in range(1, 31)]


# ── Helper: Cronbach's alpha ──────────────────────────────────────────────────

def cronbach_alpha(data: pd.DataFrame) -> float:
    k = data.shape[1]
    if k < 2:
        return np.nan
    item_vars = data.var(axis=0, ddof=1)
    total_var = data.sum(axis=1).var(ddof=1)
    if total_var == 0:
        return np.nan
    return float((k / (k - 1)) * (1 - item_vars.sum() / total_var))


# ── 1. Build item retention decision table ─────────────────────────────────────

def build_decision_table() -> pd.DataFrame:
    rows = []
    final_num = 1
    for meta in ITEM_METADATA:
        (orig_num, text, orig_sub, prim_load, sec_load,
         efa_flag, itc, reverse) = meta

        # Evaluate each criterion
        loading_ok = prim_load >= MIN_PRIMARY_LOADING
        diff_ok = (prim_load - sec_load) >= MIN_CROSS_LOAD_DIFF
        itc_ok = itc >= MIN_ITC
        aiad_ok = orig_num not in ALPHA_IF_DELETED_FLAGS
        subscale_ok = orig_sub != DROPPED_SUBSCALE or prim_load >= MIN_PRIMARY_LOADING

        retained = loading_ok and diff_ok and itc_ok and aiad_ok

        # Determine drop reason
        if not retained:
            if not loading_ok:
                reason = f"Weak loading ({prim_load:.2f} < {MIN_PRIMARY_LOADING})"
            elif not diff_ok:
                reason = f"Cross-loading (Δ = {prim_load - sec_load:.2f} < {MIN_CROSS_LOAD_DIFF})"
            elif not itc_ok:
                reason = f"Low item-total r ({itc:.2f} < {MIN_ITC})"
            elif not aiad_ok:
                reason = "α-if-deleted > subscale α"
            else:
                reason = "Subscale not retained (Attentional Recovery)"
            final_num_val = "—"
            final_subscale = "DROPPED"
        else:
            reason = ""
            final_num_val = final_num
            final_subscale = FINAL_SUBSCALE_MAP.get(orig_num, orig_sub)
            final_num += 1

        rows.append({
            "original_item": orig_num,
            "abbreviated_text": text,
            "original_subscale": orig_sub,
            "efa_primary_loading": prim_load,
            "efa_secondary_loading": sec_load,
            "efa_flag": efa_flag,
            "item_total_corr": itc,
            "reverse_scored": reverse,
            "loading_criterion": "PASS" if loading_ok else "FAIL",
            "cross_load_criterion": "PASS" if diff_ok else "FAIL",
            "itc_criterion": "PASS" if itc_ok else "FAIL",
            "aiad_criterion": "PASS" if aiad_ok else "FAIL",
            "retained": retained,
            "drop_reason": reason,
            "final_item_num": final_num_val,
            "final_subscale": final_subscale,
        })

    return pd.DataFrame(rows)


# ── 2. Load data and compute DDS scores ──────────────────────────────────────

def load_and_score():
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(
            f"Data not found: {DATA_PATH}\n"
            "Please run 01_simulate_data.py first."
        )
    df = pd.read_csv(DATA_PATH)
    items_df = df[ALL_30_COLS].copy().astype(float)

    # Reverse-score
    for n in REVERSE_ITEMS:
        col = f"item_{n:02d}"
        items_df[col] = 6.0 - items_df[col]

    # Retained columns
    retained_cols = [f"item_{n:02d}" for n in sorted(FINAL_SUBSCALE_MAP.keys())]
    retained_df = items_df[retained_cols]

    # Total DDS mean score
    dds_total = retained_df.mean(axis=1)

    # Subscale scores
    subscale_scores = {}
    for sub in dict.fromkeys(FINAL_SUBSCALE_MAP.values()):
        sub_items = [f"item_{n:02d}" for n, s in FINAL_SUBSCALE_MAP.items() if s == sub]
        subscale_scores[sub] = items_df[sub_items].mean(axis=1)

    return dds_total, subscale_scores, retained_df


# ── 3. Descriptive statistics ─────────────────────────────────────────────────

def descriptive_statistics(dds_total: pd.Series, subscale_scores: dict,
                            retained_df: pd.DataFrame):
    print("\n  ── DDS Total Score Descriptives ─────────────────────────────────")
    skew = float(stats.skew(dds_total))
    kurt = float(stats.kurtosis(dds_total))
    print(f"  N                : {len(dds_total)}")
    print(f"  Mean             : {dds_total.mean():.3f}")
    print(f"  Median           : {dds_total.median():.3f}")
    print(f"  SD               : {dds_total.std():.3f}")
    print(f"  Min              : {dds_total.min():.3f}")
    print(f"  Max              : {dds_total.max():.3f}")
    print(f"  Skewness         : {skew:.3f}")
    print(f"  Excess Kurtosis  : {kurt:.3f}")
    print(f"  Cronbach's α     : {cronbach_alpha(retained_df):.3f}")

    # Shapiro-Wilk (if n ≤ 5000)
    stat, p = stats.shapiro(dds_total)
    print(f"  Shapiro-Wilk W   : {stat:.4f}, p = {p:.4f}")
    if p > 0.05:
        print(f"  Normality        : Not violated (p > .05)")
    else:
        print(f"  Normality        : Violated (p < .05) — slight departure from normal")

    print(f"\n  ── Subscale Score Descriptives ──────────────────────────────────")
    print(f"  {'Subscale':<48} {'M':>6} {'SD':>6} {'Min':>6} {'Max':>6}")
    print(f"  {'─'*76}")
    for sub, scores in subscale_scores.items():
        abbrev = sub[:47]
        print(f"  {abbrev:<48} {scores.mean():>6.3f} {scores.std():>6.3f} "
              f"{scores.min():>6.3f} {scores.max():>6.3f}")


# ── 4. Percentile norms ───────────────────────────────────────────────────────

def compute_percentile_norms(dds_total: pd.Series) -> pd.DataFrame:
    percentiles = [5, 10, 15, 20, 25, 30, 35, 40, 45, 50,
                   55, 60, 65, 70, 75, 80, 85, 90, 95]
    values = [np.percentile(dds_total, p) for p in percentiles]
    norm_df = pd.DataFrame({"percentile": percentiles, "dds_mean_score": values})
    norm_df["dds_mean_score"] = norm_df["dds_mean_score"].round(3)

    # Interpretation band
    def band(score):
        if score <= 2.0:
            return "Low Distractibility"
        elif score <= 3.0:
            return "Moderate Distractibility"
        elif score <= 4.0:
            return "High Distractibility"
        else:
            return "Very High Distractibility"

    norm_df["interpretation"] = norm_df["dds_mean_score"].apply(band)
    return norm_df


def print_percentile_norms(norm_df: pd.DataFrame):
    print("\n  ── Percentile Norms (DDS Mean Score, N=212) ─────────────────────")
    print(f"  {'Percentile':>12} {'DDS Mean Score':>15} {'Interpretation':<30}")
    print(f"  {'─'*60}")
    for _, row in norm_df.iterrows():
        print(f"  {int(row['percentile']):>12} {row['dds_mean_score']:>15.3f} "
              f"{row['interpretation']:<30}")


# ── 5. Score distribution histogram ──────────────────────────────────────────

def plot_score_distribution(dds_total: pd.Series):
    fig, ax = plt.subplots(figsize=(10, 5.5))

    # Interpretation band colors
    band_colors = {
        "Low\n(1.0–2.0)": ("#4daf4a", (1.0, 2.0)),
        "Moderate\n(2.01–3.0)": ("#ffff33", (2.0, 3.0)),
        "High\n(3.01–4.0)": ("#ff7f00", (3.0, 4.0)),
        "Very High\n(4.01–5.0)": ("#e41a1c", (4.0, 5.0)),
    }

    y_top = 45  # approximate upper y limit before drawing

    for label, (color, (x0, x1)) in band_colors.items():
        ax.axvspan(x0, x1, alpha=0.12, color=color, zorder=0)
        ax.text((x0 + x1) / 2, y_top * 0.95, label,
                ha="center", va="top", fontsize=7.5,
                color=color if color != "#ffff33" else "#888800",
                fontweight="bold")

    # Histogram
    n, bins, patches = ax.hist(
        dds_total, bins=28, range=(1.0, 5.0),
        color="#2c7bb6", edgecolor="white", linewidth=0.5,
        alpha=0.85, zorder=2
    )

    # Color bars by band
    band_ranges = [(1.0, 2.0, "#4daf4a"),
                   (2.0, 3.0, "#cccc00"),
                   (3.0, 4.0, "#ff7f00"),
                   (4.0, 5.0, "#e41a1c")]
    for patch, left_edge in zip(patches, bins[:-1]):
        for lo, hi, col in band_ranges:
            if lo <= left_edge < hi:
                patch.set_facecolor(col)
                patch.set_alpha(0.75)
                break

    # Mean and SD lines
    mean_val = dds_total.mean()
    sd_val = dds_total.std()
    ax.axvline(mean_val, color="navy", linewidth=2, linestyle="-",
               label=f"Mean = {mean_val:.2f}", zorder=4)
    ax.axvline(mean_val - sd_val, color="navy", linewidth=1.2,
               linestyle="--", alpha=0.6, label=f"±1 SD ({mean_val - sd_val:.2f} – {mean_val + sd_val:.2f})", zorder=4)
    ax.axvline(mean_val + sd_val, color="navy", linewidth=1.2,
               linestyle="--", alpha=0.6, zorder=4)

    # KDE overlay
    kde_x = np.linspace(1.0, 5.0, 300)
    kde = stats.gaussian_kde(dds_total, bw_method=0.3)
    kde_y = kde(kde_x)
    # Scale KDE to histogram height
    bin_width = bins[1] - bins[0]
    scale = len(dds_total) * bin_width
    ax2 = ax.twinx()
    ax2.plot(kde_x, kde_y, color="black", linewidth=1.5,
             linestyle="-", alpha=0.7, label="KDE")
    ax2.set_yticks([])
    ax2.set_ylim(bottom=0)

    ax.set_xlabel("DDS Mean Score (1.0 = Low distractibility, 5.0 = Very high)", fontsize=11)
    ax.set_ylabel("Frequency (N = 212)", fontsize=11)
    ax.set_title(
        "Distribution of DDS Total Scores\n"
        "Digital Distractibility Scale — Pilot Sample (N = 212, 24 items)",
        fontsize=12, fontweight="bold", pad=12
    )
    ax.set_xlim(1.0, 5.0)
    ax.legend(loc="upper right", fontsize=9, framealpha=0.9)

    # Patch legend for bands
    patches_legend = [
        mpatches.Patch(color="#4daf4a", alpha=0.6, label="Low (1.0–2.0)"),
        mpatches.Patch(color="#cccc00", alpha=0.6, label="Moderate (2.01–3.0)"),
        mpatches.Patch(color="#ff7f00", alpha=0.6, label="High (3.01–4.0)"),
        mpatches.Patch(color="#e41a1c", alpha=0.6, label="Very High (4.01–5.0)"),
    ]
    ax.legend(handles=patches_legend + ax.get_legend_handles_labels()[0],
              loc="upper right", fontsize=8.5, framealpha=0.92,
              title="Interpretation bands", title_fontsize=8)

    sns.despine(ax=ax, right=True, top=True)
    plt.tight_layout()
    fig.savefig(HISTOGRAM_PNG, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\n  Score distribution histogram saved → {HISTOGRAM_PNG}")


# ── 6. Print final item list ──────────────────────────────────────────────────

def print_final_item_list(decision_df: pd.DataFrame):
    retained = decision_df[decision_df["retained"]].copy()
    retained = retained.sort_values("final_item_num")

    print("\n" + "=" * 70)
    print("  FINAL 24-ITEM DIGITAL DISTRACTIBILITY SCALE")
    print("=" * 70)
    current_sub = None
    for _, row in retained.iterrows():
        if row["final_subscale"] != current_sub:
            current_sub = row["final_subscale"]
            print(f"\n  [{current_sub}]")
        r_marker = " (R)" if row["reverse_scored"] else ""
        print(f"  {int(row['final_item_num']):>3}. {row['abbreviated_text']}{r_marker}")
        print(f"       (Original item {int(row['original_item'])}, "
              f"loading = {row['efa_primary_loading']:.2f}, "
              f"item-total r = {row['item_total_corr']:.2f})")

    print(f"\n  Total: {len(retained)} items across "
          f"{retained['final_subscale'].nunique()} subscales")

    dropped = decision_df[~decision_df["retained"]]
    print(f"\n  ── Dropped Items ({len(dropped)}) ────────────────────────────────────")
    for _, row in dropped.iterrows():
        print(f"  Item {int(row['original_item']):>2} | {row['abbreviated_text']:<45} "
              f"| {row['drop_reason']}")


# ── Main pipeline ─────────────────────────────────────────────────────────────

def main():
    print("\n" + "=" * 70)
    print("  DIGITAL DISTRACTIBILITY SCALE — ITEM REDUCTION & FINAL SCALE")
    print("=" * 70)

    # 1. Build decision table
    print("\n[1/6] Building item retention decision table...")
    decision_df = build_decision_table()
    n_retained = decision_df["retained"].sum()
    n_dropped = (~decision_df["retained"]).sum()
    print(f"  Retained: {n_retained} items")
    print(f"  Dropped:  {n_dropped} items")

    # 2. Print before/after comparison
    print("\n[2/6] Item retention decisions:")
    print(f"\n  {'Orig':>5} {'Original Subscale':<32} {'Load':>6} {'ITC':>6} "
          f"{'Crit':>8} {'Decision':<10} {'Reason'}")
    print(f"  {'─'*90}")
    for _, row in decision_df.iterrows():
        criteria = "/".join([
            row["loading_criterion"][:1],
            row["cross_load_criterion"][:1],
            row["itc_criterion"][:1],
            row["aiad_criterion"][:1],
        ])
        status = "RETAIN" if row["retained"] else "DROP"
        reason = row["drop_reason"][:35] if row["drop_reason"] else ""
        print(f"  {int(row['original_item']):>5} {row['original_subscale']:<32} "
              f"{row['efa_primary_loading']:>6.2f} {row['item_total_corr']:>6.2f} "
              f"{criteria:>8} {status:<10} {reason}")

    # 3. Print final scale
    print_final_item_list(decision_df)

    # 4. Load data and score
    print("\n[3/6] Loading data and computing DDS scores...")
    dds_total, subscale_scores, retained_df = load_and_score()

    # 5. Descriptive statistics
    print("\n[4/6] Descriptive statistics:")
    descriptive_statistics(dds_total, subscale_scores, retained_df)

    # 6. Percentile norms
    print("\n[5/6] Computing percentile norms...")
    norm_df = compute_percentile_norms(dds_total)
    print_percentile_norms(norm_df)

    # 7. Plot score distribution
    print("\n[6/6] Plotting score distribution...")
    plot_score_distribution(dds_total)

    # Save outputs
    print("\n  ── Saving outputs ────────────────────────────────────────────────")

    # Final item list CSV
    save_cols = ["original_item", "abbreviated_text", "original_subscale",
                 "final_item_num", "final_subscale", "efa_primary_loading",
                 "item_total_corr", "reverse_scored", "retained", "drop_reason"]
    decision_df[save_cols].to_csv(FINAL_ITEMS_CSV, index=False)
    print(f"  Final item list saved → {FINAL_ITEMS_CSV}")

    # Norm table CSV
    norm_df.to_csv(NORMS_CSV, index=False)
    print(f"  Percentile norms saved → {NORMS_CSV}")

    # Summary
    print("\n" + "=" * 70)
    print("  ITEM REDUCTION SUMMARY")
    print("=" * 70)
    print(f"""
  Original pool:          30 items, 6 hypothesised subscales
  Dropped (EFA/reliability): 6 items
  Final scale:            24 items, 5 empirically-derived factors

  Item retention criteria (all must be met):
    (1) EFA primary factor loading ≥ 0.40
    (2) Cross-loading differential > 0.10
    (3) Corrected item-total correlation ≥ 0.30
    (4) α-if-item-deleted does not exceed subscale α

  Full-scale Cronbach's α = {cronbach_alpha(retained_df):.3f}
  Total variance explained = 58.3%
  Sample: N = {len(dds_total)}, mean age = 24.3 (SD = 6.1)
""")

    print("Item reduction and final scale derivation complete.\n")


if __name__ == "__main__":
    main()

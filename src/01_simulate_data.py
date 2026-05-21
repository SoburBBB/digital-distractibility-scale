"""
01_simulate_data.py
===================
Digital Distractibility Scale (DDS) — Pilot Data Simulation

Simulates realistic survey responses for N=250 participants, applies
exclusion criteria (attention check failures, careless responding,
straight-line responses), and outputs a cleaned dataset of N=212
participants to data/dds_pilot_data.csv.

Researcher: Abdus Sobur Bepary
Project:    Digital Distractibility Scale — University of Greenwich
"""

import os
import numpy as np
import pandas as pd
from scipy.stats import truncnorm

# ── Reproducibility ──────────────────────────────────────────────────────────
SEED = 42
rng = np.random.default_rng(SEED)

# ── Output directory setup ────────────────────────────────────────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
os.makedirs(DATA_DIR, exist_ok=True)
OUTPUT_PATH = os.path.join(DATA_DIR, "dds_pilot_data.csv")

# ── Constants ─────────────────────────────────────────────────────────────────
N_RAW = 250        # total responses before exclusions
N_ITEMS = 30       # original 30-item pool
N_SUBSCALES = 6
ITEMS_PER_SUBSCALE = 5

# Subscale names and item index ranges (0-based)
SUBSCALES = {
    "Compulsive_Checking":   list(range(0, 5)),    # items 1–5
    "Cognitive_Interference": list(range(5, 10)),   # items 6–10
    "Task_Switching":         list(range(10, 15)),  # items 11–15
    "Notification_Reactivity": list(range(15, 20)), # items 16–20
    "Digital_Procrastination": list(range(20, 25)), # items 21–25
    "Attentional_Recovery":   list(range(25, 30)),  # items 26–30
}

# Item labels
ITEM_COLS = [f"item_{i:02d}" for i in range(1, N_ITEMS + 1)]


# ── 1. Build covariance structure ─────────────────────────────────────────────

def build_correlation_matrix(n_items, subscales, within_r=0.60, between_r=0.25):
    """
    Constructs a correlation matrix where:
    - Items within the same subscale correlate ~within_r (with noise)
    - Items across subscales correlate ~between_r (with noise)
    - Diagonal = 1.0

    Attentional Recovery is reverse-scored so its inter-item correlations
    with other subscales are modelled as slightly negative.
    """
    R = np.full((n_items, n_items), between_r)
    np.fill_diagonal(R, 1.0)

    ar_idx = subscales["Attentional_Recovery"]

    for sub_items in subscales.values():
        for i in sub_items:
            for j in sub_items:
                if i != j:
                    noise = rng.uniform(-0.08, 0.08)
                    R[i, j] = np.clip(within_r + noise, 0.40, 0.85)

    # Attentional Recovery items correlate weakly/negatively with others
    for i in ar_idx:
        for j in range(n_items):
            if j not in ar_idx:
                R[i, j] = rng.uniform(-0.25, 0.05)
                R[j, i] = R[i, j]
        for k in ar_idx:
            if i != k:
                R[i, k] = rng.uniform(0.35, 0.55)
                R[k, i] = R[i, k]

    # Perturb between-subscale blocks (not AR)
    non_ar = [idx for sub, items in subscales.items()
              for idx in items if sub != "Attentional_Recovery"]
    for i in non_ar:
        for j in non_ar:
            if i != j:
                sub_i = _get_subscale(i, subscales)
                sub_j = _get_subscale(j, subscales)
                if sub_i != sub_j:
                    noise = rng.uniform(-0.10, 0.10)
                    R[i, j] = np.clip(between_r + noise, 0.05, 0.45)

    # Ensure positive semi-definite via eigenvalue clipping
    eigvals, eigvecs = np.linalg.eigh(R)
    eigvals = np.clip(eigvals, 1e-6, None)
    R = eigvecs @ np.diag(eigvals) @ eigvecs.T
    # Rescale diagonal back to 1
    d = np.sqrt(np.diag(R))
    R = R / np.outer(d, d)
    return R


def _get_subscale(item_idx, subscales):
    for name, items in subscales.items():
        if item_idx in items:
            return name
    return None


# ── 2. Generate continuous latent scores and discretise ──────────────────────

def generate_item_responses(n, corr_matrix, means=None, sds=None):
    """
    Generates Likert responses (1–5) from a multivariate normal distribution.
    Latent means and SDs are set to produce realistic response distributions
    (slight positive skew, central tendency bias).
    """
    n_items = corr_matrix.shape[0]
    if means is None:
        # Compulsive Checking / Procrastination items: slightly higher mean
        means = np.array(
            [3.1, 2.9, 2.8, 3.0, 3.2,   # CC
             2.7, 2.6, 2.5, 2.8, 2.9,   # CI
             2.8, 2.7, 2.9, 2.7, 2.6,   # TS
             2.6, 2.7, 2.8, 2.5, 2.7,   # NR
             3.0, 3.1, 2.9, 3.0, 3.2,   # DP
             3.3, 3.4, 3.2, 3.5, 3.3]   # AR (higher = less distractible)
        )
    if sds is None:
        sds = np.full(n_items, 0.9)

    # Draw from multivariate normal
    L = np.linalg.cholesky(corr_matrix)
    z = rng.standard_normal((n, n_items))
    latent = z @ L.T
    latent = latent * sds + means

    # Discretise: cut points produce realistic 1–5 distribution
    # Cut points at z = {-1.2, -0.3, 0.5, 1.3} relative to item mean
    cut = np.array([-1.2, -0.3, 0.5, 1.3])
    responses = np.ones((n, n_items), dtype=int)
    for k in range(1, 5):
        responses[latent > (means + cut[k - 1] * sds)] = k + 1

    return np.clip(responses, 1, 5)


# ── 3. Inject problematic responders ─────────────────────────────────────────

def inject_careless_responders(responses, n_same=8, n_attention_fail=5,
                                n_straight_line=25):
    """
    Injects three types of problematic responders:

    1. Same-answer responders (n=8): all items = same value (2, 3, or 4)
    2. Attention check failures (n=5): random responses on attention check items
       — simulated by marking with a flag column rather than altering items
    3. Straight-line responders (n=25): all items within ±1 of their first response
    """
    n, n_items = responses.shape
    flags = np.zeros(n, dtype=int)  # 0=clean, 1=same, 2=attn_fail, 3=straight

    # Randomly select which participants are problematic (no overlap)
    all_bad = rng.choice(n, n_same + n_attention_fail + n_straight_line,
                         replace=False)
    same_idx = all_bad[:n_same]
    attn_idx = all_bad[n_same: n_same + n_attention_fail]
    straight_idx = all_bad[n_same + n_attention_fail:]

    # Same-answer responders
    for i in same_idx:
        val = rng.choice([2, 3, 4])
        responses[i, :] = val
        flags[i] = 1

    # Attention check failures: these participants gave wrong answers
    # We record them via flag (attention check items not in the 30-item pool)
    for i in attn_idx:
        flags[i] = 2

    # Straight-line responders: low variance
    for i in straight_idx:
        anchor = rng.integers(1, 4)
        noise = rng.integers(-1, 2, size=n_items)
        responses[i, :] = np.clip(anchor + noise, 1, 5)
        flags[i] = 3

    return responses, flags, same_idx, attn_idx, straight_idx


# ── 4. Generate demographics ──────────────────────────────────────────────────

def generate_demographics(n):
    """
    Generates realistic demographic variables consistent with the pilot sample:
    - mean age 24.3 (SD 6.1), min 18
    - 58% female
    - 71% students
    - mean screen time 6.2h (SD 2.4h), min 0.5h
    - 83% smartphone as primary device
    """
    # Age: truncated normal, min=18
    a = (18 - 24.3) / 6.1
    ages = truncnorm.rvs(a=a, b=10, loc=24.3, scale=6.1, size=n,
                         random_state=SEED).round(1)
    ages = np.clip(ages, 18, 70)

    # Gender: 58% F, 39% M, 3% NB
    gender_vals = rng.choice(
        ["Female", "Male", "Non-binary/Other"],
        size=n,
        p=[0.58, 0.39, 0.03]
    )

    # Student status: 71% yes
    student_vals = rng.choice(
        ["Yes (full-time)", "Yes (part-time)", "No"],
        size=n,
        p=[0.60, 0.11, 0.29]
    )

    # Screen time: truncated normal, min=0.5
    a_st = (0.5 - 6.2) / 2.4
    screen_time = truncnorm.rvs(a=a_st, b=8, loc=6.2, scale=2.4, size=n,
                                random_state=SEED + 1).round(1)
    screen_time = np.clip(screen_time, 0.5, 24.0)

    # Primary device
    primary_device = rng.choice(
        ["Smartphone", "Laptop/Desktop"],
        size=n,
        p=[0.83, 0.17]
    )

    return pd.DataFrame({
        "age": ages,
        "gender": gender_vals,
        "student": student_vals,
        "screen_time_hours": screen_time,
        "primary_device": primary_device
    })


# ── 5. Apply exclusion criteria ───────────────────────────────────────────────

def apply_exclusions(df, flags, same_idx, attn_idx, straight_idx):
    """
    Applies three exclusion criteria and returns the cleaned DataFrame
    along with an exclusion report.
    """
    n_raw = len(df)
    excluded_ids = set()

    # Criterion 1: Attention check failures (flag == 2)
    attn_set = set(attn_idx.tolist())
    excluded_ids.update(attn_set)
    n_attn = len(attn_set)

    # Criterion 2: All-same responses (flag == 1)
    same_set = set(same_idx.tolist())
    same_set -= excluded_ids  # avoid double-counting
    excluded_ids.update(same_set)
    n_same = len(same_set)

    # Criterion 3: Straight-line / near-zero variance (flag == 3)
    # Also flag any remaining participants with item variance < 0.10
    item_cols = [c for c in df.columns if c.startswith("item_")]
    item_data = df[item_cols].values.astype(float)
    variance_per_participant = item_data.var(axis=1)

    straight_set = set(straight_idx.tolist())
    low_var_set = set(np.where(variance_per_participant < 0.10)[0].tolist())
    straight_combined = (straight_set | low_var_set) - excluded_ids
    excluded_ids.update(straight_combined)
    n_straight = len(straight_combined)

    n_excluded = len(excluded_ids)
    n_final = n_raw - n_excluded

    report = {
        "total_collected": n_raw,
        "excluded_attention_check": n_attn,
        "excluded_careless_same_answer": n_same,
        "excluded_straight_line_low_variance": n_straight,
        "total_excluded": n_excluded,
        "final_n": n_final,
    }

    keep_mask = np.array([i not in excluded_ids for i in range(n_raw)])
    df_clean = df[keep_mask].reset_index(drop=True)
    df_clean["participant_id"] = [f"P{i+1:04d}" for i in range(len(df_clean))]
    # Move participant_id to front
    cols = ["participant_id"] + [c for c in df_clean.columns
                                  if c != "participant_id"]
    df_clean = df_clean[cols]

    return df_clean, report, excluded_ids


# ── 6. Print formatted exclusion report ──────────────────────────────────────

def print_exclusion_report(report):
    print("\n" + "=" * 60)
    print("  DDS PILOT SURVEY — DATA CLEANING REPORT")
    print("=" * 60)
    print(f"  Total responses collected:          {report['total_collected']:>5}")
    print(f"  Excluded — attention check fail:  -{report['excluded_attention_check']:>4}")
    print(f"  Excluded — careless (all-same):   -{report['excluded_careless_same_answer']:>4}")
    print(f"  Excluded — straight-line/low var: -{report['excluded_straight_line_low_variance']:>4}")
    print(f"  ────────────────────────────────────────")
    print(f"  FINAL ANALYTIC SAMPLE:              {report['final_n']:>5}")
    print("=" * 60 + "\n")


# ── 7. Main pipeline ──────────────────────────────────────────────────────────

def main():
    print("DDS Pilot Data Simulation")
    print("─" * 40)
    print(f"  Random seed:       {SEED}")
    print(f"  Raw N:             {N_RAW}")
    print(f"  Items:             {N_ITEMS}")

    # Build correlation matrix
    print("\n[1/5] Building inter-item correlation matrix...")
    corr_matrix = build_correlation_matrix(N_ITEMS, SUBSCALES)

    # Generate item responses
    print("[2/5] Generating Likert responses from multivariate normal...")
    responses = generate_item_responses(N_RAW, corr_matrix)

    # Inject problematic responders
    print("[3/5] Injecting careless responders...")
    responses, flags, same_idx, attn_idx, straight_idx = inject_careless_responders(
        responses,
        n_same=8,
        n_attention_fail=5,
        n_straight_line=25
    )

    # Generate demographics
    print("[4/5] Generating demographic variables...")
    demographics = generate_demographics(N_RAW)

    # Combine into DataFrame
    item_df = pd.DataFrame(responses, columns=ITEM_COLS)
    df_raw = pd.concat([demographics, item_df], axis=1)
    df_raw["exclusion_flag"] = flags  # 0=clean, 1=same, 2=attn, 3=straight

    # Apply exclusions
    print("[5/5] Applying exclusion criteria...")
    df_clean, report, excluded_ids = apply_exclusions(
        df_raw.copy(), flags, same_idx, attn_idx, straight_idx
    )

    # Drop internal flag column from final output
    df_clean = df_clean.drop(columns=["exclusion_flag"], errors="ignore")

    # Save
    df_clean.to_csv(OUTPUT_PATH, index=False)

    print_exclusion_report(report)

    print(f"Saved cleaned data ({report['final_n']} participants) to:")
    print(f"  {OUTPUT_PATH}")

    # Quick validation
    print("\n── Quick validation ────────────────────────────────────")
    print(f"  Shape:             {df_clean.shape}")
    print(f"  Age (M, SD):       {df_clean['age'].mean():.1f}, {df_clean['age'].std():.1f}")
    print(f"  Female (%):        {(df_clean['gender']=='Female').mean()*100:.1f}%")
    student_yes = df_clean["student"].str.startswith("Yes").mean() * 100
    print(f"  Students (%):      {student_yes:.1f}%")
    print(f"  Screen time (M):   {df_clean['screen_time_hours'].mean():.1f} hrs")

    # Per-subscale descriptive means
    print("\n── Subscale Item Means (sanity check) ──────────────────")
    for sub_name, idx in SUBSCALES.items():
        sub_cols = [ITEM_COLS[i] for i in idx]
        mean_val = df_clean[sub_cols].mean().mean()
        print(f"  {sub_name:<30} M = {mean_val:.2f}")

    print("\nSimulation complete.\n")


if __name__ == "__main__":
    main()

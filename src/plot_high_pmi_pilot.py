import csv
import math
import sys
from pathlib import Path

import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parent.parent
INPUT_PATH = PROJECT_ROOT / "results" / "high_pmi_pilot_metrics.csv"
PLOTS_DIR = PROJECT_ROOT / "results" / "plots"


def parse_bool(raw: str) -> bool:
    return raw.strip().lower() == "true"


def quantile(sorted_values: list[float], q: float) -> float:
    if not sorted_values:
        raise ValueError("quantile requires at least one value")
    position = (len(sorted_values) - 1) * q
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return sorted_values[lower]
    weight = position - lower
    return sorted_values[lower] * (1 - weight) + sorted_values[upper] * weight


def build_buckets(rows: list[dict[str, str]]) -> list[tuple[str, list[dict[str, str]]]]:
    pmi_values = sorted(float(row["pmi"]) for row in rows)
    if len(pmi_values) < 8:
        raise ValueError("Need at least 8 single-token rows to build stable PMI quantile buckets.")

    q1 = quantile(pmi_values, 0.25)
    q2 = quantile(pmi_values, 0.50)
    q3 = quantile(pmi_values, 0.75)
    boundaries = sorted(set([q1, q2, q3]))
    if len(boundaries) < 3:
        raise ValueError("PMI values do not have enough spread to form quantile buckets.")

    buckets = [
        (f"<= {boundaries[0]:.2f}", []),
        (f"{boundaries[0]:.2f}–{boundaries[1]:.2f}", []),
        (f"{boundaries[1]:.2f}–{boundaries[2]:.2f}", []),
        (f"> {boundaries[2]:.2f}", []),
    ]

    for row in rows:
        pmi = float(row["pmi"])
        if pmi <= boundaries[0]:
            buckets[0][1].append(row)
        elif pmi <= boundaries[1]:
            buckets[1][1].append(row)
        elif pmi <= boundaries[2]:
            buckets[2][1].append(row)
        else:
            buckets[3][1].append(row)

    return buckets


def median(values: list[float]) -> float:
    ordered = sorted(values)
    n = len(ordered)
    mid = n // 2
    if n % 2 == 1:
        return ordered[mid]
    return (ordered[mid - 1] + ordered[mid]) / 2


def load_single_token_rows() -> list[dict[str, str]]:
    if not INPUT_PATH.exists():
        raise FileNotFoundError(f"Missing metrics CSV: {INPUT_PATH}. Run python src/eval_high_pmi_pilot.py first.")

    with INPUT_PATH.open(newline="") as handle:
        rows = list(csv.DictReader(handle))

    single_token_rows = [row for row in rows if parse_bool(row["is_single_token_head"])]
    if not single_token_rows:
        raise ValueError("No single-token rows found in metrics CSV.")
    return single_token_rows


def main() -> int:
    try:
        rows = load_single_token_rows()
        buckets = build_buckets(rows)
    except (FileNotFoundError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 1

    labels = [label for label, _ in buckets]
    top1_rates = []
    median_ranks = []
    for _, bucket_rows in buckets:
        if not bucket_rows:
            top1_rates.append(0.0)
            median_ranks.append(float("nan"))
            continue
        top1_hits = [1.0 if parse_bool(row["top1_hit"]) else 0.0 for row in bucket_rows]
        ranks = [float(row["rank_after_modifier"]) for row in bucket_rows]
        top1_rates.append(sum(top1_hits) / len(top1_hits))
        median_ranks.append(median(ranks))

    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(labels, top1_rates, color="steelblue")
    ax.set_ylabel("Top-1 hit rate")
    ax.set_xlabel("PMI bucket")
    ax.set_title("High-PMI Pilot: Top-1 Hit Rate by PMI Bucket")
    ax.set_ylim(0, 1)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "high_pmi_top1_by_bucket.png", dpi=150, bbox_inches="tight")
    plt.close()

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(labels, median_ranks, color="darkorange")
    ax.set_ylabel("Median rank_after_modifier")
    ax.set_xlabel("PMI bucket")
    ax.set_title("High-PMI Pilot: Median Rank by PMI Bucket")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "high_pmi_rank_by_bucket.png", dpi=150, bbox_inches="tight")
    plt.close()

    print(f"Wrote pilot plots to: {PLOTS_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

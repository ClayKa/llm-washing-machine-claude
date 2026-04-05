import csv
import math
import statistics
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
INPUT_PATH = PROJECT_ROOT / "results" / "high_pmi_pilot_metrics.csv"
ANALYSIS_DIR = PROJECT_ROOT / "results" / "analysis"

FUNCTION_WORDS = {
    "the", "a", "an", "of", "to", "in", "on", "for", "from", "and", "or", "that", "this",
    "these", "those", "is", "are", "was", "were", "be", "been", "being", "have", "has", "had",
    "may", "might", "would", "should", "they", "them", "their", "she", "he", "we", "you",
    "which", "who", "when", "where", "after", "before",
}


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


def rank(values: list[float]) -> list[float]:
    ordered = sorted(enumerate(values), key=lambda item: item[1])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(ordered):
        j = i
        while j + 1 < len(ordered) and ordered[j + 1][1] == ordered[i][1]:
            j += 1
        avg_rank = (i + j + 2) / 2.0
        for k in range(i, j + 1):
            ranks[ordered[k][0]] = avg_rank
        i = j + 1
    return ranks


def spearman_correlation(xs: list[float], ys: list[float]) -> float:
    rx = rank(xs)
    ry = rank(ys)
    mx = statistics.mean(rx)
    my = statistics.mean(ry)
    cov = sum((x - mx) * (y - my) for x, y in zip(rx, ry))
    var_x = sum((x - mx) ** 2 for x in rx)
    var_y = sum((y - my) ** 2 for y in ry)
    if var_x == 0 or var_y == 0:
        return float("nan")
    return cov / math.sqrt(var_x * var_y)


def classify_phrase_family(row: dict[str, str]) -> str:
    modifier = row["modifier"].lower()
    head = row["head"].lower()
    pmi = float(row["pmi"])
    if modifier in FUNCTION_WORDS or head in FUNCTION_WORDS:
        return "syntactic_template"
    if modifier.isalpha() and head.isalpha() and pmi >= 8.0:
        return "named_or_lexical_phrase"
    return "other"


def load_rows() -> list[dict[str, str]]:
    if not INPUT_PATH.exists():
        raise FileNotFoundError(f"Missing pilot metrics CSV: {INPUT_PATH}. Run python src/eval_high_pmi_pilot.py first.")

    with INPUT_PATH.open(newline="") as handle:
        rows = list(csv.DictReader(handle))

    for row in rows:
        row["phrase_family"] = classify_phrase_family(row)
    return rows


def print_top(rows: list[dict[str, str]], column: str, count: int, title: str) -> None:
    print(f"\n{title}")
    for row in sorted(rows, key=lambda item: float(item[column]), reverse=True)[:count]:
        print(f"  {row['phrase_text']}: {column}={float(row[column]):.6f}, family={row['phrase_family']}")


def grouped_summary(rows: list[dict[str, str]]) -> list[tuple[str, int, float, float]]:
    groups: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        groups.setdefault(row["phrase_family"], []).append(row)

    summary = []
    for family in sorted(groups):
        items = groups[family]
        summary.append(
            (
                family,
                len(items),
                statistics.mean(float(item["pmi"]) for item in items),
                statistics.mean(float(item["priming_logprob_diff"]) for item in items),
            )
        )
    return summary


def write_subset_csv(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "phrase_text",
        "pmi",
        "priming_logprob_diff",
        "is_single_token_head",
        "head_num_tokens",
        "evaluation_type",
        "phrase_family",
    ]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row[field] for field in fieldnames})


def write_markdown_summary(
    path: Path,
    correlation: float,
    lexical_rows: list[dict[str, str]],
    syntactic_rows: list[dict[str, str]],
    high_pmi_low_priming: list[dict[str, str]],
    low_pmi_high_priming: list[dict[str, str]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sections = [
        f"# High-PMI Pilot Summary\n\nHeadline Spearman correlation: `{correlation:.6f}`\n",
        "## Strongest lexical/named phrases\n" + "\n".join(
            f"- {row['phrase_text']} (PMI={float(row['pmi']):.3f}, diff={float(row['priming_logprob_diff']):.3f})"
            for row in lexical_rows[:5]
        ),
        "\n## Strongest syntactic-template phrases\n" + "\n".join(
            f"- {row['phrase_text']} (PMI={float(row['pmi']):.3f}, diff={float(row['priming_logprob_diff']):.3f})"
            for row in syntactic_rows[:5]
        ),
        "\n## High-PMI low-priming counterexamples\n" + "\n".join(
            f"- {row['phrase_text']} (PMI={float(row['pmi']):.3f}, diff={float(row['priming_logprob_diff']):.3f})"
            for row in high_pmi_low_priming[:5]
        ),
        "\n## Low-PMI high-priming counterexamples\n" + "\n".join(
            f"- {row['phrase_text']} (PMI={float(row['pmi']):.3f}, diff={float(row['priming_logprob_diff']):.3f})"
            for row in low_pmi_high_priming[:5]
        ),
    ]
    path.write_text("\n".join(sections) + "\n")


def main() -> int:
    try:
        rows = load_rows()
    except FileNotFoundError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    total_rows = len(rows)
    single_count = sum(parse_bool(row["is_single_token_head"]) for row in rows)
    multi_count = total_rows - single_count
    pmi_values = [float(row["pmi"]) for row in rows]
    priming_values = [float(row["priming_logprob_diff"]) for row in rows]
    correlation = spearman_correlation(pmi_values, priming_values)
    mean_diff = statistics.mean(priming_values)
    median_diff = statistics.median(priming_values)

    print(f"Total rows: {total_rows}")
    print(f"Single-token heads: {single_count}")
    print(f"Multi-token heads: {multi_count}")
    print(f"Spearman correlation (pmi vs priming_logprob_diff): {correlation:.6f}")
    print(f"Mean priming_logprob_diff: {mean_diff:.6f}")
    print(f"Median priming_logprob_diff: {median_diff:.6f}")

    print_top(rows, "pmi", 10, "Top 10 by PMI")
    print_top(rows, "priming_logprob_diff", 10, "Top 10 by priming_logprob_diff")

    sorted_by_pmi_desc = sorted(rows, key=lambda row: float(row["pmi"]), reverse=True)
    sorted_by_priming_desc = sorted(rows, key=lambda row: float(row["priming_logprob_diff"]), reverse=True)
    sorted_by_priming_asc = sorted(rows, key=lambda row: float(row["priming_logprob_diff"]))

    high_pmi_threshold = quantile(sorted(pmi_values), 0.75)
    low_pmi_threshold = quantile(sorted(pmi_values), 0.50)
    high_pmi_rows = [row for row in rows if float(row["pmi"]) >= high_pmi_threshold]
    low_pmi_rows = [row for row in rows if float(row["pmi"]) <= low_pmi_threshold]

    top_pmi_rows = sorted_by_pmi_desc[:10]
    top_priming_rows = sorted_by_priming_desc[:10]
    high_pmi_low_priming_rows = sorted(high_pmi_rows, key=lambda row: float(row["priming_logprob_diff"]))[:10]
    low_pmi_high_priming_rows = sorted(low_pmi_rows, key=lambda row: float(row["priming_logprob_diff"]), reverse=True)[:10]

    lexical_rows = [
        row for row in sorted_by_priming_desc if row["phrase_family"] == "named_or_lexical_phrase"
    ]
    syntactic_rows = [
        row for row in sorted_by_priming_desc if row["phrase_family"] == "syntactic_template"
    ]

    summary = grouped_summary(rows)
    print("\nGrouped summary by phrase_family")
    for family, count, mean_pmi, mean_priming in summary:
        print(
            f"  {family}: count={count}, mean_pmi={mean_pmi:.6f}, "
            f"mean_priming_logprob_diff={mean_priming:.6f}"
        )

    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    write_subset_csv(ANALYSIS_DIR / "top_pmi_phrases.csv", top_pmi_rows)
    write_subset_csv(ANALYSIS_DIR / "top_priming_phrases.csv", top_priming_rows)
    write_subset_csv(ANALYSIS_DIR / "high_pmi_low_priming.csv", high_pmi_low_priming_rows)
    write_subset_csv(ANALYSIS_DIR / "low_pmi_high_priming.csv", low_pmi_high_priming_rows)
    write_markdown_summary(
        ANALYSIS_DIR / "high_pmi_pilot_summary.md",
        correlation,
        lexical_rows,
        syntactic_rows,
        high_pmi_low_priming_rows,
        low_pmi_high_priming_rows,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

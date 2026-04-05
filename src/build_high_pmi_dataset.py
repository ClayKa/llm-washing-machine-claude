"""
Build a tokenization-aware high-PMI pilot dataset from WikiText-103 raw.

PMI is computed over lowercase whitespace-tokenized corpus counts as:
PMI(w1, w2) = log2((freq_bigram / N) / ((freq_modifier / N) * (freq_head / N))),
where N is the total unigram token count in the corpus.
"""

import csv
import json
import math
import os
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_PATH = PROJECT_ROOT / "data" / "high_pmi_pilot.csv"
TOKEN_PATTERN = re.compile(r"\S+")
TARGET_PER_BUCKET = 65
PMI_BUCKETS = [
    ("low", 2.0, 4.0),
    ("mid", 4.0, 8.0),
    ("high", 8.0, math.inf),
]
STOPWORDS = {
    "the", "a", "an", "of", "to", "in", "on", "for", "from", "at", "by", "with",
    "and", "or", "but", "that", "this", "these", "those", "is", "are", "was", "were",
    "be", "been", "being", "as", "if", "than", "then", "into", "onto", "during",
    "after", "before", "under", "over", "through", "about", "between", "among",
}


def whitespace_tokens(text: str) -> list[str]:
    return TOKEN_PATTERN.findall(text.lower())


def is_valid_word(token: str) -> bool:
    return token.isalpha() and len(token) > 2


def compute_pmi(freq_modifier: int, freq_head: int, freq_bigram: int, total_tokens: int) -> float:
    return math.log2(((freq_bigram / total_tokens) / ((freq_modifier / total_tokens) * (freq_head / total_tokens))))


def load_corpus_counts() -> tuple[Counter[str], Counter[tuple[str, str]], int]:
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError(
            "Failed to import Hugging Face datasets in the current Python environment."
        ) from exc

    try:
        dataset = load_dataset("wikitext", "wikitext-103-raw-v1", split="train+validation+test")
    except Exception as exc:
        raise RuntimeError(f"Failed to load WikiText corpus: {exc}") from exc

    unigram_counts: Counter[str] = Counter()
    bigram_counts: Counter[tuple[str, str]] = Counter()
    total_tokens = 0

    for row in dataset:
        tokens = whitespace_tokens(row.get("text", ""))
        if not tokens:
            continue
        unigram_counts.update(tokens)
        total_tokens += len(tokens)
        bigram_counts.update(zip(tokens[:-1], tokens[1:]))

    return unigram_counts, bigram_counts, total_tokens


def load_tokenizer() -> Any:
    try:
        import transformers
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "Failed to import transformers/GPT-2 tokenizer in the current Python environment. "
            "Use an environment with compatible transformers and huggingface-hub versions."
        ) from exc

    if not hasattr(transformers, "TRANSFORMERS_CACHE"):
        hf_home = Path(os.environ["HF_HOME"]).expanduser() if os.environ.get("HF_HOME") else Path.home() / ".cache" / "huggingface"
        transformers.TRANSFORMERS_CACHE = str(hf_home / "transformers")

    return AutoTokenizer.from_pretrained("gpt2")


def is_base_eligible_bigram(modifier: str, head: str, freq_bigram: int) -> bool:
    return freq_bigram >= 5 and is_valid_word(modifier) and is_valid_word(head)


def collect_candidates(
    unigram_counts: Counter[str], bigram_counts: Counter[tuple[str, str]], total_tokens: int
) -> tuple[list[dict[str, str]], int, int]:
    candidates: list[dict[str, str]] = []
    eligible_before_stopword_filter = 0
    for (modifier, head), freq_bigram in bigram_counts.items():
        if not is_base_eligible_bigram(modifier, head, freq_bigram):
            continue
        eligible_before_stopword_filter += 1

        if modifier in STOPWORDS or head in STOPWORDS:
            continue

        freq_modifier = unigram_counts[modifier]
        freq_head = unigram_counts[head]
        if freq_modifier == 0 or freq_head == 0:
            continue

        pmi = compute_pmi(freq_modifier, freq_head, freq_bigram, total_tokens)
        candidates.append(
            {
                "phrase_text": f"{modifier} {head}",
                "modifier": modifier,
                "head": head,
                "pmi": pmi,
                "freq_modifier": freq_modifier,
                "freq_head": freq_head,
                "freq_bigram": freq_bigram,
            }
        )

    return candidates, eligible_before_stopword_filter, len(candidates)


def sample_buckets(candidates: list[dict[str, str]]) -> list[dict[str, str]]:
    sampled: list[dict[str, str]] = []
    for _, lower, upper in PMI_BUCKETS:
        bucket = [
            row for row in candidates
            if row["pmi"] >= lower and row["pmi"] < upper
        ]
        bucket.sort(key=lambda row: (-row["freq_bigram"], -row["pmi"], row["phrase_text"]))
        sampled.extend(bucket[:TARGET_PER_BUCKET])
    return sampled


def add_tokenization(rows: list[dict[str, str]], tokenizer: Any) -> list[dict[str, str]]:
    output_rows: list[dict[str, str]] = []
    for row in rows:
        phrase_parts = row["phrase_text"].split()
        if len(phrase_parts) != 2:
            print(f"Skipping phrase with non-bigram shape: {row['phrase_text']!r}", file=sys.stderr)
            continue

        head_token_ids = tokenizer.encode(" " + row["head"], add_special_tokens=False)
        output_rows.append(
            {
                "phrase_text": row["phrase_text"],
                "modifier": row["modifier"],
                "head": row["head"],
                "head_token_ids": json.dumps(head_token_ids),
                "head_num_tokens": str(len(head_token_ids)),
                "is_single_token_head": str(len(head_token_ids) == 1),
                "pmi": f"{row['pmi']:.6f}",
                "freq_modifier": str(row["freq_modifier"]),
                "freq_head": str(row["freq_head"]),
                "freq_bigram": str(row["freq_bigram"]),
                "source": "wikitext_auto",
                "notes": "auto-generated",
            }
        )
    return output_rows


def main() -> int:
    try:
        unigram_counts, bigram_counts, total_tokens = load_corpus_counts()
        tokenizer = load_tokenizer()
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    candidates, eligible_before_stopword_filter, eligible_after_stopword_filter = collect_candidates(
        unigram_counts, bigram_counts, total_tokens
    )
    sampled = sample_buckets(candidates)
    rows = add_tokenization(sampled, tokenizer)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "phrase_text",
                "modifier",
                "head",
                "head_token_ids",
                "head_num_tokens",
                "is_single_token_head",
                "pmi",
                "freq_modifier",
                "freq_head",
                "freq_bigram",
                "source",
                "notes",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    single_token_count = sum(row["is_single_token_head"] == "True" for row in rows)
    multi_token_count = len(rows) - single_token_count
    print(f"Eligible bigrams before stopword filtering: {eligible_before_stopword_filter}")
    print(f"Eligible bigrams after stopword filtering: {eligible_after_stopword_filter}")
    print(f"Rows written: {len(rows)}")
    print(f"Single-token heads: {single_token_count}")
    print(f"Multi-token heads: {multi_token_count}")
    print(f"Wrote pilot dataset: {OUTPUT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

import csv
import json
import math
import os
import sys
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parent.parent
INPUT_PATH = PROJECT_ROOT / "data" / "high_pmi_pilot.csv"
OUTPUT_PATH = PROJECT_ROOT / "results" / "high_pmi_pilot_metrics.csv"
CONTROL_MODIFIERS = ["red", "blue", "small", "old", "wooden"]
DEVICE = "cpu"


def parse_bool(raw: str) -> bool:
    return raw.strip().lower() == "true"


def choose_control_modifier(modifier: str) -> str:
    return next(candidate for candidate in CONTROL_MODIFIERS if candidate != modifier)


def load_rows() -> list[dict[str, str]]:
    if not INPUT_PATH.exists():
        raise FileNotFoundError(f"Missing pilot dataset: {INPUT_PATH}. Run python src/build_high_pmi_dataset.py first.")
    with INPUT_PATH.open(newline="") as handle:
        return list(csv.DictReader(handle))


def load_model_and_tokenizer() -> tuple[Any, Any, Any]:
    try:
        import torch
        import transformers
    except ImportError as exc:
        raise RuntimeError(
            "Failed to import torch/transformers in the current Python environment. "
            "Use an environment with compatible model dependencies."
        ) from exc

    if not hasattr(transformers, "TRANSFORMERS_CACHE"):
        hf_home = Path(os.environ["HF_HOME"]).expanduser() if os.environ.get("HF_HOME") else Path.home() / ".cache" / "huggingface"
        transformers.TRANSFORMERS_CACHE = str(hf_home / "transformers")

    auto_model_for_causal_lm_from_pretrained = transformers.AutoModelForCausalLM.from_pretrained

    def compat_auto_model_for_causal_lm_from_pretrained(*args: Any, **kwargs: Any) -> Any:
        if "torch_dtype" in kwargs and "dtype" not in kwargs:
            kwargs["dtype"] = kwargs.pop("torch_dtype")
        return auto_model_for_causal_lm_from_pretrained(*args, **kwargs)

    transformers.AutoModelForCausalLM.from_pretrained = compat_auto_model_for_causal_lm_from_pretrained

    from transformer_lens import HookedTransformer

    model = HookedTransformer.from_pretrained("gpt2", device=DEVICE)
    tokenizer = model.tokenizer
    if tokenizer is None:
        raise RuntimeError("GPT-2 tokenizer was not available from TransformerLens.")
    return torch, model, tokenizer


def sequence_logprob(model: Any, tokenizer: Any, torch_module: Any, prompt: str, token_ids: list[int]) -> float:
    input_ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).input_ids.to(model.cfg.device)
    total_logprob = 0.0

    for token_id in token_ids:
        logits = model(input_ids)
        probs = logits[:, -1, :].softmax(dim=-1)
        total_logprob += torch_module.log(probs[0, token_id] + 1e-12).item()
        next_token = torch_module.tensor([[token_id]], device=input_ids.device)
        input_ids = torch_module.cat([input_ids, next_token], dim=1)

    return total_logprob


def next_token_topk(model: Any, tokenizer: Any, torch_module: Any, prompt: str, k: int = 5) -> tuple[Any, Any]:
    input_ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).input_ids.to(model.cfg.device)
    logits = model(input_ids)
    probs = logits[:, -1, :].softmax(dim=-1)[0]
    top_probs, top_indices = torch_module.topk(probs, k=k)
    return top_indices, top_probs


def serialize_topk(tokenizer: Any, top_indices: Any, top_probs: Any) -> str:
    items = []
    for token_id, prob in zip(top_indices.tolist(), top_probs.tolist()):
        items.append({"token_text": tokenizer.decode([token_id]), "token_id": token_id, "prob": prob})
    return json.dumps(items)


def spearman_correlation(pairs: list[tuple[float, float]]) -> float:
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

    xs = [pair[0] for pair in pairs]
    ys = [pair[1] for pair in pairs]
    rx = rank(xs)
    ry = rank(ys)
    mx = sum(rx) / len(rx)
    my = sum(ry) / len(ry)
    cov = sum((x - mx) * (y - my) for x, y in zip(rx, ry))
    var_x = sum((x - mx) ** 2 for x in rx)
    var_y = sum((y - my) ** 2 for y in ry)
    if var_x == 0 or var_y == 0:
        return float("nan")
    return cov / math.sqrt(var_x * var_y)


def evaluate_rows(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    torch, model, tokenizer = load_model_and_tokenizer()
    metrics: list[dict[str, str]] = []

    for row in rows:
        modifier = row["modifier"].strip()
        head = row["head"].strip()
        head_token_ids = json.loads(row["head_token_ids"])
        is_single_token_head = parse_bool(row["is_single_token_head"])

        prompt_with_modifier = f"The {modifier}"
        prompt_baseline = "The"
        control_modifier = choose_control_modifier(modifier)
        prompt_control = f"The {control_modifier}"

        logprob_mod = sequence_logprob(model, tokenizer, torch, prompt_with_modifier, head_token_ids)
        logprob_base = sequence_logprob(model, tokenizer, torch, prompt_baseline, head_token_ids)
        logprob_ctrl = sequence_logprob(model, tokenizer, torch, prompt_control, head_token_ids)
        priming_logprob_diff = logprob_mod - logprob_base

        top_indices, top_probs = next_token_topk(model, tokenizer, torch, prompt_with_modifier, k=5)
        first_token_id = head_token_ids[0]
        rank_after_modifier = next(
            (index + 1 for index, token_id in enumerate(top_indices.tolist()) if token_id == first_token_id),
            999999,
        )

        result = {
            "phrase_text": row["phrase_text"],
            "modifier": modifier,
            "head": head,
            "head_token_ids": row["head_token_ids"],
            "head_num_tokens": row["head_num_tokens"],
            "is_single_token_head": row["is_single_token_head"],
            "pmi": row["pmi"],
            "freq_modifier": row["freq_modifier"],
            "freq_head": row["freq_head"],
            "freq_bigram": row["freq_bigram"],
            "control_modifier": control_modifier,
            "prompt_with_modifier": prompt_with_modifier,
            "prompt_baseline": prompt_baseline,
            "prompt_control": prompt_control,
            "head_sequence_logprob_given_modifier": str(logprob_mod),
            "head_sequence_logprob_baseline": str(logprob_base),
            "head_sequence_logprob_control": str(logprob_ctrl),
            "priming_logprob_diff": str(priming_logprob_diff),
            "rank_after_modifier": str(rank_after_modifier),
            "top1_hit": str(rank_after_modifier == 1),
            "top5_hit": str(first_token_id in top_indices.tolist()),
            "top5_after_modifier": serialize_topk(tokenizer, top_indices, top_probs),
        }

        if is_single_token_head:
            result["evaluation_type"] = "single_token_sequence"
        else:
            result["evaluation_type"] = "multi_token_sequence"

        metrics.append(result)

    return metrics


def print_summary(metrics: list[dict[str, str]]) -> None:
    single_count = sum(parse_bool(row["is_single_token_head"]) for row in metrics)
    multi_count = len(metrics) - single_count
    nan_count = sum(math.isnan(float(row["priming_logprob_diff"])) for row in metrics)
    pairs = [(float(row["pmi"]), float(row["priming_logprob_diff"])) for row in metrics]
    correlation = spearman_correlation(pairs)

    print(f"Rows evaluated: {len(metrics)}")
    print(f"Single-token heads: {single_count}")
    print(f"Multi-token heads: {multi_count}")
    print(f"NaN priming_logprob_diff rows: {nan_count}")
    print(f"Spearman correlation (pmi vs priming_logprob_diff): {correlation:.6f}")


def main() -> int:
    try:
        rows = load_rows()
        metrics = evaluate_rows(rows)
    except (FileNotFoundError, RuntimeError) as exc:
        print(str(exc), file=sys.stderr)
        return 1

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
                "control_modifier",
                "prompt_with_modifier",
                "prompt_baseline",
                "prompt_control",
                "head_sequence_logprob_given_modifier",
                "head_sequence_logprob_baseline",
                "head_sequence_logprob_control",
                "priming_logprob_diff",
                "rank_after_modifier",
                "top1_hit",
                "top5_hit",
                "top5_after_modifier",
                "evaluation_type",
            ],
        )
        writer.writeheader()
        writer.writerows(metrics)

    print(f"Wrote pilot metrics: {OUTPUT_PATH}")
    print_summary(metrics)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

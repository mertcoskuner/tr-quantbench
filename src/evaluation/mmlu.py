"""
MMLU (English) and TR-MMLU (Turkish) zero-shot accuracy via single-letter scoring.

Reads the per-language JSONL files written by src/data/evaluation.prepare_mmlu
(under config["output_path"]). For each example, scores the four single-letter
completions " A", " B", " C", " D" given the prompt:

    Question: {question}
    A. {choices[0]}
    B. {choices[1]}
    C. {choices[2]}
    D. {choices[3]}
    Answer:

Picks the argmax letter and compares to the example's `answer` index (0-3).

5-shot variant requires loading the MMLU dev split (5 demos per subject) and is
not implemented here; extend prepare_mmlu and this module if config["n_shots"] > 0.

Returned dict shape:

    {
        "accuracy_overall": float,
        "by_language": {lang: {"accuracy": float, "n_examples": int}, ...},
        "n_examples": int,
    }
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Mapping

from util import read_jsonl


LETTERS = ("A", "B", "C", "D")


def _maybe_subsample(items: list, n_samples, seed: int) -> list:
    """Deterministically subsample `items` to `n_samples` with the given seed.

    A null or non-positive cap is treated as 'use everything', so the full-MMLU
    split is the default while a budgeted subsample is still available when GPU
    time is tight.
    """
    if n_samples is None or n_samples <= 0 or len(items) <= n_samples:
        return items
    rng = random.Random(seed)
    return rng.sample(items, n_samples)


def evaluate(model, tokenizer, config: Mapping, device: str) -> dict:
    """
    Score MMLU/TR-MMLU per language and return overall accuracy.

    `device` is informational; tensors go to the model's actual device via
    `next(model.parameters()).device`.
    """
    import torch

    out_root = Path(config["output_path"])
    model_device = next(model.parameters()).device
    model.eval()

    n_samples = config.get("n_samples")
    sample_seed = int(config.get("sample_seed", 42))

    by_language: dict[str, dict] = {}
    total_correct = 0
    total_examples = 0

    for lang_tag in ("english", "turkish"):
        path = out_root / f"{lang_tag}.jsonl"
        if not path.exists():
            raise FileNotFoundError(
                f"MMLU JSONL not found: {path}. Run --task data_prep_eval with mmlu.enabled=true first."
            )

        # Materialize, then subsample with a fixed seed per language tag so
        # the English and Turkish caps don't draw identical row indices but
        # are reproducible across runs of the same condition.
        all_rows = list(read_jsonl(path))
        rows = _maybe_subsample(all_rows, n_samples, seed=sample_seed + hash(lang_tag) % 10_000)

        correct = 0
        examples = 0
        for ex in rows:
            choices = ex["choices"]
            if len(choices) < 4:
                continue
            prompt = (
                f"Question: {ex['question']}\n"
                f"A. {choices[0]}\n"
                f"B. {choices[1]}\n"
                f"C. {choices[2]}\n"
                f"D. {choices[3]}\n"
                f"Answer:"
            )

            scores: list[float] = []
            for letter in LETTERS:
                full_text = prompt + " " + letter
                prefix_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(model_device)
                full_ids = tokenizer(full_text, return_tensors="pt").input_ids.to(model_device)
                prefix_len = prefix_ids.shape[1]

                with torch.no_grad():
                    logits = model(full_ids).logits

                logprobs = torch.log_softmax(logits[0], dim=-1)
                choice_token_ids = full_ids[0, prefix_len:]
                relevant_logprobs = logprobs[prefix_len - 1 : -1]
                score = (
                    relevant_logprobs.gather(1, choice_token_ids.unsqueeze(1))
                    .sum()
                    .item()
                )
                scores.append(score)

            predicted = int(max(range(4), key=lambda i: scores[i]))
            gold = int(ex["answer"])
            if predicted == gold:
                correct += 1
            examples += 1

        accuracy = correct / examples if examples > 0 else 0.0
        by_language[lang_tag] = {"accuracy": accuracy, "n_examples": examples}
        total_correct += correct
        total_examples += examples
        print(f"[mmlu:{lang_tag}] {correct}/{examples} = {accuracy:.4f}")

    overall = total_correct / total_examples if total_examples > 0 else 0.0
    return {
        "accuracy_overall": overall,
        "by_language": by_language,
        "n_examples": total_examples,
    }

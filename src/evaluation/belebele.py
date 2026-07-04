"""
Belebele 4-way multiple-choice accuracy via likelihood scoring.

Reads the per-language JSONL files written by src/data/evaluation.prepare_belebele
(one file per language under config["output_path"]). For each example, scores all
four choices by summing log-probabilities of the choice tokens given the prefix
"{passage}\\n\\nQuestion: {question}\\nAnswer:", and picks the argmax. Compares to
the example's correct_answer_num (1-indexed in the source data).

Returned dict shape:

    {
        "accuracy_overall": float,
        "by_language": {lang_label: {"accuracy": float, "n_examples": int}, ...},
        "n_examples": int,
    }
"""

from __future__ import annotations

from pathlib import Path
from typing import Mapping

from util import read_jsonl


def evaluate(model, tokenizer, config: Mapping, device: str) -> dict:
    """
    Score each Belebele example for every language listed in `config["languages"]`
    and return per-language and overall accuracy.

    `device` is informational; tensors are moved to the model's actual device via
    `next(model.parameters()).device` so this works with single-GPU, multi-GPU
    (device_map="auto"), or CPU loads.
    """
    import torch

    out_root = Path(config["output_path"])
    model_device = next(model.parameters()).device
    model.eval()

    by_language: dict[str, dict] = {}
    total_correct = 0
    total_examples = 0

    for lang_label in config["languages"]:
        path = out_root / f"{lang_label}.jsonl"
        if not path.exists():
            raise FileNotFoundError(
                f"Belebele JSONL not found: {path}. Run --task data_prep_eval first."
            )

        correct = 0
        examples = 0
        for ex in read_jsonl(path):
            prefix = (
                f"{ex['flores_passage']}\n\n"
                f"Question: {ex['question']}\n"
                f"Answer:"
            )
            choices = [
                ex["mc_answer1"],
                ex["mc_answer2"],
                ex["mc_answer3"],
                ex["mc_answer4"],
            ]

            scores: list[float] = []
            for choice in choices:
                full_text = prefix + " " + choice
                prefix_ids = tokenizer(prefix, return_tensors="pt").input_ids.to(model_device)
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

            predicted = int(max(range(4), key=lambda i: scores[i])) + 1
            gold = int(ex["correct_answer_num"])
            if predicted == gold:
                correct += 1
            examples += 1

        accuracy = correct / examples if examples > 0 else 0.0
        by_language[lang_label] = {"accuracy": accuracy, "n_examples": examples}
        total_correct += correct
        total_examples += examples
        print(f"[belebele:{lang_label}] {correct}/{examples} = {accuracy:.4f}")

    overall = total_correct / total_examples if total_examples > 0 else 0.0
    return {
        "accuracy_overall": overall,
        "by_language": by_language,
        "n_examples": total_examples,
    }

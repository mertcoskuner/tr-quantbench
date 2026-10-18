"""Belebele 4-way multiple-choice accuracy via likelihood scoring."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping

from src.utils.io_helper import read_jsonl


def evaluate(model, tokenizer, config: Mapping, device: str) -> dict:
    """Return per-language and overall Belebele accuracy for ``config["languages"]``.

    ``device`` is informational; tensors follow the model's own device.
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
                f"{ex['flores_passage']}\n\n" f"Question: {ex['question']}\n" f"Answer:"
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
                prefix_ids = tokenizer(prefix, return_tensors="pt").input_ids.to(
                    model_device
                )
                full_ids = tokenizer(full_text, return_tensors="pt").input_ids.to(
                    model_device
                )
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

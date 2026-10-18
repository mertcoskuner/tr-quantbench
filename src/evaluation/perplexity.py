"""Per-token negative log-likelihood and perplexity on held-out corpora (TR + EN)."""

from __future__ import annotations

from math import exp
from pathlib import Path
from typing import Mapping

from src.utils.io_helper import read_jsonl


def evaluate(model, tokenizer, config: Mapping, device: str) -> dict:
    """Return per-language perplexity; ``device`` is informational (tensors follow the
    model).
    """
    import torch

    out_root = Path(config["output_path"])
    n_tokens = int(config["n_tokens"])
    seq_len = int(config.get("seq_len", 2048))

    model_device = next(model.parameters()).device
    model.eval()

    by_language: dict[str, dict] = {}

    for lang in config["languages"]:
        path = out_root / f"{lang}.jsonl"
        if not path.exists():
            raise FileNotFoundError(
                f"Perplexity JSONL not found: {path}. Run --task data_prep_eval first."
            )

        full_text = "\n".join(row["text"] for row in read_jsonl(path))
        all_ids = tokenizer(
            full_text, return_tensors="pt", add_special_tokens=False
        ).input_ids[0]
        if all_ids.numel() < n_tokens:
            print(
                f"[perplexity:{lang}] WARNING: only {all_ids.numel()} tokens available "
                f"(requested {n_tokens}); using all of them."
            )
            n_use = all_ids.numel()
        else:
            n_use = n_tokens
        ids = all_ids[:n_use]

        total_nll_sum = 0.0
        total_predicted = 0
        n_blocks = 0
        for start in range(0, n_use, seq_len):
            block = ids[start : start + seq_len]
            if block.numel() < 2:
                continue
            block = block.unsqueeze(0).to(model_device)

            with torch.no_grad():
                logits = model(block).logits

            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = block[:, 1:].contiguous()
            loss_sum = torch.nn.functional.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                reduction="sum",
            )
            total_nll_sum += loss_sum.item()
            total_predicted += shift_labels.numel()
            n_blocks += 1

        mean_nll = (
            total_nll_sum / total_predicted if total_predicted > 0 else float("nan")
        )
        ppl = exp(mean_nll) if total_predicted > 0 else float("nan")
        by_language[lang] = {
            "ppl": ppl,
            "nll": mean_nll,
            "n_tokens": int(n_use),
            "n_blocks": n_blocks,
        }
        print(
            f"[perplexity:{lang}] n_tokens={n_use} blocks={n_blocks} nll={mean_nll:.4f} ppl={ppl:.4f}"
        )

    return {"by_language": by_language}

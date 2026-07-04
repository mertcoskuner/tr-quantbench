"""
Compute per-task, per-language degradation between an FP16 baseline and a
quantized model. Pure compute, no file I/O — caller passes in the dicts.

Public API:

    compute_degradation(baseline_results, quantized_results) -> dict

Both inputs are the "evaluations" sub-dicts written by scripts/baseline.py and
scripts/quant_eval.py, e.g.:

    {
        "belebele":   {"by_language": {"turkish": {"accuracy": 0.62, ...}, ...}, ...},
        "perplexity": {"by_language": {"turkish": {"ppl": 12.3, "nll": 2.51, ...}, ...}},
        "mmlu":       {"by_language": {...}, ...},          # optional
    }

Returned dict shape:

    {
        "by_task": {
            "belebele":   {"by_language": {lang: {"baseline", "quantized", "delta"}, ...}},
            "mmlu":       {...},                             # only if present in both
            "perplexity": {"by_language": {lang: {"baseline", "quantized", "delta", "relative"}, ...}},
        }
    }

Convention: positive "delta" = degradation (accuracy dropped, perplexity rose).
"""

from __future__ import annotations

from typing import Mapping


def compute_degradation(
    baseline_results: Mapping,
    quantized_results: Mapping,
) -> dict:
    """
    Per-task / per-language baseline vs quantized comparison.

    Skips tasks not present in BOTH dicts (e.g. MMLU when one side ran without it).
    For accuracy tasks the delta is `baseline - quantized` (positive = degradation).
    For perplexity, both an absolute delta and a relative (% over baseline) are
    reported; both are positive when quantization makes PPL worse.
    """
    by_task: dict[str, dict] = {}

    for task in ("belebele", "mmlu"):
        if task not in baseline_results or task not in quantized_results:
            continue
        b_lang = baseline_results[task].get("by_language", {})
        q_lang = quantized_results[task].get("by_language", {})
        per_lang: dict[str, dict] = {}
        for lang in b_lang:
            if lang not in q_lang:
                continue
            b_acc = float(b_lang[lang].get("accuracy", 0.0))
            q_acc = float(q_lang[lang].get("accuracy", 0.0))
            per_lang[lang] = {
                "baseline": b_acc,
                "quantized": q_acc,
                "delta": b_acc - q_acc,
            }
        by_task[task] = {"by_language": per_lang}

    if "perplexity" in baseline_results and "perplexity" in quantized_results:
        b_lang = baseline_results["perplexity"].get("by_language", {})
        q_lang = quantized_results["perplexity"].get("by_language", {})
        per_lang_ppl: dict[str, dict] = {}
        for lang in b_lang:
            if lang not in q_lang:
                continue
            b_ppl = float(b_lang[lang].get("ppl", float("nan")))
            q_ppl = float(q_lang[lang].get("ppl", float("nan")))
            relative = (q_ppl - b_ppl) / b_ppl if b_ppl else float("nan")
            per_lang_ppl[lang] = {
                "baseline": b_ppl,
                "quantized": q_ppl,
                "delta": q_ppl - b_ppl,
                "relative": relative,
            }
        by_task["perplexity"] = {"by_language": per_lang_ppl}

    return {"by_task": by_task}

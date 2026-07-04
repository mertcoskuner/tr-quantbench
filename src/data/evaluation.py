"""
Materialize evaluation corpora to local JSONL files so the evaluator does not have
to hit HuggingFace at evaluation time.

Three preparers, one per task family:

    prepare_belebele(eval_config)              -> {lang: path}
    prepare_perplexity(eval_config, seed)      -> {lang: path}
    prepare_mmlu(eval_config)                  -> {tag: path}  (or {} if disabled)

Output schemas:

    Belebele JSONL line:
        {"flores_passage", "question", "mc_answer1..4", "correct_answer_num", "lang"}

    Perplexity JSONL line:
        {"text", "source"}

    MMLU JSONL line:
        {"question", "choices": [...], "answer": <int>, "subject", "lang"}
"""

from __future__ import annotations

from pathlib import Path
from typing import Mapping

from util import write_jsonl


PERPLEXITY_CHARS_PER_TOKEN = 6


def prepare_belebele(eval_config: Mapping) -> dict[str, Path]:
    """
    Download Belebele for the configured Turkish and English subsets and write one
    JSONL per language. Belebele is small (900 examples per language) so we materialize
    all of them with no sampling.
    """
    from datasets import load_dataset

    cfg = eval_config["belebele"]
    out_root = Path(cfg["output_path"])
    split = cfg.get("split", "test")
    fields = (
        "flores_passage",
        "question",
        "mc_answer1",
        "mc_answer2",
        "mc_answer3",
        "mc_answer4",
        "correct_answer_num",
    )

    written: dict[str, Path] = {}
    for lang_label, hf_subset in cfg["languages"].items():
        ds = load_dataset(cfg["hf_id"], hf_subset, split=split)

        rows = []
        for ex in ds:
            row = {k: ex[k] for k in fields if k in ex}
            row["lang"] = hf_subset
            rows.append(row)

        out_path = out_root / f"{lang_label}.jsonl"
        n = write_jsonl(out_path, rows)
        print(f"[belebele:{lang_label}] {n} items -> {out_path}")
        written[lang_label] = out_path

    return written


def prepare_perplexity(eval_config: Mapping, seed: int) -> dict[str, Path]:
    """
    For each configured language, stream raw text from its sources until enough
    characters are gathered (n_tokens * PERPLEXITY_CHARS_PER_TOKEN), then write a
    single JSONL per language. Sources within a language are pooled with equal weight.
    """
    from datasets import load_dataset

    cfg = eval_config["perplexity"]
    out_root = Path(cfg["output_path"])
    n_tokens = int(cfg["n_tokens"])
    total_char_budget = n_tokens * PERPLEXITY_CHARS_PER_TOKEN

    written: dict[str, Path] = {}
    for lang, lang_cfg in cfg["languages"].items():
        sources = lang_cfg["sources"]
        per_source_chars = total_char_budget // max(len(sources), 1)

        rows: list[dict] = []
        for src in sources:
            split = src.get("split", "validation")
            if src.get("subset"):
                ds = load_dataset(src["hf_id"], src["subset"], split=split, streaming=True)
            else:
                ds = load_dataset(src["hf_id"], split=split, streaming=True)
            ds = ds.shuffle(seed=seed, buffer_size=10_000)

            chars = 0
            for ex in ds:
                text = ex.get("text") or ex.get("content") or ""
                if not text:
                    continue
                rows.append(
                    {"text": text, "source": f"{src['hf_id']}:{src.get('subset', '')}"}
                )
                chars += len(text)
                if chars >= per_source_chars:
                    break

        out_path = out_root / f"{lang}.jsonl"
        n = write_jsonl(out_path, rows)
        print(f"[perplexity:{lang}] {n} docs -> {out_path}")
        written[lang] = out_path

    return written


def prepare_mmlu(eval_config: Mapping) -> dict[str, Path]:
    """
    Download MMLU (English) and TR-MMLU (Turkish) and write one JSONL per language
    when `mmlu.enabled` is true; otherwise return an empty dict and log the skip.

    Datasets that expose an "all" subset (e.g. cais/mmlu) are loaded in a single
    call. Datasets that only ship per-subject configs (e.g. malhajar/MMLU-tr, with
    57 subjects) are iterated and concatenated. Both shapes share the same
    {question, choices, answer, subject} schema so one normalization loop works.
    """
    from datasets import get_dataset_config_names, load_dataset

    cfg = eval_config.get("mmlu", {})
    if not cfg.get("enabled", False):
        print("[mmlu] skipped: mmlu.enabled is false in evaluation.yaml")
        return {}

    out_root = Path(cfg["output_path"])
    written: dict[str, Path] = {}

    for lang_tag in ("english", "turkish"):
        sub = cfg[lang_tag]
        hf_id = sub["hf_id"]
        wanted_subset = sub.get("subset", "all")
        split = sub.get("split", "test")

        available = get_dataset_config_names(hf_id)
        if wanted_subset in available:
            subset_names = [wanted_subset]
        else:
            subset_names = available

        rows: list[dict] = []
        for sub_name in subset_names:
            ds = load_dataset(hf_id, sub_name, split=split)
            for ex in ds:
                rows.append(
                    {
                        "question": ex.get("question", ""),
                        "choices": list(ex.get("choices", [])),
                        "answer": int(ex.get("answer", -1)),
                        "subject": ex.get("subject", sub_name),
                        "lang": lang_tag,
                    }
                )

        out_path = out_root / f"{lang_tag}.jsonl"
        n = write_jsonl(out_path, rows)
        print(f"[mmlu:{lang_tag}] {n} items across {len(subset_names)} subset(s) -> {out_path}")
        written[lang_tag] = out_path

    return written

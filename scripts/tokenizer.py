"""Tokenizer density analysis: tokens/word and tokens/sentence for TR vs EN."""

from __future__ import annotations

import re
from pathlib import Path

from params import RunParams
from src.models.loader import load_tokenizer
from util import load_yaml, read_jsonl, write_json


def run_tokenizer(params: RunParams) -> None:
    """
    Compute tokenization-density statistics for `params.model.key` on the held-out
    perplexity corpora (which are balanced across TR and EN by construction in
    src/data/evaluation.prepare_perplexity).

    Per language:
        - n_tokens     : len(tokenizer.encode(full_text))
        - n_words      : whitespace-split count
        - n_sentences  : split on [.!?]+ (simple, language-agnostic)
        - tokens_per_word, tokens_per_sentence

    Writes results/tokenizer/{model}/results.json. Used to test the project's core
    hypothesis: Turkish should show a higher tokens/word ratio than English on the
    same tokenizer, partially explaining quantization degradation differences.
    """
    models_cfg = load_yaml(params.model.config_path)
    eval_cfg = load_yaml(params.evaluation.config_path)

    tokenizer = load_tokenizer(params.model.key, models_cfg)

    perplexity_root = Path(eval_cfg["perplexity"]["output_path"])
    languages = list(eval_cfg["perplexity"]["languages"])

    by_language: dict[str, dict] = {}
    for lang in languages:
        path = perplexity_root / f"{lang}.jsonl"
        if not path.exists():
            raise FileNotFoundError(
                f"Perplexity JSONL missing: {path}. Run --task data_prep_eval first."
            )

        full_text = "\n".join(row["text"] for row in read_jsonl(path))
        n_tokens = len(tokenizer.encode(full_text, add_special_tokens=False))
        n_words = len(full_text.split())
        sentences = [s for s in re.split(r"[.!?]+", full_text) if s.strip()]
        n_sentences = len(sentences)

        tokens_per_word = n_tokens / n_words if n_words else 0.0
        tokens_per_sentence = n_tokens / n_sentences if n_sentences else 0.0

        by_language[lang] = {
            "n_tokens": n_tokens,
            "n_words": n_words,
            "n_sentences": n_sentences,
            "tokens_per_word": tokens_per_word,
            "tokens_per_sentence": tokens_per_sentence,
        }
        print(
            f"[tokenizer:{params.model.key}:{lang}] "
            f"tokens/word={tokens_per_word:.3f}  tokens/sentence={tokens_per_sentence:.2f}  "
            f"({n_tokens} tokens / {n_words} words / {n_sentences} sentences)"
        )

    out_path = Path("results") / "tokenizer" / params.model.key / "results.json"
    payload = {
        "model": params.model.key,
        "kind": "tokenizer_density",
        "by_language": by_language,
    }
    write_json(out_path, payload)

    print(f"[tokenizer] {params.model.key} -> {out_path}")

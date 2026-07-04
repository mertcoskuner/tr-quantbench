"""
Build raw-text calibration sets for one of three conditions: english, multilingual, turkish.

Output is a single JSONL file per condition (path from configs/calibration.yaml).
Each line has the schema:

    {"text": "<document>", "source": "<source name from config>"}

The set is intentionally model-agnostic.
"""

from __future__ import annotations
from pathlib import Path
from typing import Mapping
from util import write_jsonl


CHARS_PER_TOKEN = 6


def build_calibration_set(
    condition: str,
    calib_config: Mapping,
    seed: int,
) -> Path:
    """
    Materialize the calibration JSONL for `condition` and return its path.

    For each source: target characters = (n_sequences * seq_len) * weight * CHARS_PER_TOKEN.
    Streaming + shuffle-with-seed gives approximate (not bit-exact) reproducibility,
    sufficient for our experimental scope. Documents are tagged with the originating
    source name and written one per line to the YAML-configured output_path.
    """
    from datasets import load_dataset

    if condition not in calib_config.get("conditions", {}):
        raise ValueError(
            f"Unknown calibration condition '{condition}'. "
            f"Valid: {list(calib_config.get('conditions', {}))}"
        )

    n_sequences = int(calib_config["n_sequences"])
    seq_len = int(calib_config["seq_len"])
    total_char_budget = n_sequences * seq_len * CHARS_PER_TOKEN

    sources = calib_config["conditions"][condition]["sources"]
    output_path = Path(calib_config["conditions"][condition]["output_path"])

    rows: list[dict] = []
    for src in sources:
        weight = float(src.get("weight", 1.0 / len(sources)))
        target_chars = int(total_char_budget * weight)
        split = src.get("split", "train")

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
            rows.append({"text": text, "source": src["name"]})
            chars += len(text)
            if chars >= target_chars:
                break

    n_written = write_jsonl(output_path, rows)
    print(
        f"[calibration:{condition}] {n_written} docs across {len(sources)} sources -> {output_path}"
    )
    return output_path

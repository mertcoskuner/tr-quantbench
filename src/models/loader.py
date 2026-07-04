"""
HuggingFace model and tokenizer loaders.

Two entry points so that lightweight tasks (tokenizer analysis, calibration prep)
do not pull GBs of model weights:

    load_tokenizer(model_key, models_config) -> tokenizer
    load_model(model_key, models_config, dtype, device) -> (model, tokenizer)

Both look up the model's HF id in the models YAML; the loader knows nothing
about the experiment grid.
"""

from __future__ import annotations

from typing import Mapping


def load_tokenizer(model_key: str, models_config: Mapping):
    """
    Load just the HuggingFace tokenizer for `model_key` from the models YAML.

    Llama-3.1 ships without a pad_token, so we set pad_token = eos_token as the
    standard fallback. Padding is not used during quantization (we chunk to a
    fixed seq_len) but downstream eval/inference may rely on a defined pad token.
    """
    from transformers import AutoTokenizer

    if model_key not in models_config["models"]:
        raise KeyError(
            f"models.yaml has no entry for '{model_key}'. "
            f"Known: {list(models_config['models'])}"
        )

    entry = models_config["models"][model_key]

    tokenizer = AutoTokenizer.from_pretrained(
        entry["hf_id"],
        cache_dir=models_config.get("cache_dir"),
        use_fast=True,
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    return tokenizer


def load_model(
    model_key: str,
    models_config: Mapping,
    dtype: str | None = None,
    device: str = "cuda",
):
    """
    Load the model in `dtype` (default: from models.yaml) onto `device`,
    plus its tokenizer. Returns (model, tokenizer).

    Accepted dtype strings: "float16"/"fp16", "bfloat16"/"bf16", "float32"/"fp32".
    """
    import torch
    from transformers import AutoModelForCausalLM

    if model_key not in models_config["models"]:
        raise KeyError(
            f"models.yaml has no entry for '{model_key}'. "
            f"Known: {list(models_config['models'])}"
        )

    entry = models_config["models"][model_key]

    if dtype is None:
        dtype = entry.get("dtype", "float16")
    if dtype in ("float16", "fp16"):
        torch_dtype = torch.float16
    elif dtype in ("bfloat16", "bf16"):
        torch_dtype = torch.bfloat16
    elif dtype in ("float32", "fp32"):
        torch_dtype = torch.float32
    else:
        raise ValueError(f"Unknown dtype: {dtype}")

    tokenizer = load_tokenizer(model_key, models_config)
    model = AutoModelForCausalLM.from_pretrained(
        entry["hf_id"],
        torch_dtype=torch_dtype,
        cache_dir=models_config.get("cache_dir"),
        low_cpu_mem_usage=True,
        device_map=device if device == "cuda" else None,
    )

    if device == "cpu":
        model = model.to("cpu")

    model.eval()
    return model, tokenizer

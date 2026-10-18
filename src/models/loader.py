"""HuggingFace model and tokenizer loaders."""

from __future__ import annotations

from typing import Mapping


def load_tokenizer(model_key: str, models_config: Mapping):
    """Load the tokenizer of ``model_key``; a missing pad token falls back to EOS
    (Llama-3.1 ships without one).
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
    """Load the model in ``dtype`` (default from models.yaml) on ``device`` and return
    ``(model, tokenizer)``.

    ``dtype`` accepts float16/fp16, bfloat16/bf16 and float32/fp32.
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

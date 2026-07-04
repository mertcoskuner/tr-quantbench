"""
Quantize a HuggingFace model with GPTQ or AWQ using a pre-built calibration JSONL.

Public API:

    quantize_model(
        model_key, models_config,
        calibration_jsonl_path,
        method,                   # "gptq" | "awq"
        quant_config,             # configs/quantization.yaml as a dict
        calibration_condition,
        seq_len,
    ) -> Path                     # directory containing the saved quantized weights
"""

from __future__ import annotations

from pathlib import Path
from typing import Mapping

from util import quant_artifact_dir, read_jsonl


def quantize_model(
    model_key: str,
    models_config: Mapping,
    calibration_jsonl_path: str | Path,
    method: str,
    quant_config: Mapping,
    calibration_condition: str,
    seq_len: int,
) -> Path:
    """
    End-to-end quantization pipeline. Returns the artifact directory.

    Flow:
        1. Resolve the HF id from models.yaml and the artifact directory.
        2. Load the tokenizer.
        3. Read raw calibration text from the JSONL.
        4. Tokenize the entire corpus, concatenate, and chunk into n_samples blocks
           of exactly seq_len tokens (used by GPTQ; AWQ takes raw text directly).
        5. Dispatch to the GPTQ or AWQ backend, both of which load the FP16 model,
           quantize in place, and save the result + tokenizer to the artifact dir.
    """
    import torch

    from src.models.loader import load_tokenizer

    if method not in ("gptq", "awq"):
        raise ValueError(f"Unknown quantization method: {method}")

    if model_key not in models_config["models"]:
        raise KeyError(
            f"models.yaml has no entry for '{model_key}'. "
            f"Known: {list(models_config['models'])}"
        )
    model_hf_id = models_config["models"][model_key]["hf_id"]

    method_cfg = quant_config[method]
    n_samples = int(method_cfg.get("n_samples", 128))

    output_root = quant_config.get("output_root", "results/quantized")
    output_dir = quant_artifact_dir(output_root, model_key, method, calibration_condition)
    output_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = load_tokenizer(model_key, models_config)

    texts: list[str] = []
    for row in read_jsonl(calibration_jsonl_path):
        text = row.get("text")
        if text:
            texts.append(text)
    if not texts:
        raise ValueError(f"No 'text' fields found in calibration JSONL: {calibration_jsonl_path}")

    encoded = tokenizer(
        texts,
        add_special_tokens=False,
        truncation=False,
        return_attention_mask=False,
    )["input_ids"]
    flat = [tok for seq in encoded for tok in seq]

    available = len(flat) // seq_len
    if available < n_samples:
        print(
            f"[quantize_model] WARNING: only {available} full blocks of seq_len={seq_len} "
            f"available (requested {n_samples}); using {available}."
        )
    n_blocks = min(n_samples, available)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    token_blocks: list[dict] = []
    for i in range(n_blocks):
        ids = flat[i * seq_len : (i + 1) * seq_len]
        ids_tensor = torch.tensor([ids], dtype=torch.long, device=device)
        token_blocks.append(
            {"input_ids": ids_tensor, "attention_mask": torch.ones_like(ids_tensor)}
        )

    print(
        f"[quantize_model] {model_key} {method} cal={calibration_condition}  "
        f"{len(token_blocks)} blocks of {seq_len} tokens"
    )

    if method == "gptq":
        from auto_gptq import AutoGPTQForCausalLM, BaseQuantizeConfig

        quantize_config = BaseQuantizeConfig(
            bits=int(method_cfg["bits"]),
            group_size=int(method_cfg["group_size"]),
            desc_act=bool(method_cfg.get("desc_act", False)),
            damp_percent=float(method_cfg.get("damp_percent", 0.01)),
        )
        model = AutoGPTQForCausalLM.from_pretrained(model_hf_id, quantize_config=quantize_config)
        if device == "cuda":
            model.model.to(device)
        model.quantize(token_blocks)
        model.save_quantized(str(output_dir))
        tokenizer.save_pretrained(str(output_dir))
    else:
        from awq import AutoAWQForCausalLM

        awq_quant_config = {
            "w_bit": int(method_cfg["bits"]),
            "q_group_size": int(method_cfg["group_size"]),
            "zero_point": bool(method_cfg.get("zero_point", True)),
            "version": str(method_cfg.get("version", "GEMM")),
        }
        model = AutoAWQForCausalLM.from_pretrained(model_hf_id, safetensors=True)
        model.quantize(tokenizer, quant_config=awq_quant_config, calib_data=texts)
        model.save_quantized(str(output_dir))
        tokenizer.save_pretrained(str(output_dir))

    print(f"[quantize_model] saved -> {output_dir}")
    return output_dir

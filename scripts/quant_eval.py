"""Calibrate, quantize, and evaluate a model under one (method, calibration) condition."""

from __future__ import annotations

from pathlib import Path

from params import RunParams
from src.models.quantize import quantize_model
from util import load_yaml, run_evaluations, set_seed, write_json


def run_quant_eval(params: RunParams) -> None:
    """
    End-to-end quantization + evaluation for one (model, method, calibration) cell of
    the experiment grid.

    1. Load the four configs (models, calibration, quantization, evaluation).
    2. Resolve the calibration JSONL path and verify it exists.
    3. Call quantize_model(...) to load FP16, quantize, and save to disk.
    4. Free GPU memory, then reload the quantized weights for inference.
    5. Run the requested evaluations against the quantized model.
    6. Write results to results/quantized/{model}/{method}/{calibration}/results.json.
    """
    import torch
    from transformers import AutoTokenizer

    models_cfg = load_yaml(params.model.config_path)
    calib_cfg = load_yaml(params.calibration.config_path)
    quant_cfg = load_yaml(params.quantization.config_path)
    eval_cfg = load_yaml(params.evaluation.config_path)

    seed = int(quant_cfg.get("seed", 42))
    set_seed(seed)

    calibration_jsonl = Path(
        calib_cfg["conditions"][params.calibration.condition]["output_path"]
    )
    if not calibration_jsonl.exists():
        raise FileNotFoundError(
            f"Calibration JSONL missing: {calibration_jsonl}. "
            f"Run --task data_prep_calibration --calibration {params.calibration.condition} first."
        )

    seq_len = int(calib_cfg.get("seq_len", 512))

    artifact_dir = quantize_model(
        model_key=params.model.key,
        models_config=models_cfg,
        calibration_jsonl_path=calibration_jsonl,
        method=params.quantization.method,
        quant_config=quant_cfg,
        calibration_condition=params.calibration.condition,
        seq_len=seq_len,
    )

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if params.quantization.method == "gptq":
        from auto_gptq import AutoGPTQForCausalLM
        model = AutoGPTQForCausalLM.from_quantized(
            str(artifact_dir),
            device="cuda:0" if torch.cuda.is_available() else "cpu",
        )
    else:
        from awq import AutoAWQForCausalLM
        model = AutoAWQForCausalLM.from_quantized(
            str(artifact_dir),
            device_map="auto" if torch.cuda.is_available() else "cpu",
            fuse_layers=False,
        )

    tokenizer = AutoTokenizer.from_pretrained(str(artifact_dir), use_fast=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    eval_results = run_evaluations(
        model=model,
        tokenizer=tokenizer,
        tasks=params.evaluation.tasks,
        eval_config=eval_cfg,
        device=params.evaluation.device,
    )

    out_path = artifact_dir / "results.json"
    payload = {
        "model": params.model.key,
        "kind": "quantized",
        "method": params.quantization.method,
        "calibration": params.calibration.condition,
        "quantization_config": quant_cfg.get(params.quantization.method, {}),
        "evaluations": eval_results,
    }
    write_json(out_path, payload)

    print(
        f"[quant_eval] {params.model.key} {params.quantization.method} "
        f"cal={params.calibration.condition} -> {out_path}"
    )

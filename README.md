# TR-QuantBench

*How calibration language shapes 4-bit quantization (GPTQ/AWQ) of multilingual LLMs — a Turkish-focused degradation and tokenizer-density benchmark.*

![topic](https://img.shields.io/badge/topic-LLM%20quantization-blue) ![methods](https://img.shields.io/badge/methods-GPTQ%20%7C%20AWQ-green) ![focus](https://img.shields.io/badge/focus-Turkish-red) ![license](https://img.shields.io/badge/license-MIT-lightgrey)

TR-QuantBench is an empirical study of how the **language composition of the
calibration set** affects 4-bit post-training quantization (PTQ) of multilingual
LLMs, with a focus on Turkish. It runs a controlled **2 × 2 × 3** grid — 2 models
(Llama-3.1-8B-Instruct, Qwen-2.5-7B-Instruct) × 2 methods (GPTQ, AWQ) × 3
calibration conditions (English / Multilingual / Turkish) — against FP16
baselines, and joins the results to a tokenizer-density analysis. It reproduces
and extends the experimental pattern of Chimoto et al. (2026) to a new language.

## Key findings

- **AWQ is near-lossless for Turkish and insensitive to calibration language.**
  On both models, AWQ keeps Turkish Belebele within ±0.014 of FP16 and Turkish
  perplexity within +5–10%, regardless of whether the calibration data is
  English, multilingual, or Turkish.
- **GPTQ shows asymmetric Turkish > English degradation, and Turkish-native
  calibration substantially mitigates it.** For Llama-GPTQ, Turkish perplexity
  rises **+49.7%** with English calibration but only **+19.1%** with Turkish
  calibration, while English perplexity moves far less. Calibration-language
  matching matters for the more compressive method.
- **Tokenizer density differs sharply between the two models** — TR/EN
  tokens-per-word ratio is **1.62** for Llama-3.1 and **1.84** for Qwen-2.5 —
  but with only two tokenizer families the "more tokens → more degradation"
  hypothesis (Q3) **cannot be tested**; the observed Pearson r = −0.49 is
  reported as descriptive, not evidence (see Negative results).
- **Qwen-GPTQ collapsed to chance accuracy** across all calibrations. This is
  diagnosed as an `auto-gptq` × Qwen2 tied-embedding incompatibility and is
  **excluded from headline claims** rather than reported as a calibration effect.

| Degradation vs FP16 (TR vs EN) | Calibration comparison (TR Belebele) |
|---|---|
| ![Degradation TR vs EN](results/aggregated/degradation.png) | ![Calibration comparison](results/aggregated/calibration_comparison.png) |

| Tokenizer density (TR vs EN) | Tokenization vs TR degradation (Q3) |
|---|---|
| ![Tokenizer density](results/aggregated/tokenizer_density.png) | ![Q3 scatter](results/aggregated/tokenization_vs_degradation.png) |

Every figure and table above is regenerated from committed `results.json`
records with a single CPU-only command — see
[Reproduce in 30 seconds](#reproduce-in-30-seconds-no-gpu).

## Motivation & research questions

Post-training quantization is the standard way to fit 7–8B LLMs onto commodity
GPUs, but it is calibrated and evaluated almost entirely in English. Calibration
data determines which activation ranges the quantizer preserves, so a
calibration set with little coverage of a target language may disproportionately
harm that language — a fairness and efficiency concern for lower-resource
languages such as Turkish, whose rich morphology also fragments into many more
sub-word tokens.

1. **Q1 — Asymmetry.** Does Turkish performance degrade differently from English
   after 4-bit PTQ?
2. **Q2 — Calibration language.** Does Turkish-native calibration improve over
   English or multilingual calibration?
3. **Q3 — Tokenization.** Does tokenization density (tokens/word) help explain
   the observed degradation patterns?

## Experimental design

A `2 × 2 × 3` factorial grid plus baselines and tokenizer measurements, for 16
self-describing `results.json` records:

| Factor | Levels |
|---|---|
| Model | Llama-3.1-8B-Instruct (primary), Qwen-2.5-7B-Instruct (extension) |
| Method | GPTQ (4-bit, group 128, `desc_act=false`, `damp_percent=0.01`), AWQ (GEMM, zero-point) |
| Calibration | English, Multilingual, Turkish |
| Reference | FP16 baseline per model |

**Models**

| Model | HuggingFace ID |
|---|---|
| Llama-3.1-8B-Instruct | `meta-llama/Llama-3.1-8B-Instruct` |
| Qwen-2.5-7B-Instruct | `Qwen/Qwen2.5-7B-Instruct` |

**Calibration conditions** (128 sequences × 512 tokens, seed 42)

| Condition | Sources (weight) |
|---|---|
| English | C4-EN (0.70) / English Wikipedia (0.30) |
| Multilingual | C4-EN (0.25) + FineWeb-2 DE/FR/ZH/AR/TR (0.15 each) |
| Turkish | FineWeb-2 `tur_Latn` (0.70) / Turkish Wikipedia (0.30) |

**Evaluation tasks**

| Task | Language | Metric | Size |
|---|---|---|---|
| Belebele | TR (`tur_Latn`) + EN (`eng_Latn`) | 4-way MC accuracy | 900 / language |
| MMLU / TR-MMLU | TR + EN | 5-way MC accuracy | full split (baselines + Llama-GPTQ-EN); n=1000 subsample (seed 42) elsewhere |
| Perplexity | TR + EN | per-token NLL / PPL | held-out 100k-token corpora |

## Results

### Calibration comparison — Turkish Belebele accuracy (95% Wilson CIs)

| model | method | EN-cal | ML-cal | TR-cal | FP16 |
|---|---|---|---|---|---|
| llama-3.1-8b | awq | 0.503 ± 0.033 | 0.496 ± 0.033 | 0.498 ± 0.033 | 0.510 ± 0.033 |
| llama-3.1-8b | gptq | 0.467 ± 0.033 | 0.480 ± 0.033 | 0.470 ± 0.033 | 0.510 ± 0.033 |
| qwen-2.5-7b | awq | 0.430 ± 0.032 | 0.434 ± 0.032 | 0.441 ± 0.032 | 0.436 ± 0.032 |
| qwen-2.5-7b | gptq | 0.239 ± 0.028 | 0.233 ± 0.028 | 0.237 ± 0.028 | 0.436 ± 0.032 |

### Degradation vs FP16 — Turkish perplexity relative increase

| model | method | EN-cal | ML-cal | TR-cal |
|---|---|---|---|---|
| llama-3.1-8b | awq | +10.2% | +8.7% | +8.3% |
| llama-3.1-8b | gptq | **+49.7%** | +40.7% | **+19.1%** |
| qwen-2.5-7b | awq | +8.6% | +6.6% | +4.7% |
| qwen-2.5-7b | gptq | NaN (collapsed) | NaN (collapsed) | NaN (collapsed) |

Full per-language deltas across Belebele, MMLU, and perplexity are in
[`results/aggregated/degradation.md`](results/aggregated/degradation.md); the
calibration table with all CIs is in
[`results/aggregated/calibration_comparison.md`](results/aggregated/calibration_comparison.md).

### Tokenizer density

| model | TR tokens/word | EN tokens/word | TR/EN ratio |
|---|---|---|---|
| llama-3.1-8b | 2.28 | 1.41 | 1.62 |
| qwen-2.5-7b | 2.67 | 1.45 | 1.84 |

### Negative results & known failures

Reported honestly because they are part of what the experiment shows:

- **Qwen-2.5-GPTQ collapse.** All three Qwen-GPTQ conditions produced
  chance-level Belebele (~0.24) and NaN perplexity. This is a documented
  incompatibility between older `auto-gptq` and Qwen2's tied embeddings — **not**
  a calibration-language effect — so these runs are flagged as degenerate and
  excluded from every cross-model GPTQ conclusion. `notebooks/colab_full_eval.ipynb`
  attempts a re-quantization with the maintained `gptqmodel` fork; on the runtime
  we tested (torch 2.10 / cu128, transformers 5.x) the older artifacts were no
  longer loadable, so the collapse is retained as a methodological finding.
- **Q3 is underpowered.** The tokens-per-word ratio is essentially constant
  within a model, so there are only **two** distinct density values across the
  whole grid. The Pearson r = −0.49 between density and TR perplexity increase is
  therefore driven by two clusters, not by variation in tokenization, and is
  reported as descriptive only. Testing Q3 properly needs several more tokenizer
  families.
- **MMLU sample sizes are uneven.** Baselines and Llama-GPTQ-EN use the full
  split; the remaining quantized runs use an n=1000 seeded subsample (Wilson
  half-width ≈ ±0.031), fine for trend claims but marginal for small effects.

## Reproduce in 30 seconds (no GPU)

All tables and figures come from the committed raw `results.json` records, so the
aggregation step runs anywhere:

```bash
pip install -r requirements.txt        # numpy/pandas/matplotlib/pyyaml suffice for aggregate
python main.py --task aggregate        # reads ./results, writes results/aggregated/
```

This regenerates `results/aggregated/`: `calibration_comparison.{md,csv}`,
`degradation.{md,csv}`, `tokenizer_density.{md,csv}`,
`tokenization_vs_degradation.md`, `summary.json`, and the four PNG plots.

## Full pipeline (GPU)

Producing the quantized artifacts needs a CUDA GPU and the compiled GPTQ/AWQ
kernels; see `scripts/setup_container.sh` for a reproducible container build.
Everything is driven through `main.py --task <task>`, one grid cell per call:

```bash
python main.py --task list_experiments --all                 # inspect the grid

# 1. Data
python main.py --task data_prep_calibration --calibration turkish
python main.py --task data_prep_eval

# 2. FP16 baseline (per model)
python main.py --task baseline --model llama-3.1-8b-instruct \
    --evaluations belebele perplexity mmlu

# 3. Quantize + evaluate (one model x method x calibration)
python main.py --task quant_eval --model llama-3.1-8b-instruct \
    --method gptq --calibration turkish --evaluations belebele perplexity mmlu

# 4. Tokenizer density (per model)
python main.py --task tokenizer --model llama-3.1-8b-instruct

# 5. Aggregate
python main.py --task aggregate
```

**Clusters and containers.** The SLURM job scripts in `slurm/` are parameterized:
they run from `$SLURM_SUBMIT_DIR` and call `python` from your active environment
(no hardcoded paths). Regenerate them for your own grid with
`python main.py --task generate_slurm_tasks` (override `TRQB_PYTHON`,
`TRQB_GPU_GRES`, `TRQB_PROJECT_ROOT` as needed). For a single-node multi-GPU run,
see `scripts/run_parallel_experiments.sh`. On hosts with CUDA 11.x drivers (R470,
V100), install the CUDA 11.8 build of PyTorch first and pin the matching stack:

```bash
pip install torch==2.4.1+cu118 --extra-index-url https://download.pytorch.org/whl/cu118
pip install transformers==4.46.3 accelerate==0.34.2 auto-gptq==0.7.1 peft==0.13.0
pip install -r requirements.txt
```

## Repository structure

```
tr-quantbench/
├── main.py                   # single entry point: python main.py --task <task>
├── args.py                   # args_parser(): every command-line option
├── requirements.txt          # dependency set
│
├── experiments/              # all hyperparameters, seeds, dataset IDs
│   ├── grid.yaml             # the (model, method, calibration) grid
│   ├── models.yaml           # model registry
│   ├── quantization.yaml     # GPTQ / AWQ hyperparameters (seed 42)
│   ├── calibration.yaml      # calibration sources, weights, token budget
│   └── evaluation.yaml       # Belebele / MMLU / perplexity settings
│
├── src/
│   ├── pipeline/             # one run_* function per task (data_prep, baseline,
│   │                         #   quant_eval, tokenizer, aggregate, slurm_tasks, ...)
│   ├── params/               # typed dataclasses built from the CLI (get_run_params)
│   ├── data/                 # calibration.py, evaluation.py (corpus loaders)
│   ├── models/               # loader.py, quantize.py (GPTQ / AWQ wrappers)
│   ├── evaluation/           # belebele.py, mmlu.py, perplexity.py
│   ├── analysis/             # degradation.py (deltas vs FP16)
│   └── utils/                # io, run (seeding, banner) and eval helpers
│
├── scripts/                  # setup_container.sh, run_container_experiments.sh,
│                             #   run_parallel_experiments.sh, check_cuda_env.py
├── slurm/                    # parameterized SLURM job scripts
├── notebooks/                # colab_full_eval.ipynb (GPU eval helper)
└── results/                  # committed raw results.json + aggregated tables/plots
```

## Configuration & reproducibility

- All hyperparameters, seeds, token budgets, and dataset IDs live in `experiments/`.
  Do not hardcode them in source.
- **Fixed seed 42** across sampling, quantization, and evaluation.
- Quantization: 4-bit, group size 128; GPTQ `desc_act=false`, `damp_percent=0.01`;
  AWQ GEMM with zero-point. Calibration draws 128 sequences × 512 tokens.
- Every `results.json` carries a `provenance` block (git commit, timestamp, GPU,
  library versions, config-file SHA hashes) recorded at the aggregation pass, so
  each record is self-describing and the tables regenerate deterministically.

## Limitations & future work

- **Scale.** 2 models, 1 seed, 3 tasks — enough for the calibration-language and
  degradation stories, not for fine-grained effects.
- **Q3 needs more tokenizers.** Adding models with distinct TR/EN density (e.g.
  Gemma, Aya, Mistral-Nemo) would make the tokenization hypothesis testable.
- **More Turkish tasks.** XCOPA-TR and other TR generative-reasoning benchmarks
  would broaden coverage beyond Belebele/MMLU/perplexity.
- **Qwen-GPTQ recovery.** Re-quantize with `gptqmodel` on a compatible
  torch/transformers stack to turn the collapse into a fourth clean cell.

## References

- Chimoto, E. A., et al. (2026). *On the effect of calibration-data language on
  post-training quantization of multilingual LLMs.* (Reproduced and extended here
  to Turkish.)
- Frantar, E., Ashkboos, S., Hoefler, T., & Alistarh, D. (2023). *GPTQ: Accurate
  Post-Training Quantization for Generative Pre-trained Transformers.* ICLR.
- Lin, J., Tang, J., Tang, H., Yang, S., Dang, X., & Han, S. (2024). *AWQ:
  Activation-aware Weight Quantization for LLM Compression and Acceleration.* MLSys.
- Bandarkar, L., et al. (2024). *The Belebele Benchmark: a Parallel Reading
  Comprehension Dataset in 122 Language Variants.* ACL.
- Penedo, G., et al. (2024). *FineWeb-2: A sparse, multilingual pretraining
  corpus.* HuggingFace / NeurIPS Datasets & Benchmarks.
- Hendrycks, D., et al. (2021). *Measuring Massive Multitask Language
  Understanding (MMLU).* ICLR.

## Acknowledgments

TR-QuantBench originated as a graduate NLP course project at Sabancı University.

**Contributors**

- Mert Coskuner
- Hatice Eda Y.
- Oğulcan G.

Teammates are credited by first name and initial pending their consent to be
listed publicly by full name.

## License

Released under the [MIT License](LICENSE). Copyright (c) 2026 Mert Coskuner.

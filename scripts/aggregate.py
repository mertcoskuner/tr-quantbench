"""Aggregate per-experiment result JSONs into final tables (CSV + Markdown + PNG)."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

from params import RunParams
from src.analysis.degradation import compute_degradation
from util import ensure_dir


# ---------------------------------------------------------------------------
# Statistics helpers
# ---------------------------------------------------------------------------

def _wilson_ci(p: float | None, n: int | None, z: float = 1.96) -> tuple[float, float] | None:
    """95% Wilson score interval for a binomial proportion. Returns (lo, hi) or None."""
    if p is None or n is None or n <= 0:
        return None
    p = max(0.0, min(1.0, float(p)))
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = (z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def _fmt_acc_ci(p: float | None, n: int | None) -> str:
    if p is None:
        return "-"
    ci = _wilson_ci(p, n)
    if ci is None:
        return f"{p:.4f}"
    half = (ci[1] - ci[0]) / 2.0
    return f"{p:.4f} \u00b1 {half:.4f}"


def _fmt(v) -> str:
    if v is None:
        return "-"
    if isinstance(v, float):
        if math.isnan(v):
            return "-"
        return f"{v:.4f}"
    return str(v)


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _write_md_table(path: Path, title: str, rows: list[dict]) -> str:
    if not rows:
        md = f"## {title}\n\n_No data._\n"
        path.write_text(md, encoding="utf-8")
        return md
    cols = list(rows[0].keys())
    lines = [f"## {title}", ""]
    lines.append("| " + " | ".join(cols) + " |")
    lines.append("|" + "|".join(["---"] * len(cols)) + "|")
    for r in rows:
        lines.append("| " + " | ".join(_fmt(r.get(c)) for c in cols) + " |")
    md = "\n".join(lines) + "\n"
    path.write_text(md, encoding="utf-8")
    return md


# ---------------------------------------------------------------------------
# Discovery (kind-based, robust to nested directory layouts)
# ---------------------------------------------------------------------------

def _load_baselines(root: Path) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for path in sorted(root.rglob("results.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        if data.get("kind") == "baseline" and "model" in data:
            out[data["model"]] = data
    return out


def _load_quantized(root: Path) -> list[dict]:
    out: list[dict] = []
    for path in sorted(root.rglob("results.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        if data.get("kind") == "quantized" and {"model", "method", "calibration"} <= data.keys():
            out.append(data)
    return out


def _load_tokenizers(root: Path) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for path in sorted(root.rglob("results.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        if data.get("kind") == "tokenizer_density" and "model" in data:
            out[data["model"]] = data
    return out


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run_aggregate(params: RunParams) -> None:
    """
    Walk the configured results root and produce cross-cutting tables under
    {results_root}/aggregated/:

        A) calibration_comparison: TR Belebele + MMLU per (model, method, calibration)
           plus FP16 baseline, with 95% Wilson CIs on accuracies.
        B) degradation: per (model, method, calibration), TR vs EN deltas across
           Belebele, MMLU and perplexity, with tokens/word density joined in.
        C) tokenizer_density: tokens/word, tokens/sentence per model with corpus
           stats and a methodology note.
        D) tokenization_vs_degradation: scatter and Pearson r between
           TR/EN tokens-per-word ratio and TR perplexity relative increase (Q3).
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    results_root = Path(params.pipeline.results_dir)
    out_root = ensure_dir(results_root / "aggregated")

    baselines = _load_baselines(results_root)
    quantized_runs = _load_quantized(results_root)
    tokenizer_runs = _load_tokenizers(results_root)

    print(
        f"[aggregate] root={results_root} "
        f"baselines={len(baselines)} quantized={len(quantized_runs)} "
        f"tokenizer={len(tokenizer_runs)}"
    )

    # -- C) Tokenizer density (built first so degradation table can join) ---
    table_c_rows: list[dict] = []
    density_by_model: dict[str, float] = {}
    for model, data in tokenizer_runs.items():
        by_lang = data.get("by_language", {})
        tr = by_lang.get("turkish", {})
        en = by_lang.get("english", {})
        tr_tpw = tr.get("tokens_per_word")
        en_tpw = en.get("tokens_per_word")
        ratio = (tr_tpw / en_tpw) if (tr_tpw is not None and en_tpw) else None
        if ratio is not None:
            density_by_model[model] = ratio
        table_c_rows.append({
            "model": model,
            "tr_tokens_per_word": tr_tpw,
            "en_tokens_per_word": en_tpw,
            "ratio_tr_over_en": ratio,
            "tr_tokens_per_sentence": tr.get("tokens_per_sentence"),
            "en_tokens_per_sentence": en.get("tokens_per_sentence"),
            "tr_n_words": tr.get("n_words"),
            "en_n_words": en.get("n_words"),
        })

    _write_csv(out_root / "tokenizer_density.csv", table_c_rows)
    md_c_body = _write_md_table(
        out_root / "_tokenizer_density_table.md",
        "Tokenizer Density (TR vs EN)",
        table_c_rows,
    )
    methods_note = (
        "\n### Methodology\n\n"
        "Tokens-per-word and tokens-per-sentence are computed on held-out Turkish "
        "(mC4-TR / Turkish Wikipedia) and English (C4-EN / English Wikipedia) corpora, "
        "matched in target token budget. Words are counted by whitespace splitting on "
        "Unicode-normalised text; sentences are split with a Unicode-aware regex on "
        "terminal punctuation. Both corpora are tokenised with the model's own fast "
        "tokenizer, excluding added special tokens. The TR/EN ratio is the headline "
        "indicator because it cancels corpus-length effects and is the quantity "
        "directly relevant to activation-window utilisation under PTQ. All raw counts "
        "(n_words, n_tokens, n_sentences) are emitted alongside the ratios for full "
        "reproducibility.\n"
    )
    (out_root / "tokenizer_density.md").write_text(md_c_body + methods_note, encoding="utf-8")

    if table_c_rows:
        labels = [r["model"] for r in table_c_rows]
        x = range(len(labels))
        bar_w = 0.35
        tr_vals = [r.get("tr_tokens_per_word") or 0.0 for r in table_c_rows]
        en_vals = [r.get("en_tokens_per_word") or 0.0 for r in table_c_rows]
        fig, ax = plt.subplots(figsize=(max(5, len(labels) * 1.6), 4.5))
        ax.bar([xi - bar_w / 2 for xi in x], tr_vals, width=bar_w, label="Turkish")
        ax.bar([xi + bar_w / 2 for xi in x], en_vals, width=bar_w, label="English")
        ax.set_xticks(list(x))
        ax.set_xticklabels(labels)
        ax.set_ylabel("tokens / word")
        ax.set_title("Tokenizer Density (TR vs EN)")
        ax.legend()
        ax.grid(axis="y", linestyle="--", alpha=0.5)
        fig.tight_layout()
        fig.savefig(out_root / "tokenizer_density.png", dpi=150)
        plt.close(fig)

    # -- A) Calibration comparison (Belebele + MMLU, with CIs) --------------
    grouping_bel: dict[tuple[str, str], dict[str, dict]] = {}
    grouping_mmlu: dict[tuple[str, str], dict[str, dict]] = {}
    for q in quantized_runs:
        bel_lang = q.get("evaluations", {}).get("belebele", {}).get("by_language", {})
        mmlu_lang = q.get("evaluations", {}).get("mmlu", {}).get("by_language", {})
        key = (q["model"], q["method"])
        if "turkish" in bel_lang:
            grouping_bel.setdefault(key, {})[q["calibration"]] = bel_lang["turkish"]
        if "turkish" in mmlu_lang:
            grouping_mmlu.setdefault(key, {})[q["calibration"]] = mmlu_lang["turkish"]

    table_a_rows: list[dict] = []
    keys = sorted(set(grouping_bel.keys()) | set(grouping_mmlu.keys()))
    for (model, method) in keys:
        row: dict = {"model": model, "method": method}
        per_cal_bel = grouping_bel.get((model, method), {})
        for cal in ("english", "multilingual", "turkish"):
            entry = per_cal_bel.get(cal, {})
            row[f"bel_tr_{cal}"] = entry.get("accuracy")
            row[f"bel_tr_{cal}_n"] = entry.get("n_examples")
        b_bel = baselines.get(model, {}).get("evaluations", {}).get("belebele", {}).get("by_language", {}).get("turkish", {})
        row["bel_tr_fp16"] = b_bel.get("accuracy")
        row["bel_tr_fp16_n"] = b_bel.get("n_examples")

        per_cal_mmlu = grouping_mmlu.get((model, method), {})
        for cal in ("english", "multilingual", "turkish"):
            entry = per_cal_mmlu.get(cal, {})
            row[f"mmlu_tr_{cal}"] = entry.get("accuracy")
            row[f"mmlu_tr_{cal}_n"] = entry.get("n_examples")
        b_mmlu = baselines.get(model, {}).get("evaluations", {}).get("mmlu", {}).get("by_language", {}).get("turkish", {})
        row["mmlu_tr_fp16"] = b_mmlu.get("accuracy")
        row["mmlu_tr_fp16_n"] = b_mmlu.get("n_examples")
        table_a_rows.append(row)

    _write_csv(out_root / "calibration_comparison.csv", table_a_rows)

    if table_a_rows:
        lines = ["## Calibration Comparison (TR accuracy on Belebele and MMLU)", ""]
        header = ["model", "method",
                  "bel EN-cal", "bel ML-cal", "bel TR-cal", "bel FP16",
                  "mmlu EN-cal", "mmlu ML-cal", "mmlu TR-cal", "mmlu FP16"]
        lines.append("| " + " | ".join(header) + " |")
        lines.append("|" + "|".join(["---"] * len(header)) + "|")
        for r in table_a_rows:
            cells = [
                _fmt(r["model"]), _fmt(r["method"]),
                _fmt_acc_ci(r.get("bel_tr_english"), r.get("bel_tr_english_n")),
                _fmt_acc_ci(r.get("bel_tr_multilingual"), r.get("bel_tr_multilingual_n")),
                _fmt_acc_ci(r.get("bel_tr_turkish"), r.get("bel_tr_turkish_n")),
                _fmt_acc_ci(r.get("bel_tr_fp16"), r.get("bel_tr_fp16_n")),
                _fmt_acc_ci(r.get("mmlu_tr_english"), r.get("mmlu_tr_english_n")),
                _fmt_acc_ci(r.get("mmlu_tr_multilingual"), r.get("mmlu_tr_multilingual_n")),
                _fmt_acc_ci(r.get("mmlu_tr_turkish"), r.get("mmlu_tr_turkish_n")),
                _fmt_acc_ci(r.get("mmlu_tr_fp16"), r.get("mmlu_tr_fp16_n")),
            ]
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")
        lines.append("_Accuracy values are reported with 95% Wilson score intervals._")
        md_a = "\n".join(lines) + "\n"
    else:
        md_a = "## Calibration Comparison (TR accuracy on Belebele and MMLU)\n\n_No data._\n"
    (out_root / "calibration_comparison.md").write_text(md_a, encoding="utf-8")

    if table_a_rows:
        labels = [f"{r['model']}\n{r['method']}" for r in table_a_rows]
        x = range(len(labels))
        bar_w = 0.2
        cals = ("english", "multilingual", "turkish", "fp16")
        cal_keys = ("bel_tr_english", "bel_tr_multilingual", "bel_tr_turkish", "bel_tr_fp16")
        fig, ax = plt.subplots(figsize=(max(6, len(labels) * 1.6), 4.5))
        for i, (cal, key) in enumerate(zip(cals, cal_keys)):
            vals = [r.get(key) or 0.0 for r in table_a_rows]
            offset = (i - len(cals) / 2 + 0.5) * bar_w
            ax.bar([xi + offset for xi in x], vals, width=bar_w, label=cal)
        ax.set_xticks(list(x))
        ax.set_xticklabels(labels)
        ax.set_ylabel("TR Belebele accuracy")
        ax.set_title("Calibration Comparison (Turkish Belebele)")
        ax.legend()
        ax.grid(axis="y", linestyle="--", alpha=0.5)
        fig.tight_layout()
        fig.savefig(out_root / "calibration_comparison.png", dpi=150)
        plt.close(fig)

    # -- B) Degradation table (Belebele + MMLU + PPL + density join) --------
    table_b_rows: list[dict] = []
    for q in quantized_runs:
        if q["model"] not in baselines:
            print(f"[aggregate] WARNING: no baseline for {q['model']}, skipping")
            continue
        deg = compute_degradation(
            baselines[q["model"]].get("evaluations", {}),
            q.get("evaluations", {}),
        )["by_task"]
        row = {
            "model": q["model"],
            "method": q["method"],
            "calibration": q["calibration"],
        }
        bel = deg.get("belebele", {}).get("by_language", {})
        row["tr_belebele_delta"] = bel.get("turkish", {}).get("delta")
        row["en_belebele_delta"] = bel.get("english", {}).get("delta")
        mmlu = deg.get("mmlu", {}).get("by_language", {})
        row["tr_mmlu_delta"] = mmlu.get("turkish", {}).get("delta")
        row["en_mmlu_delta"] = mmlu.get("english", {}).get("delta")
        ppl = deg.get("perplexity", {}).get("by_language", {})
        row["tr_ppl_relative"] = ppl.get("turkish", {}).get("relative")
        row["en_ppl_relative"] = ppl.get("english", {}).get("relative")
        row["tr_over_en_tokens_per_word"] = density_by_model.get(q["model"])
        table_b_rows.append(row)

    _write_csv(out_root / "degradation.csv", table_b_rows)
    _write_md_table(
        out_root / "degradation.md",
        "Degradation vs FP16 Baseline (TR vs EN, joined with tokenizer density)",
        table_b_rows,
    )

    # Sanity check: which runs collapsed to near-random or produced NaN PPL?
    collapsed: list[str] = []
    for q in quantized_runs:
        ev = q.get("evaluations", {})
        bel_tr = ev.get("belebele", {}).get("by_language", {}).get("turkish", {})
        bel_en = ev.get("belebele", {}).get("by_language", {}).get("english", {})
        ppl_tr = ev.get("perplexity", {}).get("by_language", {}).get("turkish", {}).get("ppl")
        tag = f"{q['model']}/{q['method']}/{q['calibration']}"
        reasons = []
        if bel_tr.get("accuracy", 0) < 0.30 and bel_en.get("accuracy", 0) < 0.30:
            reasons.append("Belebele near random (<0.30 both langs)")
        if isinstance(ppl_tr, float) and math.isnan(ppl_tr):
            reasons.append("TR perplexity NaN")
        if reasons:
            collapsed.append(f"- **{tag}**: " + "; ".join(reasons))
    if collapsed:
        with open(out_root / "degradation.md", "a", encoding="utf-8") as f:
            f.write("\n### Degenerate runs (excluded from headline claims)\n\n")
            f.write("\n".join(collapsed) + "\n")
            f.write(
                "\n_These runs likely reflect a quantizer/model compatibility failure "
                "rather than a calibration-language effect. Report them as such; do not "
                "include in TR-vs-EN degradation conclusions._\n"
            )

    if table_b_rows:
        labels = [f"{r['model']}\n{r['method']} / {r['calibration']}" for r in table_b_rows]
        x = range(len(labels))
        bar_w = 0.35
        tr_vals = [r.get("tr_belebele_delta") or 0.0 for r in table_b_rows]
        en_vals = [r.get("en_belebele_delta") or 0.0 for r in table_b_rows]
        fig, ax = plt.subplots(figsize=(max(6, len(labels) * 1.4), 4.5))
        ax.bar([xi - bar_w / 2 for xi in x], tr_vals, width=bar_w, label="TR \u0394accuracy")
        ax.bar([xi + bar_w / 2 for xi in x], en_vals, width=bar_w, label="EN \u0394accuracy")
        ax.set_xticks(list(x))
        ax.set_xticklabels(labels, rotation=20, ha="right")
        ax.set_ylabel("Belebele accuracy drop (baseline - quantized)")
        ax.set_title("Degradation: TR vs EN")
        ax.axhline(0, color="black", linewidth=0.6)
        ax.legend()
        ax.grid(axis="y", linestyle="--", alpha=0.5)
        fig.tight_layout()
        fig.savefig(out_root / "degradation.png", dpi=150)
        plt.close(fig)

    # -- D) Tokenization vs degradation (Q3) --------------------------------
    pearson: float | None = None
    scatter_rows = [
        r for r in table_b_rows
        if r.get("tr_over_en_tokens_per_word") is not None
        and r.get("tr_ppl_relative") is not None
        and isinstance(r.get("tr_ppl_relative"), (int, float))
        and not math.isnan(float(r["tr_ppl_relative"]))
    ]
    if scatter_rows:
        xs = [float(r["tr_over_en_tokens_per_word"]) for r in scatter_rows]
        ys = [float(r["tr_ppl_relative"]) for r in scatter_rows]
        n = len(xs)
        mx = sum(xs) / n
        my = sum(ys) / n
        sxy = sum((xs[i] - mx) * (ys[i] - my) for i in range(n))
        sxx = sum((xs[i] - mx) ** 2 for i in range(n))
        syy = sum((ys[i] - my) ** 2 for i in range(n))
        pearson = sxy / math.sqrt(sxx * syy) if sxx > 0 and syy > 0 else float("nan")
        unique_x = len({round(v, 6) for v in xs})
        degenerate_x = unique_x < 3

        fig, ax = plt.subplots(figsize=(7, 5))
        markers = {"gptq": "o", "awq": "s"}
        for r in scatter_rows:
            ax.scatter(
                r["tr_over_en_tokens_per_word"],
                r["tr_ppl_relative"],
                marker=markers.get(r["method"], "x"),
                s=80,
                label=f"{r['model']}/{r['method']}/{r['calibration']}",
            )
        ax.set_xlabel("TR / EN tokens-per-word ratio")
        ax.set_ylabel("TR perplexity relative increase")
        ax.set_title(f"Tokenization density vs TR degradation (Pearson r = {pearson:.3f})")
        ax.grid(linestyle="--", alpha=0.5)
        ax.legend(fontsize=7, loc="best")
        fig.tight_layout()
        fig.savefig(out_root / "tokenization_vs_degradation.png", dpi=150)
        plt.close(fig)

        lines = [
            "## Tokenization vs TR Degradation (Q3)",
            "",
            "| model | method | calibration | tr_over_en_tpw | tr_ppl_relative |",
            "|---|---|---|---|---|",
        ]
        for r in scatter_rows:
            lines.append(
                f"| {r['model']} | {r['method']} | {r['calibration']} | "
                f"{_fmt(r['tr_over_en_tokens_per_word'])} | {_fmt(r['tr_ppl_relative'])} |"
            )
        lines.append("")
        lines.append(f"**Pearson correlation (r):** {pearson:.4f} over {n} runs.")
        if degenerate_x:
            lines.append("")
            lines.append(
                f"> Note: only {unique_x} distinct TR/EN tokens-per-word values are present "
                "(one per model). Within-model variance in degradation reflects method and "
                "calibration, not tokenization density, so this correlation is **not "
                "meaningful** until more tokenizers are added. Compare the two model means "
                "instead."
            )
        lines.append("")
        lines.append(
            "_A higher TR/EN tokens-per-word ratio paired with a larger TR perplexity "
            "increase would support the hypothesis that tokenization density helps "
            "explain differential Turkish degradation under 4-bit PTQ._"
        )
        (out_root / "tokenization_vs_degradation.md").write_text(
            "\n".join(lines) + "\n", encoding="utf-8"
        )

    # -- summary.json -------------------------------------------------------
    summary = {
        "results_root": str(results_root),
        "n_baselines": len(baselines),
        "n_quantized_runs": len(quantized_runs),
        "n_tokenizer_runs": len(tokenizer_runs),
        "calibration_comparison": table_a_rows,
        "degradation": table_b_rows,
        "tokenizer_density": table_c_rows,
        "tokenization_vs_degradation": {
            "pearson_r": pearson,
            "n_points": len(scatter_rows) if scatter_rows else 0,
        },
    }
    (out_root / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print(f"[aggregate] wrote tables, plots, and summary.json under {out_root}")

"""List experiments defined in experiments.yaml.

Filtering rules:
  - --ids id1 id2 ...   : show only those IDs (across experiments + baselines + tokenizer_analysis)
  - --all               : include rows with required: false
  - default             : show only required: true rows
"""

from __future__ import annotations

from params import RunParams
from util import load_yaml


def run_list_experiments(params: RunParams) -> None:
    """Print the experiment grid (baselines, quantization runs, tokenizer rows)."""
    grid = load_yaml(params.pipeline.experiments_file)

    baselines = grid.get("baselines", [])
    experiments = grid.get("experiments", [])
    tokenizer_runs = grid.get("tokenizer_analysis", [])

    ids = params.pipeline.ids
    include_optional = params.pipeline.all_experiments

    baseline_lines = []
    for row in baselines:
        keep = False
        if ids:
            if row.get("id") in ids or row.get("model") in ids:
                keep = True
        elif include_optional or row.get("required", False):
            keep = True
        if not keep:
            continue
        if row.get("required"):
            flag = "REQ"
        else:
            flag = "opt"
        row_id = row.get("id", row.get("model", "?"))
        line = f"  [{flag}]  base    {row_id:24s}  model={row['model']}"
        if "evaluations" in row:
            line += "  evals=" + ",".join(row["evaluations"])
        baseline_lines.append(line)

    quant_lines = []
    for row in experiments:
        keep = False
        if ids:
            if row.get("id") in ids or row.get("model") in ids:
                keep = True
        elif include_optional or row.get("required", False):
            keep = True
        if not keep:
            continue
        if row.get("required"):
            flag = "REQ"
        else:
            flag = "opt"
        row_id = row.get("id", row.get("model", "?"))
        line = (
            f"  [{flag}]  quant   {row_id:24s}"
            f"  model={row['model']}  method={row['method']}  calibration={row['calibration']}"
        )
        if "evaluations" in row:
            line += "  evals=" + ",".join(row["evaluations"])
        quant_lines.append(line)

    tokenizer_lines = []
    for row in tokenizer_runs:
        keep = False
        if ids:
            if row.get("id") in ids or row.get("model") in ids:
                keep = True
        elif include_optional or row.get("required", False):
            keep = True
        if not keep:
            continue
        if row.get("required"):
            flag = "REQ"
        else:
            flag = "opt"
        row_id = row.get("id", row.get("model", "?"))
        line = f"  [{flag}]  tok     {row_id:24s}  model={row['model']}"
        tokenizer_lines.append(line)

    print(f"# {params.pipeline.experiments_file}")
    if ids:
        print(f"# filter: ids={list(ids)}  include_optional={include_optional}")
    else:
        print(f"# filter: ids=-  include_optional={include_optional}")
    print()

    if baseline_lines:
        print("Baselines (FP16):")
        for line in baseline_lines:
            print(line)
        print()

    if quant_lines:
        print("Quantization experiments:")
        for line in quant_lines:
            print(line)
        print()

    if tokenizer_lines:
        print("Tokenizer analysis:")
        for line in tokenizer_lines:
            print(line)
        print()

    total = len(baseline_lines) + len(quant_lines) + len(tokenizer_lines)
    print(f"Total selected: {total}")

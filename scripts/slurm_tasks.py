"""Generate Slurm sbatch scripts from experiments.yaml for cluster fan-out."""

from __future__ import annotations

import os
import stat
from pathlib import Path

from params import RunParams
from util import load_yaml


PYTHON_PATH = os.environ.get("TRQB_PYTHON", "python")
GPU_GRES = os.environ.get("TRQB_GPU_GRES", "gpu:1")
PROJECT_ROOT = os.environ.get("TRQB_PROJECT_ROOT", "$SLURM_SUBMIT_DIR")
BASELINE_TIME = "05:00:00"
QUANT_TIME = "07:00:00"
TOKENIZER_TIME = "00:30:00"


def run_generate_slurm_tasks(params: RunParams) -> None:
    """
    Walk experiments.yaml and emit one Slurm sbatch script per selected row plus
    a submit_all.sh convenience wrapper.

    Selection follows the same rules as `list_experiments`:
        - --ids id1 id2 ...   : only those IDs (matched on id or model)
        - --all               : include rows with required: false
        - default             : required: true only

    Three row kinds produce three task types:
        - baselines       -> --task baseline --model X
        - experiments     -> --task quant_eval --model X --method Y --calibration Z
        - tokenizer       -> --task tokenizer --model X       (no GPU, 15-min cap)

    Outputs are written to slurm/{id}.sh; submit_all.sh runs `sbatch` on each.
    """
    grid = load_yaml(params.pipeline.experiments_file)

    baselines = grid.get("baselines", [])
    experiments = grid.get("experiments", [])
    tokenizer_runs = grid.get("tokenizer_analysis", [])

    ids = params.pipeline.ids
    include_optional = params.pipeline.all_experiments

    out_dir = Path("slurm")
    out_dir.mkdir(parents=True, exist_ok=True)
    log_dir = Path("logs")
    log_dir.mkdir(parents=True, exist_ok=True)

    written: list[Path] = []

    for row in baselines:
        keep = False
        if ids:
            if row.get("id") in ids or row.get("model") in ids:
                keep = True
        elif include_optional or row.get("required", False):
            keep = True
        if not keep:
            continue
        job_id = f"baseline-{row['model']}"
        cmd = (
            f"{PYTHON_PATH} {PROJECT_ROOT}/main.py "
            f"--task baseline --model {row['model']}"
        )
        evals = row.get("evaluations")
        if evals:
            cmd += " --evaluations " + " ".join(evals)
        sbatch_lines = [
            "#!/bin/bash",
            f"#SBATCH --job-name=trqb_{job_id}",
            f"#SBATCH --output=logs/{job_id}.out",
            f"#SBATCH --error=logs/{job_id}.err",
            f"#SBATCH --time={BASELINE_TIME}",
            "#SBATCH --cpus-per-task=4",
            "#SBATCH --mem=32G",
            "#SBATCH --partition=cuda",
            "#SBATCH --qos=cuda",
            f"#SBATCH --gres={GPU_GRES}",
            "",
            "set -euo pipefail",
            f"cd {PROJECT_ROOT}",
            f"{PYTHON_PATH} {PROJECT_ROOT}/scripts/check_cuda_env.py",
            cmd,
            "",
        ]
        path = out_dir / f"{job_id}.sh"
        path.write_text("\n".join(sbatch_lines), encoding="utf-8")
        path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        written.append(path)

    for row in experiments:
        keep = False
        if ids:
            if row.get("id") in ids or row.get("model") in ids:
                keep = True
        elif include_optional or row.get("required", False):
            keep = True
        if not keep:
            continue
        job_id = row["id"]
        cmd = (
            f"{PYTHON_PATH} {PROJECT_ROOT}/main.py "
            f"--task quant_eval "
            f"--model {row['model']} "
            f"--method {row['method']} "
            f"--calibration {row['calibration']}"
        )
        evals = row.get("evaluations")
        if evals:
            cmd += " --evaluations " + " ".join(evals)
        sbatch_lines = [
            "#!/bin/bash",
            f"#SBATCH --job-name=trqb_{job_id}",
            f"#SBATCH --output=logs/{job_id}.out",
            f"#SBATCH --error=logs/{job_id}.err",
            f"#SBATCH --time={QUANT_TIME}",
            "#SBATCH --cpus-per-task=4",
            "#SBATCH --mem=32G",
            "#SBATCH --partition=cuda",
            "#SBATCH --qos=cuda",
            f"#SBATCH --gres={GPU_GRES}",
            "",
            "set -euo pipefail",
            f"cd {PROJECT_ROOT}",
            f"{PYTHON_PATH} {PROJECT_ROOT}/scripts/check_cuda_env.py",
            cmd,
            "",
        ]
        path = out_dir / f"{job_id}.sh"
        path.write_text("\n".join(sbatch_lines), encoding="utf-8")
        path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        written.append(path)

    for row in tokenizer_runs:
        keep = False
        if ids:
            if row.get("id") in ids or row.get("model") in ids:
                keep = True
        elif include_optional or row.get("required", False):
            keep = True
        if not keep:
            continue
        job_id = f"tokenizer-{row['model']}"
        cmd = (
            f"{PYTHON_PATH} {PROJECT_ROOT}/main.py "
            f"--task tokenizer --model {row['model']}"
        )
        sbatch_lines = [
            "#!/bin/bash",
            f"#SBATCH --job-name=trqb_{job_id}",
            f"#SBATCH --output=logs/{job_id}.out",
            f"#SBATCH --error=logs/{job_id}.err",
            f"#SBATCH --time={TOKENIZER_TIME}",
            "#SBATCH --partition=cuda",
            "#SBATCH --qos=cuda",
            "#SBATCH --cpus-per-task=4",
            "#SBATCH --mem=32G",
            "",
            "set -euo pipefail",
            f"cd {PROJECT_ROOT}",
            cmd,
            "",
        ]
        path = out_dir / f"{job_id}.sh"
        path.write_text("\n".join(sbatch_lines), encoding="utf-8")
        path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        written.append(path)

    submit_all = out_dir / "submit_all.sh"
    submit_lines = [
        "#!/bin/bash",
        f"# Submit all {len(written)} sbatch scripts in this directory.",
        "set -e",
        "for f in \"$(dirname \"$0\")\"/*.sh; do",
        "    [ \"$(basename \"$f\")\" = \"submit_all.sh\" ] && continue",
        "    echo \"sbatch $f\"",
        "    sbatch \"$f\"",
        "done",
        "",
    ]
    submit_all.write_text("\n".join(submit_lines), encoding="utf-8")
    submit_all.chmod(submit_all.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

    print(f"[generate_slurm_tasks] wrote {len(written)} sbatch scripts under {out_dir}/")
    for p in written:
        print(f"  {p}")
    print(f"  {submit_all}  (wrapper)")

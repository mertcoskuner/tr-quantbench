"""
TR-QuantBench - the project's single entry point.

Parses arguments once (via arguments.parse_arguments), then routes to the
appropriate function in scripts/. No other file defines main() or argparse.
"""

from __future__ import annotations

from arguments import parse_arguments
from scripts import (
    run_aggregate,
    run_baseline,
    run_data_prep_calibration,
    run_data_prep_eval,
    run_generate_slurm_tasks,
    run_list_experiments,
    run_quant_eval,
    run_tokenizer,
)
from util import announce


def main() -> None:
    """Parse args, announce the run, then route to the matching run_* function."""
    params = parse_arguments()
    announce(params)

    task = params.pipeline.task
    if task == "data_prep_calibration":
        run_data_prep_calibration(params)
    elif task == "data_prep_eval":
        run_data_prep_eval(params)
    elif task == "baseline":
        run_baseline(params)
    elif task == "tokenizer":
        run_tokenizer(params)
    elif task == "quant_eval":
        run_quant_eval(params)
    elif task == "aggregate":
        run_aggregate(params)
    elif task == "generate_slurm_tasks":
        run_generate_slurm_tasks(params)
    elif task == "list_experiments":
        run_list_experiments(params)
    else:
        raise ValueError(f"Unknown task: {task}")


if __name__ == "__main__":
    main()

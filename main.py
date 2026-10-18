"""Entry point: dispatch ``--task`` to its pipeline step."""

from __future__ import annotations

from args import args_parser
from src.params.run_params import get_run_params
from src.pipeline.aggregate import run_aggregate
from src.pipeline.baseline import run_baseline
from src.pipeline.data_prep import run_data_prep_calibration, run_data_prep_eval
from src.pipeline.list_experiments import run_list_experiments
from src.pipeline.quant_eval import run_quant_eval
from src.pipeline.slurm_tasks import run_generate_slurm_tasks
from src.pipeline.tokenizer import run_tokenizer
from src.utils.run_helper import announce


def main() -> None:
    """Build the run parameters, print the banner and run the selected step."""
    params = get_run_params(args_parser())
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

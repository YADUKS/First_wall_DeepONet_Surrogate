"""Frozen selected model, nested training sizes PER FAMILY, independent seeds."""
from pathlib import Path
import json
from .tuning import final_settings, run_cell
from src.data.design import file_digest

def train_scaling_run(cfg, size, seed):
    from src.analysis.metrics import evaluate
    run = final_settings(cfg, seed, size, scaling=True)
    run_cell(run)
    for split, data_path in (('test', cfg.dataset_path), ('ood', cfg.ood_dataset_path)):
        path = Path(run.outdir)/f'all_{split}_cases_grid_summary.json'
        if path.exists():
            saved = json.loads(path.read_text())
            if (saved['checkpoint_sha256'] == file_digest(run.model_path)
                    and saved['evaluation_dataset_sha256'] == file_digest(data_path)):
                print(f'Reusing completed {split} evaluation: {run.run_name}')
                continue
        evaluate(run, split=split)

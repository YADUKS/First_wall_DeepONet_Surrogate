"""Paired held-out error comparison for the original and reference-flux models."""
from dataclasses import replace

import numpy as np

from src.config import FAMILIES
from .metrics import write_rows
from .report import collect_runs, report_dir


METRICS = {
    'rmse_K': ('mean_case_rmse_K', 1),
    'peak_temperature_error_K': ('mean_max_temperature_error_K', 1),
    'relative_l2_percent': ('mean_case_relative_l2', 100),
    'temperature_rise_relative_l2_percent': ('mean_case_temperature_rise_relative_l2', 100),
}


def compare_reference_flux(cfg, size, seeds):
    direct = replace(cfg, reference_flux=False)
    reference = replace(cfg, reference_flux=True)
    rows, summary_rows = [], []
    for scope, split in (('id', 'test'), ('ood', 'ood')):
        direct_runs = collect_runs(direct, size, seeds, split)
        reference_runs = collect_runs(reference, size, seeds, split)
        pairs = []
        for original, scaled in zip(direct_runs, reference_runs):
            a, b = original['summary'], scaled['summary']
            if (original['seed'] != scaled['seed'] or a['case_ids'] != b['case_ids']
                    or a['evaluation_dataset_sha256'] != b['evaluation_dataset_sha256']):
                raise ValueError('Paired runs must use identical seeds and held-out cases.')
            if {**a['architecture'], 'branch_in': a['architecture']['branch_in'] - 1} != b['architecture']:
                raise ValueError('Paired models must share an architecture apart from the heat-flux input.')
            pairs.append((original['seed'], a, b))

        for family in ('all', *FAMILIES):
            for label, (key, scale) in METRICS.items():
                values = []
                for seed, a, b in pairs:
                    direct_metrics, reference_metrics = (a, b) if family == 'all' else (
                        a['by_family'][family], b['by_family'][family])
                    direct_value = direct_metrics[key] * scale
                    reference_value = reference_metrics[key] * scale
                    change = reference_value - direct_value
                    values.append((direct_value, reference_value, change))
                    rows.append({'scope': scope, 'family': family, 'metric': label, 'seed': seed,
                                 'direct': direct_value, 'reference_flux': reference_value, 'change': change})
                means = np.mean(values, axis=0)
                summary_rows.append({'scope': scope, 'family': family, 'metric': label, 'seeds': len(values),
                                     'direct_mean': means[0], 'reference_flux_mean': means[1],
                                     'mean_change': means[2],
                                     'change_sample_sd': np.std(values, axis=0, ddof=1)[2] if len(values) > 1 else None})

    root = report_dir(reference)/'comparison'/f'N{size:04d}'
    write_rows(root/'paired_seeds.csv', rows)
    write_rows(root/'summary.csv', summary_rows)
    print(f'Reference-flux comparison: {root}', flush=True)
    return root

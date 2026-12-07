"""CPU reports for activation grids, learning rate, training sizes and seeds."""
from pathlib import Path
import csv
import json
import numpy as np
from src.activation_spec import GRID_ACTIVATIONS, ACTIVATION_LABELS, grid_stage
from src.data.design import file_digest
from .metrics import write_rows, save_figure


def report_dir(cfg):
    root = cfg.output_root/'reports'/cfg.case_tag
    return root/'reference_flux' if cfg.reference_flux else root


def read_rows(path):
    with Path(path).open(newline='', encoding='utf-8') as stream:
        return list(csv.DictReader(stream))


def plot_tuning(cfg, stage, result):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 5), layout='constrained')
    rows = result['cells']
    if stage in GRID_ACTIVATIONS:
        matrix = np.array([r['val_relative_l2'] for r in rows]).reshape(len(cfg.tuning_layers), len(cfg.tuning_neurons))
        image = ax.imshow(matrix, aspect='auto', origin='lower', cmap='viridis_r')
        ax.set(xticks=range(len(cfg.tuning_neurons)), xticklabels=cfg.tuning_neurons,
               yticks=range(len(cfg.tuning_layers)), yticklabels=cfg.tuning_layers,
               xlabel='Neurons per hidden layer', ylabel='Hidden layers',
               title=ACTIVATION_LABELS[GRID_ACTIVATIONS[stage]]+' validation relative L2')
        fig.colorbar(image, ax=ax, label='Mean-case relative L2 (Kelvin)')
    else:
        ax.plot([r['fields']['lr'] for r in rows], [r['val_relative_l2'] for r in rows], 'o-')
        ax.set(xscale='log', xlabel='Learning rate', ylabel='Validation mean-case relative L2')
    save_figure(cfg, fig, report_dir(cfg)/'tuning'/stage)
    plt.close(fig)


def collect_runs(cfg, size, seeds, split='test'):
    from src.training.tuning import final_settings, check_existing, selection
    selected = selection(cfg, 'lr')
    training_hash = selected['dataset_sha256']
    evaluation_hash = file_digest(cfg.ood_dataset_path) if split == 'ood' else training_hash
    records, signature = [], None
    for seed in seeds:
        run = final_settings(cfg, seed, size, scaling=True, selected=selected)
        if not check_existing(run, dataset_sha256=training_hash):
            raise FileNotFoundError(f'Complete training and evaluation for {run.run_name} first.')
        summary = json.loads((Path(run.outdir)/f'all_{split}_cases_grid_summary.json').read_text())
        if (summary['checkpoint_sha256'] != file_digest(run.model_path)
                or summary['dataset_sha256'] != training_hash
                or summary['evaluation_dataset_sha256'] != evaluation_hash):
            raise ValueError('Stale evaluation metrics; evaluate the completed model again.')
        current = (summary['architecture'], summary['case_ids'], summary['evaluation_dataset_sha256'])
        if signature is not None and current != signature:
            raise ValueError('Compared models must share architecture and held-out cases.')
        signature = current
        records.append({'seed': seed, 'cfg': run, 'summary': summary,
                        'cases': read_rows(Path(run.outdir)/f'all_{split}_cases_grid_metrics.csv')})
    return records


def _requested_seeds(seeds, baseline):
    others = tuple(s for s in seeds if s != baseline)
    if not others:
        raise ValueError('At least one comparison seed is required.')
    return ((baseline,)+others) if baseline is not None else others


def summarize(cfg, size, seeds, baseline_seed=None):
    import matplotlib.pyplot as plt
    for split in ('test', 'ood'):
        records = collect_runs(cfg, size, _requested_seeds(seeds, baseline_seed), split)
        comparisons = records[1:] if baseline_seed is not None else records
        folder = report_dir(cfg)/'seed_variability_study'/f'train{size}_per_family'/split
        if baseline_seed is not None:
            folder = folder/f'baseline_seed{baseline_seed}'
        rows = [{'seed': r['seed'], 'mean_case_relative_l2': r['summary']['mean_case_relative_l2'],
                 'mean_case_rmse_K': r['summary']['mean_case_rmse_K'],
                 'max_temperature_error_K': r['summary']['mean_max_temperature_error_K']} for r in records]
        write_rows(folder/'seeds.csv', rows)
        result = {'size_per_family': size, 'total_training_cases': 2*size, 'split': split,
                  'comparison_seeds': [r['seed'] for r in comparisons], 'baseline_seed': baseline_seed,
                  'baseline_excluded_from_mean_and_sd': baseline_seed is not None}
        for key in ('mean_case_relative_l2', 'mean_case_rmse_K', 'mean_max_temperature_error_K'):
            values = [r['summary'][key] for r in comparisons]
            result[key] = {'mean': float(np.mean(values)), 'sample_sd': float(np.std(values, ddof=1)) if len(values)>1 else None}
        (folder/'seed_summary.json').write_text(json.dumps(result, indent=2)+'\n')
        fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout='constrained')
        for r in records:
            history = np.atleast_1d(np.genfromtxt(Path(r['cfg'].log_outdir)/'loss_history.csv', delimiter=',', names=True))
            axes[0].semilogy(history['epoch'], history['val_point_weighted_mse'], label=str(r['seed']))
        axes[0].set(xlabel='Epoch', ylabel='Validation masked normalized MSE')
        axes[0].legend(title='Seed')
        axes[1].plot([str(r['seed']) for r in records], [r['summary']['mean_case_rmse_K'] for r in records], 'o')
        axes[1].set(xlabel='Seed', ylabel=f'{split.upper()} mean-case RMSE [K]')
        save_figure(cfg, fig, folder/'seed_variability')
        plt.close(fig)
        family_rows = []
        for family in ('circle', 'rectangle'):
            values = [r['summary']['by_family'][family]['mean_case_rmse_K'] for r in comparisons]
            family_rows.append({'family': family, 'comparison_mean_rmse_K': float(np.mean(values)),
                                'comparison_sd_K': float(np.std(values, ddof=1)) if len(values)>1 else 0.,
                                'baseline_rmse_K': records[0]['summary']['by_family'][family]['mean_case_rmse_K'] if baseline_seed is not None else None})
        write_rows(folder/'errors_by_family.csv', family_rows)


def scaling_report(cfg, sizes, seeds, baseline_seed=None):
    import matplotlib.pyplot as plt
    for split in ('test', 'ood'):
        folder = report_dir(cfg)/'dataset_size_study'/split
        if baseline_seed is not None:
            folder = folder/f'baseline_seed{baseline_seed}'
        rows, curves = [], []
        for size in sizes:
            records = collect_runs(cfg, size, _requested_seeds(seeds, baseline_seed), split)
            for r in records:
                rows.append({'train_size_per_family': size, 'total_training_cases': 2*size,
                             'seed': r['seed'], 'relative_l2': r['summary']['mean_case_relative_l2'],
                             'rmse_K': r['summary']['mean_case_rmse_K']})
            curves.append((records, records[1:] if baseline_seed is not None else records))
        write_rows(folder/'scaling.csv', rows)
        fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout='constrained')
        fits = {}
        for ax, metric, label in zip(axes, ('mean_case_relative_l2', 'mean_case_rmse_K'), ('Mean-case relative L2 (Kelvin)', 'Mean-case RMSE [K]')):
            means = np.array([np.mean([r['summary'][metric] for r in comp]) for _, comp in curves])
            sd = [np.std([r['summary'][metric] for r in comp], ddof=1) if len(comp)>1 else 0 for _, comp in curves]
            ax.errorbar(sizes, means, yerr=sd, fmt='o-', capsize=4, label='Comparison-seed mean ± SD')
            if baseline_seed is not None:
                ax.plot(sizes, [r[0]['summary'][metric] for r, _ in curves], '*-', label=f'Baseline seed {baseline_seed}')
            if len(sizes)>1 and np.all(means > 0):
                slope, intercept = np.polyfit(np.log(sizes), np.log(means), 1)
                fits[metric] = {'alpha': float(-slope), 'C': float(np.exp(intercept))}
                ax.plot(sizes, np.exp(intercept)*np.array(sizes)**slope, '--', label=f'Fit α={-slope:.3f}')
            ax.set(xscale='log', yscale='log', xlabel='Training cases per family', ylabel=label, title=split.upper())
            ax.legend(fontsize=8)
        save_figure(cfg, fig, folder/'scaling')
        plt.close(fig)
        (folder/'scaling_rates.json').write_text(json.dumps({'rates': fits, 'baseline_excluded_from_statistics': baseline_seed is not None}, indent=2)+'\n')


def activation_report(cfg, phase='all', seed=123):
    from src.training.tuning import selection, cells, cell_settings
    runs = []
    for activation in cfg.tuning_activations:
        stage = grid_stage(activation)
        winner = selection(cfg, stage)
        runs.append((activation, cell_settings(cfg, stage, cells(cfg, stage)[winner['cell']], seed)))
    if phase in ('all', 'evaluate'):
        from .metrics import evaluate
        for _, run in runs:
            for split in ('test', 'ood'):
                evaluate(run, split=split)
    if phase in ('all', 'figures'):
        import matplotlib.pyplot as plt
        for split in ('test', 'ood'):
            rows = []
            for activation, run in runs:
                summary = json.loads((Path(run.outdir)/f'all_{split}_cases_grid_summary.json').read_text())
                if (summary['checkpoint_sha256'] != file_digest(run.model_path)
                        or summary['dataset_sha256'] != file_digest(cfg.dataset_path)
                        or summary['evaluation_dataset_sha256'] != file_digest(cfg.ood_dataset_path if split == 'ood' else cfg.dataset_path)):
                    raise ValueError('Activation report metrics are stale.')
                for family, values in summary['by_family'].items():
                    rows.append({'activation': activation, 'family': family, 'split': split,
                                 'mean_case_rmse_K': values['mean_case_rmse_K'],
                                 'mean_case_relative_l2': values['mean_case_relative_l2']})
            folder = report_dir(cfg)/'activation_comparison'/split
            write_rows(folder/'activation_metrics.csv', rows)
            fig, ax = plt.subplots(figsize=(8, 4), layout='constrained')
            x = np.arange(len(runs))
            for i, family in enumerate(('circle', 'rectangle')):
                ax.bar(x+(i-.5)*.35, [r['mean_case_rmse_K'] for r in rows if r['family'] == family], width=.35, label=family)
            ax.set(xticks=x, xticklabels=[ACTIVATION_LABELS[a] for a, _ in runs], ylabel=f'{split.upper()} mean-case RMSE [K]')
            ax.legend()
            save_figure(cfg, fig, folder/'activation_comparison')
            plt.close(fig)


def operating_report(cfg):
    import matplotlib.pyplot as plt
    for split in ('test', 'ood'):
        rows = read_rows(Path(cfg.outdir)/f'all_{split}_cases_grid_metrics.csv')
        fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout='constrained')
        for family in ('circle', 'rectangle'):
            group = [r for r in rows if r['family'] == family]
            for ax, key, scale, label in zip(axes, ('mass_flow_per_hole_kg_s', 'heat_flux_W_m2'), (1., 1e-6), ('Mass flow per hole [kg/s]', 'Surface heat flux [MW/m²]')):
                ax.scatter([float(r[key])*scale for r in group], [float(r['rmse_K']) for r in group], label=family)
                ax.set(xlabel=label, ylabel='Case RMSE [K]')
                ax.legend()
        save_figure(cfg, fig, Path(cfg.outdir)/f'{split}_operating_errors')
        plt.close(fig)

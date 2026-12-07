"""First-wall study: generate -> tune -> select -> scale -> ID/OOD reports."""
import argparse
from dataclasses import asdict, fields, replace
import json
import os
from pathlib import Path
import subprocess
import sys
from src.config import Settings
from src.activation_spec import ACTIVATIONS, GRID_ACTIVATIONS

STAGES = ('config', 'generate', 'generate-ood', 'preview', 'mesh-check', 'smoke', 'gpu-info',
          'train', 'tune', 'tune-select', 'report-tuning', 'report-activations', 'train-final',
          'train-scaling', 'evaluate', 'evaluate-ood', 'plot', 'benchmark', 'scaling-report',
          'summarize', 'report-data-predictions', 'report-test-extremes', 'operating-report',
          'compare-reference-flux')


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=STAGES)
    parser.add_argument('--config', type=Path)
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'))
    parser.add_argument('--cpu-threads', type=int)
    parser.add_argument('--run-name')
    parser.add_argument('--train-size', type=int)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--seeds', help='Comma-separated model seeds; overrides the relevant configured seeds')
    parser.add_argument('--epochs', type=int)
    parser.add_argument('--learning-rate', type=float)
    parser.add_argument('--activation', choices=ACTIVATIONS)
    parser.add_argument('--branch-hidden', help='Comma-separated hidden widths')
    parser.add_argument('--trunk-hidden', help='Comma-separated hidden widths')
    parser.add_argument('--latent-dim', type=int)
    parser.add_argument('--batch-size', type=int)
    parser.add_argument('--point-chunk', type=int)
    parser.add_argument('--reference-flux', action='store_true',
                        help='Use the separate reference-flux model and its reports')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--force', action='store_true', help='Regenerate this configuration and its FE caches')
    parser.add_argument('--stage-name', choices=(*GRID_ACTIVATIONS, 'lr'), default='grid')
    parser.add_argument('--cell', type=int)
    parser.add_argument('--split', choices=('val', 'test', 'ood'), default='test')
    parser.add_argument('--case-number', type=int)
    parser.add_argument('--report-phase', choices=('all', 'evaluate', 'figures'), default='all')
    parser.add_argument('--report-seed', type=int, default=123)
    parser.add_argument('--report-sizes', default='50,200',
                        help='One or two per-family sizes for report-test-extremes (default: 50,200)')
    parser.add_argument('--baseline-seed', type=int)
    parser.add_argument('--benchmark-repeats', type=int, default=30)
    parser.add_argument('--benchmark-epochs', type=int, default=3)
    return parser.parse_args()


def number_list(value):
    result = tuple(int(item) for item in value.split(','))
    if not result or len(set(result)) != len(result) or any(v < 0 for v in result):
        raise ValueError('Seeds must be distinct nonnegative integers.')
    return result


def settings_from_arguments(args):
    values = json.loads(args.config.read_text(encoding='utf-8')) if args.config else {}
    unknown = set(values)-{field.name for field in fields(Settings)}
    if unknown:
        raise ValueError(f'Unknown configuration settings: {sorted(unknown)}')
    mapping = {'device': 'device', 'cpu_threads': 'cpu_threads', 'run_name': 'run_name',
               'train_size': 'train_size', 'seed': 'training_seed', 'epochs': 'epochs',
               'learning_rate': 'lr', 'activation': 'deeponet_activation', 'latent_dim': 'latent_dim',
               'batch_size': 'batch_size', 'point_chunk': 'point_chunk', 'case_number': 'test_case_number'}
    for arg, field in mapping.items():
        if getattr(args, arg) is not None:
            values[field] = getattr(args, arg)
    for arg in ('branch_hidden', 'trunk_hidden'):
        if getattr(args, arg):
            values[arg] = tuple(int(v) for v in getattr(args, arg).split(','))
    if args.resume:
        values['resume'] = True
    if args.reference_flux:
        values['reference_flux'] = True
    return Settings(**values)


def smoke(cfg):
    """Separate FE and Torch processes avoid competing native runtimes on Windows."""
    root = Path('verification')/'smoke'
    root.mkdir(parents=True, exist_ok=True)
    name = 'smoke_ref_flux' if cfg.reference_flux else 'smoke'
    small = replace(cfg, data_root=str(root/'data'), results_root=str(root/'outputs'),
                    Nx=24, Ny=16, curved_boundary_segments=32, training_cases_per_family=3,
                    validation_cases_per_family=1, test_cases_per_family=1, ood_cases_per_family=1,
                    train_size=2, tuning_size=1, scaling_sizes=(1, 2), branch_hidden=(8,),
                    trunk_hidden=(8,), latent_dim=4, epochs=2, checkpoint_every=1, run_name=name)
    path = root/('study_ref_flux.json' if cfg.reference_flux else 'study.json')
    small.save(path)
    training = ['train', '--resume'] if Path(small.model_path).exists() else ['train']
    for command in (['generate'], ['generate-ood'], training, ['evaluate'], ['evaluate-ood'], ['plot']):
        subprocess.run([sys.executable, '-u', 'run.py', *command, '--config', str(path)], check=True)
    print(f'Smoke workflow completed: {root.resolve()}', flush=True)


def preview(cfg, split):
    import numpy as np
    import matplotlib.pyplot as plt
    from src.data.dataset import load_bundle
    from src.analysis.metrics import save_figure
    data = load_bundle(cfg, ood=split == 'ood')
    ids = np.arange(len(data['sdf'])) if split == 'ood' else data[split+'_idx']
    index = int(ids[cfg.test_case_number])
    case = json.loads(data['metadata_json'][index])
    field = np.ma.array(data['temp_physical'][index].reshape(cfg.Ny, cfg.Nx),
                        mask=data['mask'][index].reshape(cfg.Ny, cfg.Nx) < .5)
    fig, ax = plt.subplots(layout='constrained')
    plot = ax.imshow(field, origin='lower', extent=(0, cfg.Lx*1000, 0, cfg.Ly*1000), cmap='inferno')
    ax.set(xlabel='x [mm]', ylabel='y [mm]', title=f'{split}: {case["family"]}, {len(case["holes"])} hole(s)')
    fig.colorbar(plot, ax=ax, label='FE temperature [K]')
    save_figure(cfg, fig, cfg.output_root/'reports'/cfg.case_tag/'previews'/f'{split}_{index:06d}')
    plt.close(fig)
    print(json.dumps(case, indent=2))


def mesh_check(cfg):
    import numpy as np
    from src.data.dataset import load_bundle
    from src.fem.solver import solve_case
    from src.analysis.metrics import write_rows
    rows = []
    for ood in (False, True):
        data = load_bundle(cfg, ood=ood)
        for family in ('circle', 'rectangle'):
            ids = np.flatnonzero(data['geometry_family'] == family)
            if not ood:
                ids = np.intersect1d(ids, data['test_idx'])
            case = json.loads(data['metadata_json'][ids[0]])
            coarse = solve_case(cfg, case)
            fine = solve_case(replace(cfg, maxh=cfg.maxh/2), case)
            mask = coarse['mask'] > .5
            error = coarse['temp_physical'][mask]-fine['temp_physical'][mask]
            rows.append({'scope': 'ood' if ood else 'test', 'family': family,
                         'coarse_maxh_m': cfg.maxh, 'fine_maxh_m': cfg.maxh/2,
                         'grid_rmse_K': float(np.sqrt(np.mean(error**2))),
                         'max_temperature_difference_K': float(abs(coarse['temp_physical'].max()-fine['temp_physical'].max())),
                         'coarse_heat_balance_relative': float(coarse['heat_balance_relative'][0]),
                         'fine_heat_balance_relative': float(fine['heat_balance_relative'][0])})
    path = cfg.output_root/'reports'/cfg.case_tag/'mesh_check.csv'
    write_rows(path, rows)
    print(f'Mesh refinement comparison: {path}')


def main():
    args = arguments()
    cfg = settings_from_arguments(args)
    if args.stage == 'config':
        print(json.dumps(asdict(cfg), indent=2))
        return
    if args.stage in ('generate', 'generate-ood'):
        from src.data.generate import generate
        return generate(cfg, ood=args.stage == 'generate-ood', force=args.force)
    if args.stage == 'smoke':
        return smoke(cfg)
    if args.stage == 'preview':
        return preview(cfg, args.split)
    if args.stage == 'mesh-check':
        return mesh_check(cfg)
    if args.stage == 'gpu-info':
        from src.training.runtime import configure_device
        from src.analysis.benchmark import hardware_report
        configure_device(cfg)
        print(json.dumps(hardware_report(), indent=2))
        return
    if args.stage in ('tune', 'tune-select', 'report-tuning'):
        if cfg.reference_flux:
            raise ValueError('Run tuning without --reference-flux. The reference-flux case reuses the selected model settings.')
        from src.training.tuning import run_stage, select_stage, selection
        seeds = number_list(args.seeds) if args.seeds else cfg.tuning_seeds
        if args.stage == 'tune':
            index = args.cell if args.cell is not None else os.environ.get('SLURM_ARRAY_TASK_ID')
            return run_stage(cfg, args.stage_name, seeds, int(index) if index is not None else None)
        if args.stage == 'tune-select':
            return select_stage(cfg, args.stage_name, seeds)
        from src.analysis.report import plot_tuning
        return plot_tuning(cfg, args.stage_name, selection(cfg, args.stage_name))
    if args.stage == 'report-activations':
        if cfg.reference_flux:
            raise ValueError('The activation report uses the original tuning runs. Remove --reference-flux.')
        from src.analysis.report import activation_report
        return activation_report(cfg, args.report_phase, args.report_seed)
    if args.stage == 'train':
        from src.training.trainer import train_model
        if not cfg.run_name:
            raise ValueError('Give direct training a --run-name; use train-scaling for the selected study.')
        return train_model(cfg)
    if args.stage == 'train-final':
        from src.training.tuning import final_settings, run_cell
        from src.analysis.metrics import evaluate
        run = final_settings(cfg, cfg.training_seed, cfg.train_size)
        run_cell(run)
        evaluate(run, 'test')
        return evaluate(run, 'ood')
    if args.stage == 'train-scaling':
        from src.training.scaling_runs import train_scaling_run
        seeds = number_list(args.seeds) if args.seeds else cfg.study_seeds
        sizes = (cfg.train_size,) if cfg.train_size else cfg.scaling_sizes
        if cfg.train_size and not args.seeds:
            seeds = (cfg.training_seed,)
        runs = [(size, seed) for size in sizes for seed in seeds]
        if 'SLURM_ARRAY_TASK_ID' in os.environ:
            index = int(os.environ['SLURM_ARRAY_TASK_ID'])
            if not 0 <= index < len(runs):
                raise ValueError('Array task index exceeds the size/seed combinations.')
            runs = [runs[index]]
        for size, seed in runs:
            train_scaling_run(cfg, size, seed)
        return
    if args.stage in ('evaluate', 'evaluate-ood', 'plot'):
        from src.analysis.metrics import evaluate, plot_loss
        if not cfg.run_name:
            raise ValueError('Evaluation requires the saved model --run-name.')
        if args.stage == 'plot':
            plot_loss(cfg)
            return evaluate(cfg, args.split, selected_only=True, make_plots=True)
        return evaluate(cfg, 'ood' if args.stage == 'evaluate-ood' else args.split)
    if args.stage in ('summarize', 'scaling-report'):
        from src.analysis.report import summarize, scaling_report
        seeds = number_list(args.seeds) if args.seeds else cfg.study_seeds
        if args.stage == 'summarize':
            return summarize(cfg, cfg.train_size or max(cfg.scaling_sizes), seeds, args.baseline_seed)
        return scaling_report(cfg, cfg.scaling_sizes, seeds, args.baseline_seed)
    if args.stage == 'compare-reference-flux':
        from src.analysis.reference_flux import compare_reference_flux
        seeds = number_list(args.seeds) if args.seeds else cfg.study_seeds
        return compare_reference_flux(cfg, cfg.train_size or cfg.tuning_size, seeds)
    if args.stage == 'report-data-predictions':
        from src.analysis.data_predictions import data_prediction_report
        return data_prediction_report(cfg, args.report_seed, args.report_phase)
    if args.stage == 'report-test-extremes':
        from src.analysis.heldout_extremes import report_test_extremes
        sizes = number_list(args.report_sizes)
        seeds = number_list(args.seeds) if args.seeds else cfg.study_seeds
        return report_test_extremes(cfg, sizes, seeds, args.report_phase)
    if args.stage == 'operating-report':
        from src.analysis.report import operating_report
        return operating_report(cfg)
    if args.stage == 'benchmark':
        from src.analysis.benchmark import benchmark_model
        return benchmark_model(cfg, args.benchmark_repeats, args.benchmark_epochs)


if __name__ == '__main__':
    main()

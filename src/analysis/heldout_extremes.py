"""Evaluate test extremes for the validation-selected model at each requested size."""
import json
from pathlib import Path

import numpy as np

from src.config import FAMILIES
from src.data.dataset import load_bundle
from src.data.design import file_digest
from src.fem.geometry import case_boundaries, case_sdf
from .metrics import case_metrics, write_rows
from .report import read_rows, report_dir


def saved_summary(run, split, ids, training_hash, evaluation_hash, checkpoint_hash):
    path = Path(run.outdir) / f'all_{split}_cases_grid_summary.json'
    if not path.is_file():
        raise FileNotFoundError(f'Missing {path}. Run evaluate --run-name {run.run_name} --split {split}.')
    summary = json.loads(path.read_text())
    if (summary['split'] != split or summary['case_ids'] != list(map(int, ids))
            or summary['dataset_sha256'] != training_hash
            or summary['evaluation_dataset_sha256'] != evaluation_hash
            or summary['checkpoint_sha256'] != checkpoint_hash):
        raise ValueError(f'Stale or incomplete {path}. Re-evaluate {run.run_name} with --split {split}.')
    return summary


def select_model(cfg, size, seeds, validation_ids, selected_lr, training_hash):
    from src.training.tuning import check_existing, final_settings

    candidates = []
    for seed in seeds:
        run = final_settings(cfg, seed, size, scaling=True, selected=selected_lr)
        if not check_existing(run, dataset_sha256=training_hash):
            raise FileNotFoundError(
                f'Missing completed run {run.run_name}. Finish that scaling run before comparing these seeds.'
            )
        checkpoint_hash = file_digest(run.model_path)
        summary = saved_summary(run, 'val', validation_ids, training_hash, training_hash, checkpoint_hash)
        score = float(summary['mean_case_relative_l2'])
        if not np.isfinite(score) or score < 0:
            raise ValueError(f'Invalid validation relative L2 for {run.run_name}.')
        candidates.append((score, seed, run, checkpoint_hash))

    _, winner_seed, winner, winner_hash = min(candidates, key=lambda entry: entry[:2])
    rows = [
        {'size_per_family': size, 'seed': seed, 'selected': seed == winner_seed,
         'validation_relative_l2': score, 'run_name': run.run_name,
         'activation': run.deeponet_activation, 'learning_rate': run.lr,
         'checkpoint': run.model_path, 'checkpoint_sha256': digest}
        for score, seed, run, digest in sorted(candidates, key=lambda entry: entry[:2])
    ]
    return winner, winner_hash, rows


def rank_test_cases(run, split, data, ids, training_hash, evaluation_hash, checkpoint_hash):
    saved_summary(run, split, ids, training_hash, evaluation_hash, checkpoint_hash)
    path = Path(run.outdir) / f'all_{split}_cases_grid_metrics.csv'
    rows = read_rows(path)
    scores = {int(row['case_id']): row for row in rows}
    if len(scores) != len(rows) or set(scores) != set(map(int, ids)):
        raise ValueError(f'{path} must contain one metric row for every {split} case.')
    groups = {family: [] for family in FAMILIES}
    for case_id, row in scores.items():
        family = str(data['geometry_family'][case_id])
        score = float(row['relative_l2'])
        if (row['family'] != family or row['geometry_key'] != str(data['geometry_keys'][case_id])
                or not np.isfinite(score) or score < 0):
            raise ValueError(f'Invalid case identity or relative L2 in {path}: case {case_id}.')
        groups[family].append((score, case_id))
    for family, cases in groups.items():
        if not cases:
            raise ValueError(f'No held-out {family} cases for {split}.')
        best = min(cases)
        # If all scores tie, use different cases whenever the split has two or more.
        worst = max(cases)
        for rank, (score, case_id) in (('best', best), ('worst', worst)):
            yield family, rank, case_id, score


def selected_fields(cfg, data, case_id, model, checkpoint, grid_coords, device):
    import torch
    from src.training.runtime import normalize_trunk_coordinates, predict_query_points, predict_tensor

    case_json = str(data['metadata_json'][case_id])
    case = json.loads(case_json)
    boundaries = case_boundaries(cfg, case)
    norm = checkpoint['normalization']
    sdf = torch.as_tensor(data['sdf'][case_id:case_id+1], dtype=torch.float32, device=device)
    operating = torch.as_tensor(data['operating'][case_id:case_id+1], dtype=torch.float32, device=device)
    scale = norm['T_max'] - norm['T_min']

    grid = predict_tensor(model, sdf, grid_coords, norm, cfg.point_chunk, operating=operating)
    fields = {
        'cartesian': {'coords': data['coords'].reshape(cfg.Ny, cfg.Nx, 2),
                      'truth': data['temp_physical'][case_id].reshape(cfg.Ny, cfg.Nx),
                      'prediction': (grid[0] * scale + norm['T_min']).cpu().numpy().reshape(cfg.Ny, cfg.Nx),
                      'mask': data['mask'][case_id].reshape(cfg.Ny, cfg.Nx) > .5}
    }

    mesh_path = Path(data['dataset_file']).parent / str(data['fe_paths'][case_id])
    with np.load(mesh_path, allow_pickle=False) as mesh:
        if json.loads(str(mesh['case_json'][0])) != case:
            raise ValueError(f'FE cache describes a different case: {mesh_path}.')
        points, triangles, truth = mesh['points'], mesh['triangles'], mesh['temperature']
    if (points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all()
            or truth.shape != (len(points),) or triangles.ndim != 2 or triangles.shape[1] != 3
            or triangles.size == 0 or not np.issubdtype(triangles.dtype, np.integer)
            or triangles.min() < 0 or triangles.max() >= len(points)):
        raise ValueError(f'Invalid FE mesh or vertex numbering: {mesh_path}.')

    grid = checkpoint['grid']
    xy = normalize_trunk_coordinates(points, grid['Lx'], grid['Ly'])
    coords = torch.as_tensor(xy, dtype=torch.float32, device=device)
    local_sdf = case_sdf(*points.T, boundaries) / max(grid['Lx'], grid['Ly'])
    local_sdf = torch.as_tensor(local_sdf[None, :], dtype=torch.float32, device=device)
    values = predict_query_points(model, sdf, coords, local_sdf, norm, cfg.point_chunk, operating=operating)
    fields['fe_vertices'] = {'points': points, 'triangles': triangles, 'truth': truth,
                             'prediction': (values[0] * scale + norm['T_min']).cpu().numpy(),
                             'mask': np.ones(truth.shape, dtype=bool)}

    geometry = {'boundary_points': np.concatenate(boundaries),
                'boundary_sizes': [len(points) for points in boundaries], 'case_json': case_json}
    for values in fields.values():
        values.update(geometry)
    return case, fields


def evaluate_extremes(cfg, root, sizes, seeds, dataset_hashes):
    from src.training.runtime import configure_device, load_checkpoint
    from src.training.tuning import selection

    id_data = load_bundle(cfg)
    ood_data = load_bundle(cfg, ood=True)
    if not np.array_equal(id_data['coords'], ood_data['coords']):
        raise ValueError('ID and OOD Cartesian grids differ.')
    training_hash = dataset_hashes['id']
    selected_lr = selection(cfg, 'lr')
    device = configure_device(cfg)
    selection_rows, metrics_rows = [], []
    for size in sizes:
        run, checkpoint_hash, candidates = select_model(
            cfg, size, seeds, id_data['val_idx'], selected_lr, training_hash)
        selection_rows.extend(candidates)
        print(f'N={size}: selected {run.run_name} ({run.deeponet_activation}, LR={run.lr:g}) from validation.', flush=True)
        model, checkpoint, coords = load_checkpoint(run, id_data, device)

        splits = (('id', 'test', id_data, id_data['test_idx']),
                  ('ood', 'ood', ood_data, np.arange(len(ood_data['sdf']))))
        for scope, split, data, ids in splits:
            cached_cases = {}
            for family, rank, case_id, score in rank_test_cases(
                    run, split, data, ids, training_hash, dataset_hashes[scope], checkpoint_hash):
                if case_id not in cached_cases:
                    cached_cases[case_id] = selected_fields(run, data, case_id, model, checkpoint, coords, device)
                case, fields = cached_cases[case_id]
                folder = Path(f'N{size:04d}') / scope / family / rank
                for method, values in fields.items():
                    mask = values['mask']
                    metrics = case_metrics(values['truth'][mask], values['prediction'][mask], cfg.T_inf)
                    if method == 'cartesian' and not np.isclose(metrics['relative_l2'], score, rtol=5e-4, atol=2e-6):
                        raise ValueError(f'Recomputed Cartesian score disagrees for {run.run_name}, {scope} case {case_id}.')
                    field_path = folder / f'{method}.npz'
                    path = root / field_path
                    path.parent.mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(path, **values)
                    metrics_rows.append({
                        'size_per_family': size, 'seed': run.training_seed, 'activation': run.deeponet_activation,
                        'learning_rate': run.lr, 'scope': scope, 'family': family, 'rank': rank,
                        'case_id': case_id, 'geometry_key': str(data['geometry_keys'][case_id]),
                        'hole_count': len(case['holes']), 'method': method,
                        'mass_flow_per_hole_kg_s': case['mass_flow_rate'],
                        'heat_flux_MW_m2': case['heat_flux'] / 1e6, 'heat_flux_W_m2': case['heat_flux'],
                        'rank_cartesian_relative_l2_percent': 100 * score,
                        'relative_l2_percent': 100 * metrics['relative_l2'],
                        'temperature_rise_relative_l2_percent': 100 * metrics['temperature_rise_relative_l2'],
                        **{key: metrics[key] for key in ('rmse_K', 'mae_K', 'max_abs_error_K',
                                                        'max_temperature_error_K', 'reference_max_K', 'predicted_max_K')},
                        'fields': field_path.as_posix(), 'fields_sha256': file_digest(path),
                    })
        del model, checkpoint

    write_rows(root/'model_selection.csv', selection_rows)
    write_rows(root/'selected_case_metrics.csv', metrics_rows)
    manifest = {
        'sizes_per_family': list(sizes), 'candidate_seeds': list(seeds), 'dataset_sha256': dataset_hashes,
        'model_selection': 'Lowest mean validation relative L2 in kelvin; seed breaks ties.',
        'case_selection': 'Lowest/highest Cartesian relative L2, separately by size, scope and family.',
        'fe_metric_scope': 'Equal weight per saved FE vertex.',
        'models': [row for row in selection_rows if row['selected']], 'cases': metrics_rows,
    }
    temporary = root/'manifest.tmp'
    temporary.write_text(json.dumps(manifest, indent=2)+'\n')
    temporary.replace(root/'manifest.json')


def report_test_extremes(cfg, sizes=(50, 200), seeds=None, phase='all'):
    sizes = tuple(sorted(sizes))
    if not 1 <= len(sizes) <= 2 or len(set(sizes)) != len(sizes) or any(size not in cfg.scaling_sizes for size in sizes):
        raise ValueError('Choose one or two distinct --report-sizes from scaling_sizes.')
    seeds = tuple(sorted(cfg.study_seeds if seeds is None else seeds))
    root = report_dir(cfg)/'test_extremes'/('_'.join(f'N{size:04d}' for size in sizes))
    if phase in ('all', 'evaluate'):
        dataset_hashes = {'id': file_digest(cfg.dataset_path), 'ood': file_digest(cfg.ood_dataset_path)}
        evaluate_extremes(cfg, root, sizes, seeds, dataset_hashes)
    if phase in ('all', 'figures'):
        from .heldout_figures import render_report

        manifest = json.loads((root/'manifest.json').read_text())
        if manifest['sizes_per_family'] != list(sizes) or manifest['candidate_seeds'] != list(seeds):
            raise ValueError('Report sizes or candidate seeds changed. Run the evaluate phase again.')
        render_report(cfg, root, manifest)
    print(f'Test extremes report ({phase}): {root}', flush=True)
    return str(root)

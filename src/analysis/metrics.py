"""Identical physical-temperature metrics for validation, ID and two-hole OOD."""
import csv
import json
from pathlib import Path
import numpy as np


def write_rows(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError('Cannot write an empty metric table.')
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_figure(cfg, figure, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path.with_suffix('.png'), dpi=180, bbox_inches='tight')
    if cfg.save_pdf_figures:
        figure.savefig(path.with_suffix('.pdf'), bbox_inches='tight')


def case_metrics(truth, prediction, ambient=300.):
    truth, prediction = np.asarray(truth, float), np.asarray(prediction, float)
    if truth.size == 0 or not np.isfinite(truth).all() or not np.isfinite(prediction).all():
        raise ValueError('Metrics require finite solid-point temperatures.')
    delta = prediction-truth
    sse = float(np.sum(delta**2))
    variance = float(np.sum((truth-truth.mean())**2))
    return {'relative_l2': float(np.linalg.norm(delta)/max(np.linalg.norm(truth), 1e-12)),
            'temperature_rise_relative_l2': float(np.linalg.norm(delta)/max(np.linalg.norm(truth-ambient), 1e-12)),
            'rmse_K': float(np.sqrt(np.mean(delta**2))), 'mae_K': float(np.mean(abs(delta))),
            'max_abs_error_K': float(abs(delta).max()),
            'max_temperature_error_K': float(abs(prediction.max()-truth.max())),
            'reference_max_K': float(truth.max()), 'predicted_max_K': float(prediction.max()),
            'r2': float(1-sse/variance) if variance > 1e-20 else None,
            'solid_points': int(truth.size), 'sse': sse,
            'truth_sum': float(truth.sum()), 'truth_square_sum': float(np.sum(truth**2))}


def aggregate(rows):
    count = sum(r['solid_points'] for r in rows)
    sse = sum(r['sse'] for r in rows)
    variance = sum(r['truth_square_sum'] for r in rows)-sum(r['truth_sum'] for r in rows)**2/count
    return {'cases': len(rows), 'mean_case_relative_l2': float(np.mean([r['relative_l2'] for r in rows])),
            'mean_case_temperature_rise_relative_l2': float(np.mean([r['temperature_rise_relative_l2'] for r in rows])),
            'mean_case_rmse_K': float(np.mean([r['rmse_K'] for r in rows])),
            'mean_max_temperature_error_K': float(np.mean([r['max_temperature_error_K'] for r in rows])),
            'global_point_weighted_rmse_K': float(np.sqrt(sse/count)),
            'global_r2': float(1-sse/variance) if variance > 1e-20 else None}


def evaluate(cfg, split='test', selected_only=False, make_plots=False, selected_ids=None, cache_fields=False):
    import torch
    from src.data.dataset import load_bundle
    from src.data.design import file_digest
    from src.training.runtime import configure_device, load_checkpoint, predict_tensor
    if split not in ('val', 'test', 'ood'):
        raise ValueError('Evaluation split must be val, test or ood.')
    cfg.ensure_directories()
    external = split == 'ood'
    data = load_bundle(cfg, ood=external)
    device = configure_device(cfg)
    model, checkpoint, coords = load_checkpoint(cfg, data, device, external=external)
    norm = checkpoint['normalization']
    ids = np.arange(len(data['sdf'])) if external else data[split+'_idx']
    if selected_ids is not None:
        if not set(selected_ids).issubset(set(map(int, ids))):
            raise ValueError('Selected cases must belong to the requested evaluation split.')
        ids = np.array(selected_ids, dtype=int)
    if selected_only:
        if not 0 <= cfg.test_case_number < len(ids):
            raise ValueError('test_case_number exceeds the held-out split.')
        ids = ids[cfg.test_case_number:cfg.test_case_number+1]
    rows = []
    for first in range(0, len(ids), cfg.batch_size):
        batch = ids[first:first+cfg.batch_size]
        sdf = torch.as_tensor(data['sdf'][batch], device=device)
        operating = torch.as_tensor(data['operating'][batch], device=device)
        scaled = predict_tensor(model, sdf, coords, norm, cfg.point_chunk, operating=operating)
        prediction = (scaled*(norm['T_max']-norm['T_min'])+norm['T_min']).cpu().numpy()
        for case_id, predicted in zip(batch, prediction):
            solid = data['mask'][case_id] > .5
            truth = data['temp_physical'][case_id]
            flows = json.loads(str(data['cooling_json'][case_id]))
            mass_flow, heat_flux = map(float, data['operating'][case_id])
            row = {'case_id': int(case_id), 'geometry_key': str(data['geometry_keys'][case_id]),
                   'family': str(data['geometry_family'][case_id]), 'hole_count': int(data['hole_count'][case_id]),
                   'mass_flow_per_hole_kg_s': mass_flow, 'total_mass_flow_kg_s': mass_flow*len(flows),
                   'heat_flux_W_m2': heat_flux, 'Re_min': min(f['Re'] for f in flows),
                   'Re_max': max(f['Re'] for f in flows), 'h_min_W_m2K': min(f['h_W_m2K'] for f in flows),
                   'h_max_W_m2K': max(f['h_W_m2K'] for f in flows),
                   **case_metrics(truth[solid], predicted[solid], cfg.T_inf)}
            rows.append(row)
            if make_plots or cache_fields:
                folder = Path(cfg.outdir)/'predictions'/split
                folder.mkdir(parents=True, exist_ok=True)
                field_path = folder/f'case_{case_id:06d}.npz'
                np.savez_compressed(field_path, truth=truth, prediction=predicted, mask=solid,
                                    Nx=cfg.Nx, Ny=cfg.Ny, Lx=cfg.Lx, Ly=cfg.Ly,
                                    mass_flow=mass_flow, heat_flux=heat_flux,
                                    metadata_json=data['metadata_json'][case_id],
                                    checkpoint_sha256=file_digest(cfg.model_path))
                if make_plots:
                    from .plots import render_fields
                    render_fields(cfg, field_path)
    partial = selected_only or selected_ids is not None
    stem = f'selected_{split}_cases_grid' if partial else f'all_{split}_cases_grid'
    summary = {**aggregate(rows), 'by_family': {f: aggregate([r for r in rows if r['family'] == f])
               for f in sorted({r['family'] for r in rows})}, 'split': split,
               'dataset_sha256': file_digest(cfg.dataset_path),
               'evaluation_dataset_sha256': file_digest(data['dataset_file']),
               'checkpoint_sha256': file_digest(cfg.model_path), 'architecture': checkpoint['architecture'],
               'case_ids': [r['case_id'] for r in rows], 'test_used_for_selection': False}
    write_rows(Path(cfg.outdir)/(stem+'_metrics.csv'), rows)
    (Path(cfg.outdir)/(stem+'_summary.json')).write_text(json.dumps(summary, indent=2)+'\n')
    print(f'{cfg.run_name}: {split}: {len(rows)} cases, mean RMSE {summary["mean_case_rmse_K"]:.6g} K', flush=True)
    return summary


def plot_loss(cfg):
    import matplotlib.pyplot as plt
    history = np.atleast_1d(np.genfromtxt(Path(cfg.log_outdir)/'loss_history.csv', delimiter=',', names=True))
    fig, ax = plt.subplots(layout='constrained')
    ax.semilogy(history['epoch'], history['train_point_weighted_mse'], label='Training')
    ax.semilogy(history['epoch'], history['val_point_weighted_mse'], label='Validation')
    ax.set(xlabel='Epoch', ylabel='Masked normalized MSE')
    ax.legend()
    save_figure(cfg, fig, Path(cfg.outdir)/'loss_history')
    plt.close(fig)

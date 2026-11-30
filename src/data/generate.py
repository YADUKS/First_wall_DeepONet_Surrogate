"""Joint geometry/flow/flux samples; nested Halton training and independent LHS tests."""
import hashlib
import json
import os
from pathlib import Path
import numpy as np
from src.config import FAMILIES, PROTOCOL
from src.data.design import halton_sequence, latin_hypercube_sampling, file_digest
from src.fem.geometry import hole_boundary, case_boundaries, geometry_key


def coordinates(cfg):
    x, y = np.meshgrid(np.linspace(0, cfg.Lx, cfg.Nx), np.linspace(0, cfg.Ly, cfg.Ny))
    return np.column_stack((x.ravel(), y.ravel())).astype(np.float32)


def _linear(value, lo, hi):
    return float(lo+value*(hi-lo))


def make_case(cfg, family, values, hole_count=1):
    """Place each hole from unit-cube parameters, then check wall and hole gaps."""
    width = 3 if family == 'circle' else 5
    holes = []
    for i in range(hole_count):
        u = values[i*width:(i+1)*width]
        hole = {'family': family, 'cx': 0., 'cy': 0., 'rotation': 0.}
        if family == 'circle':
            hole['diameter'] = _linear(u[0], cfg.D_min, cfg.D_max)
            ux, uy = u[1:3]
        else:
            hole.update(width=_linear(u[0], cfg.W_min, cfg.W_max),
                        height=_linear(u[1], cfg.H_min, cfg.H_max),
                        corner_radius=cfg.corner_radius, rotation=float(2*np.pi*u[2]))
            ux, uy = u[3:5]
        outline = hole_boundary(hole, cfg.curved_boundary_segments)
        low, high = outline.min(axis=0), outline.max(axis=0)
        centre_lo = cfg.minimum_clearance-low
        centre_hi = np.array([cfg.Lx, cfg.Ly])-cfg.minimum_clearance-high
        if (centre_hi < centre_lo).any():
            raise ValueError('Rotated hole cannot fit inside the plate.')
        hole['cx'], hole['cy'] = map(float, centre_lo+np.array([ux, uy])*(centre_hi-centre_lo))
        holes.append(hole)
    case = {'family': family, 'holes': holes,
            'mass_flow_rate': _linear(values[-2], cfg.mass_flow_min, cfg.mass_flow_max),
            'heat_flux': _linear(values[-1], cfg.heat_flux_min, cfg.heat_flux_max)}
    case_boundaries(cfg, case)
    return case


def case_plan(cfg, family, count, role, hole_count=1):
    dimension = hole_count*(3 if family == 'circle' else 5)+2
    offset = {'train': 0, 'val': 1000000, 'test': 2000000, 'ood': 3000000}[role]
    seed = cfg.seed+offset+20000*FAMILIES.index(family)
    reserve = max(100, count*(100 if hole_count == 2 else 10))
    if role == 'train':
        samples = halton_sequence(count+reserve, dimension)
    else:
        samples = np.vstack((latin_hypercube_sampling(count, dimension, seed),
                             latin_hypercube_sampling(reserve, dimension, seed+5000000)))
    for index, row in enumerate(samples):
        try:
            yield index, make_case(cfg, family, row, hole_count)
        except ValueError:
            continue


def _atomic_npz(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp.npz')
    np.savez_compressed(temporary, **arrays)
    temporary.replace(path)


def generate(cfg, *, ood=False, force=False):
    """Only this function imports the FE solver; training never imports NGSolve."""
    from src.fem.solver import solve_case
    path = Path(cfg.ood_dataset_path if ood else cfg.dataset_path)
    source_hash = file_digest(cfg.dataset_path) if ood else ''
    identity = json.dumps({'physics': cfg.physics, 'data_id': cfg.data_id,
                           'scope': 'ood_two_holes' if ood else 'single_hole',
                           'ood_count': cfg.ood_cases_per_family if ood else None,
                           'source_training_sha256': source_hash}, sort_keys=True)
    if path.exists() and not force:
        with np.load(path, allow_pickle=False) as saved:
            if str(saved['generation_identity'][0]) != identity:
                raise ValueError('Existing dataset settings changed. Use a new data_root or --force.')
            if any(not (path.parent/str(p)).is_file() for p in saved['fe_paths']):
                raise FileNotFoundError('A referenced FE cache is missing; regenerate with --force.')
        print(f'Reusing dataset: {path}', flush=True)
        return str(path)
    physics_hash = hashlib.sha256(json.dumps(cfg.physics, sort_keys=True).encode()).hexdigest()[:16]
    cache_root = Path(cfg.data_root)/'case_cache'/physics_hash
    rows, seen = [], set()
    quotas = {'ood': cfg.ood_cases_per_family} if ood else {
        'val': cfg.validation_cases_per_family, 'test': cfg.test_cases_per_family,
        'train': cfg.training_cases_per_family}
    for family in FAMILIES:
        for role, quota in quotas.items():
            accepted = 0
            for candidate_id, case in case_plan(cfg, family, quota, role, 2 if ood else 1):
                key = geometry_key(case)
                if key in seen:
                    continue
                record = json.dumps(case, sort_keys=True)
                case_id = hashlib.sha256(record.encode()).hexdigest()
                cache = cache_root/(case_id+'.npz')
                if not cache.exists() or force:
                    result = solve_case(cfg, case)
                    _atomic_npz(cache, **result, case_json=np.array([record]))
                with np.load(cache, allow_pickle=False) as fields:
                    if str(fields['case_json'][0]) != record:
                        raise ValueError('FE cache identity mismatch.')
                    row = {k: fields[k].copy() for k in ('sdf', 'mask', 'temp_physical')}
                    row.update(cooling_json=str(fields['cooling_json'][0]),
                               heat_balance_relative=float(fields['heat_balance_relative'][0]))
                row.update(metadata_json=record, geometry_keys=key, case_keys=case_id,
                           roles=role, geometry_family=family, candidate_ids=candidate_id,
                           hole_count=len(case['holes']), operating=[case['mass_flow_rate'], case['heat_flux']],
                           fe_paths=Path(os.path.relpath(cache, path.parent)).as_posix())
                rows.append(row)
                seen.add(key)
                accepted += 1
                print(f'{family}/{role}: {accepted}/{quota}', flush=True)
                if accepted == quota:
                    break
            if accepted != quota:
                raise RuntimeError(f'Only {accepted}/{quota} valid {family}/{role} cases; review hole sizes/clearance.')
    arrays = {name: np.asarray([row[name] for row in rows]) for name in rows[0]}
    arrays.update(protocol=np.array([PROTOCOL]), generation_identity=np.array([identity]),
                  physics_json=np.array([json.dumps(cfg.physics, sort_keys=True)]),
                  source_training_sha256=np.array([source_hash]), coords=coordinates(cfg))
    for name in ('Nx', 'Ny', 'Lx', 'Ly', 'T_inf'):
        arrays[name] = np.array([getattr(cfg, name)])
    for role in ('train', 'val', 'test'):
        arrays[role+'_idx'] = np.flatnonzero(arrays['roles'] == role)
    if not ood:
        ids = arrays['train_idx']
        solid = arrays['temp_physical'][ids][arrays['mask'][ids] > .5]
        arrays.update(T_min=np.array([solid.min()], dtype=float), T_max=np.array([solid.max()], dtype=float))
    _atomic_npz(path, **arrays)
    path.with_suffix('.json').write_text(json.dumps({
        'protocol': PROTOCOL, 'physics': cfg.physics, 'counts_per_family': quotas,
        'flow_definition': 'same mass flow in each hole; total = hole_count * mass_flow_rate',
        'sampling': 'Halton train; independent LHS primary and reserve holdouts; reject invalid placement',
        'training_eligible': not ood, 'cases': len(rows), 'dataset_sha256': file_digest(path),
        'max_heat_balance_relative': float(arrays['heat_balance_relative'].max())}, indent=2)+'\n')
    print(f'Saved dataset: {path}', flush=True)
    return str(path)

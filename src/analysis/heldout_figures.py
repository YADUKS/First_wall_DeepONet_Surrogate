"""Original-style contour panels and operating/geometry sampling plots on CPU."""
import json

import matplotlib.pyplot as plt
from matplotlib import patheffects
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from matplotlib.tri import Triangulation
import numpy as np

from src.config import FAMILIES
from src.data.dataset import training_prefix
from src.data.design import file_digest
from .metrics import save_figure, write_rows


BROWN = LinearSegmentedColormap.from_list(
    'cream_brown', ['#fbf6eb', '#f0d8a7', '#dfa563', '#bc6a2e', '#883c1b', '#42150e'])
GROUP_STYLE = {
    'train_small': ('#24609b', 'o'), 'train_added': ('#799bbd', '.'),
    'id': ('#008077', 's'), 'ood': ('#936321', '^'),
}


def quantities(fields):
    truth = np.ma.array(fields['truth'], mask=~fields['mask'])
    prediction = np.ma.array(fields['prediction'], mask=~fields['mask'])
    absolute = abs(prediction - truth)
    return truth, prediction, absolute, 100 * absolute / np.maximum(abs(truth), 1e-12)


def draw_contours(ax, fields, values, bounds, mesh, domain_mm):
    if mesh is None:
        x, y = np.moveaxis(fields['coords'] * 1000, -1, 0)
        coordinates, kwargs = (x, y), {'corner_mask': False}
        filled, lines = ax.contourf, ax.contour
    else:
        coordinates, kwargs = (mesh,), {}
        filled, lines = ax.tricontourf, ax.tricontour
        values = np.asarray(values)
    image = filled(*coordinates, values, levels=np.linspace(*bounds, 61),
                   cmap=BROWN, extend='both', **kwargs)
    low, high = float(values.min()), float(values.max())
    levels = MaxNLocator(nbins=5).tick_values(*bounds)
    levels = levels[(levels > low) & (levels < high)]
    if len(levels) < 2 and high > low:
        levels = MaxNLocator(nbins=5).tick_values(low, high)
        levels = levels[(levels > low) & (levels < high)]
    if len(levels):
        contours = lines(*coordinates, values, levels=levels, colors='black', linewidths=.55, **kwargs)
        positions = []
        for segments in contours.allsegs:
            nonempty = [segment for segment in segments if len(segment) >= 2]
            if nonempty:
                longest = max(nonempty, key=lambda p: np.linalg.norm(np.diff(p, axis=0), axis=1).sum())
                domain = np.asarray(domain_mm)
                interior = np.flatnonzero(((longest > .06*domain) & (longest < .94*domain)).all(axis=1))
                if len(interior):
                    midpoint = interior[np.argmin(abs(interior - len(longest)//2))]
                    positions.append(tuple(longest[midpoint]))
        if positions:
            labels = ax.clabel(contours, manual=positions, fmt=lambda value: f'{value:.4g}',
                               fontsize=8, inline=True)
            for label in labels:
                label.set_path_effects([patheffects.withStroke(linewidth=1.6, foreground='white', alpha=.8)])
    for boundary in np.split(fields['boundary_points'] * 1000, np.cumsum(fields['boundary_sizes'])[:-1]):
        closed = np.vstack((boundary, boundary[0]))
        ax.plot(*closed.T, color='black', linewidth=.9)
    return image


def render_case(cfg, root, row, fields, limits):
    method = 'Cartesian grid' if row['method'] == 'cartesian' else 'Direct FE vertices'
    mesh = None
    if row['method'] == 'fe_vertices':
        mesh = Triangulation(*(fields['points'] * 1000).T, triangles=fields['triangles'])
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.4), layout='constrained')
    prediction = 'Reference-flux DeepONet prediction' if cfg.reference_flux else 'DeepONet prediction'
    titles = ('FE reference temperature', prediction, 'Absolute error', 'Pointwise relative error')
    units = ('Temperature [K]', 'Temperature [K]', 'Error [K]', 'Error [%]')
    domain_mm = (cfg.Lx * 1000, cfg.Ly * 1000)
    for ax, values, bounds, title, unit in zip(axes.flat, quantities(fields), limits, titles, units):
        image = draw_contours(ax, fields, values, bounds, mesh, domain_mm)
        ax.set(title=title, xlabel='x [mm]', ylabel='y [mm]', aspect='equal',
               xlim=(0, domain_mm[0]), ylim=(0, domain_mm[1]))
        ax.tick_params(direction='in', top=True, right=True)
        ticks = MaxNLocator(nbins=6).tick_values(*bounds)
        ticks = ticks[(ticks >= bounds[0]) & (ticks <= bounds[1])]
        fig.colorbar(image, ax=ax, label=unit, shrink=.83, ticks=ticks, format='%.4g')
    family = 'rounded rectangle' if row['family'] == 'rectangle' else 'circle'
    fig.suptitle(
        f'N = {row["size_per_family"]} per family (seed {row["seed"]}, {row["activation"]})  |  '
        f'{row["scope"].upper()} {family}, {row["rank"]} case {row["case_id"]}  |  {method}\n'
        f'Mass flow per hole {row["mass_flow_per_hole_kg_s"]:.5g} kg/s   •   '
        f'Heat flux {row["heat_flux_MW_m2"]:.5g} MW/m²\n'
        f'Relative L₂ {row["relative_l2_percent"]:.3g}%   •   RMSE {row["rmse_K"]:.3g} K   •   '
        f'Peak temperature error {row["max_temperature_error_K"]:.3g} K',
        fontsize=12,
    )
    save_figure(cfg, fig, (root/row['fields']).with_suffix(''))
    plt.close(fig)


def sampling_rows(cfg, sizes):
    """One row per hole, with case-wide operating variables repeated for OOD holes."""
    rows = []
    with np.load(cfg.dataset_path, allow_pickle=False) as data:
        nesting = {'pool_train_idx': data['train_idx'], 'geometry_family': data['geometry_family']}
        smaller = set(training_prefix(nesting, sizes[0]))
        larger = training_prefix(nesting, sizes[-1])
        groups = {'train_small': [i for i in larger if i in smaller],
                  'train_added': [i for i in larger if i not in smaller],
                  'id': data['test_idx']}
        metadata = data['metadata_json']
    with np.load(cfg.ood_dataset_path, allow_pickle=False) as data:
        metadata_ood = data['metadata_json']
    groups['ood'] = range(len(metadata_ood))
    for group, ids in groups.items():
        cases = metadata_ood if group == 'ood' else metadata
        for case_id in ids:
            case = json.loads(str(cases[case_id]))
            for hole_index, hole in enumerate(case['holes'], start=1):
                rows.append({
                    'group': group, 'family': case['family'], 'case_id': int(case_id), 'hole': hole_index,
                    'cx_mm': 1000 * hole['cx'], 'cy_mm': 1000 * hole['cy'],
                    'diameter_mm': 1000 * hole['diameter'] if 'diameter' in hole else None,
                    'width_mm': 1000 * hole['width'] if 'width' in hole else None,
                    'height_mm': 1000 * hole['height'] if 'height' in hole else None,
                    'rotation_deg': float(np.degrees(hole['rotation']) % 360),
                    'mass_flow_per_hole_kg_s': case['mass_flow_rate'],
                    'heat_flux_MW_m2': case['heat_flux'] / 1e6,
                })
    return rows


def scatter_panel(ax, rows, x_key, y_key, highlights, *, operating=False):
    if operating:
        rows = [row for row in rows if row['hole'] == 1]
    for group, (color, marker) in GROUP_STYLE.items():
        points = [row for row in rows if row['group'] == group]
        ax.scatter([r[x_key] for r in points], [r[y_key] for r in points],
                   c=color, marker=marker, s=22, alpha=.64, edgecolors='none')
    labels = []
    for row in rows:
        key = (row['group'], row['case_id'])
        if key not in highlights:
            continue
        entries = highlights[key]
        for index, (marker, color) in enumerate(entries):
            ax.scatter(row[x_key], row[y_key], marker=marker, s=73 + index*38,
                       facecolors='none', edgecolors=color, linewidths=1.35, zorder=5)
        if operating:
            labels.append((row[x_key], row[y_key], f'{key[0].upper()} {key[1]}'))
    if labels:
        mid_x = (min(r[x_key] for r in rows) + max(r[x_key] for r in rows)) / 2
        for index, (x, y, label) in enumerate(sorted(labels)):
            right = x > mid_x
            ax.annotate(label, (x, y), xytext=(-8 if right else 8, 8 if index % 2 else -12),
                        ha='right' if right else 'left', textcoords='offset points',
                        fontsize=8, zorder=6,
                        path_effects=[patheffects.withStroke(linewidth=2, foreground='white')])
    ax.grid(alpha=.2)


def render_sampling(cfg, root, manifest):
    sizes = manifest['sizes_per_family']
    rows = sampling_rows(cfg, sizes)
    write_rows(root/'sampling_points.csv', rows)
    group_labels = {'train_small': f'Training N={sizes[0]}', 'id': 'ID test', 'ood': 'OOD test'}
    if len(sizes) > 1:
        group_labels['train_added'] = f'Added up to N={sizes[-1]}'
    group_handles = [Line2D([], [], color=color, marker=marker, linestyle='none', label=group_labels[group])
                     for group, (color, marker) in GROUP_STYLE.items() if group in group_labels]
    selected_style = {
        (size, rank): (marker, '#132740' if rank == 'best' else '#a32922')
        for size, markers in zip(sizes, (('o', 's'), ('D', '^')))
        for rank, marker in zip(('best', 'worst'), markers)
    }
    selection_handles = [Line2D([], [], color=color, marker=marker, markerfacecolor='none',
                                linestyle='none', label=f'N={size} {rank}')
                         for (size, rank), (marker, color) in selected_style.items()]
    for family in FAMILIES:
        highlights = {}
        for row in manifest['cases']:
            if row['family'] == family and row['method'] == 'cartesian':
                key = (row['scope'], row['case_id'])
                style = selected_style[(row['size_per_family'], row['rank'])]
                highlights.setdefault(key, []).append(style)
        points = [row for row in rows if row['family'] == family]
        if family == 'circle':
            fig, axes = plt.subplots(1, 3, figsize=(13.8, 5.2))
            panels = [
                ('cx_mm', 'cy_mm', 'Centre x [mm]', 'Centre y [mm]', 'Hole centres'),
                ('diameter_mm', 'mass_flow_per_hole_kg_s', 'Diameter [mm]', 'Mass flow per hole [kg/s]', 'Diameter and flow'),
            ]
        else:
            fig, axes = plt.subplots(2, 2, figsize=(11, 8))
            panels = [
                ('cx_mm', 'cy_mm', 'Centre x [mm]', 'Centre y [mm]', 'Hole centres'),
                ('width_mm', 'height_mm', 'Width [mm]', 'Height [mm]', 'Hole dimensions'),
                ('width_mm', 'rotation_deg', 'Width [mm]', 'Rotation [°]', 'Hole rotation'),
            ]
        panels.append(('mass_flow_per_hole_kg_s', 'heat_flux_MW_m2', 'Mass flow per hole [kg/s]',
                       'Heat flux [MW/m²]', 'Operating conditions'))
        for ax, (x_key, y_key, xlabel, ylabel, title) in zip(axes.flat, panels):
            scatter_panel(ax, points, x_key, y_key, highlights, operating=x_key == 'mass_flow_per_hole_kg_s')
            ax.set(xlabel=xlabel, ylabel=ylabel, title=title)
            if x_key == 'cx_mm':
                ax.set(xlim=(0, cfg.Lx * 1000), ylim=(0, cfg.Ly * 1000), aspect='equal')
            if x_key == 'mass_flow_per_hole_kg_s':
                x_pad = .07 * (cfg.mass_flow_max - cfg.mass_flow_min)
                y_pad = .12 * (cfg.heat_flux_max - cfg.heat_flux_min)
                ax.set(xlim=(cfg.mass_flow_min - x_pad, cfg.mass_flow_max + x_pad),
                       ylim=((cfg.heat_flux_min - y_pad) / 1e6, (cfg.heat_flux_max + y_pad) / 1e6))
        title = 'Circle' if family == 'circle' else 'Rounded rectangle'
        fig.suptitle(f'{title} sampling space', fontsize=15)
        fig.legend(handles=group_handles + selection_handles, ncol=4, loc='lower center',
                   bbox_to_anchor=(.5, .015), frameon=False, fontsize=9)
        fig.tight_layout(rect=(0, .13 if family == 'circle' else .08, 1, .94), h_pad=2.3)
        save_figure(cfg, fig, root/f'sampling_{family}')
        plt.close(fig)


def render_report(cfg, root, manifest):
    if manifest['dataset_sha256'] != {'id': file_digest(cfg.dataset_path), 'ood': file_digest(cfg.ood_dataset_path)}:
        raise ValueError('Reporting datasets changed. Run the evaluate phase again.')
    for model in manifest['models']:
        if file_digest(model['checkpoint']) != model['checkpoint_sha256']:
            raise ValueError('A selected checkpoint changed. Run the evaluate phase again.')

    fields_by_path, scales = {}, {}
    for row in manifest['cases']:
        path = root/row['fields']
        if file_digest(path) != row['fields_sha256']:
            raise ValueError(f'Prediction cache changed: {path}. Run the evaluate phase again.')
        with np.load(path, allow_pickle=False) as saved:
            fields = dict(saved)
        fields_by_path[path] = fields
        truth, _, absolute, relative = quantities(fields)
        low, high, absmax, relmax = scales.get((row['scope'], row['case_id']), (np.inf, -np.inf, 0, 0))
        scales[(row['scope'], row['case_id'])] = (
            min(low, float(truth.min())), max(high, float(truth.max())),
            max(absmax, float(absolute.max())), max(relmax, float(relative.max())),
        )
    for row in manifest['cases']:
        low, high, absmax, relmax = scales[(row['scope'], row['case_id'])]
        temperature = (low, max(low + 1e-6, high))
        limits = (temperature, temperature, (0, max(absmax, 1e-9)), (0, max(relmax, 1e-9)))
        render_case(cfg, root, row, fields_by_path[root/row['fields']], limits)

    render_sampling(cfg, root, manifest)
    (root/'README.md').write_text(
        '# Best and worst held-out predictions\n\n'
        'Checkpoint selection uses validation relative L2 at each size. Test relative L2 ranks the cases '
        'within each ID/OOD geometry family. The same cases appear in both methods. FE metrics weight '
        'each saved vertex equally. The pointwise relative error map uses absolute Kelvin temperatures.\n\n'
        'For a shared case, reference and prediction panels use the same reference-based temperature '
        'limits across methods and sizes. Error limits are shared for that case as well.\n\n'
        'Use model_selection.csv for validation scores and selected_case_metrics.csv for test metrics '
        'and operating conditions. The sampling plots and sampling_points.csv show the selected training '
        'prefixes and the held-out cases. Each OOD case contributes both holes to geometry plots and '
        'one point to operating plots.\n',
        encoding='utf-8',
    )

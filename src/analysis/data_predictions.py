"""Seed-fixed field comparisons: per-size extremes and fixed smallest-size cases."""
from pathlib import Path
import json
import shutil
import numpy as np
from src.data.design import file_digest
from .report import report_dir, collect_runs
from .metrics import evaluate, save_figure, write_rows


def data_prediction_report(cfg, seed=123, phase='all'):
    root = report_dir(cfg)/'data_study_predictions'/f'seed{seed}'
    root.mkdir(parents=True, exist_ok=True)
    manifest_path = root/'manifest.json'
    if phase in ('all', 'evaluate'):
        selections, anchors, sources = [], {}, []
        for size in cfg.scaling_sizes:
            for split in ('test', 'ood'):
                record = collect_runs(cfg, size, (seed,), split)[0]
                run, cases = record['cfg'], record['cases']
                sources.append({'checkpoint': run.model_path, 'sha256': file_digest(run.model_path)})
                selected = []
                for family in ('circle', 'rectangle'):
                    ranked = sorted((r for r in cases if r['family'] == family), key=lambda r: (float(r['relative_l2']), int(r['case_id'])))
                    own = {'best': int(ranked[0]['case_id']), 'worst': int(ranked[-1]['case_id'])}
                    if size == min(cfg.scaling_sizes):
                        anchors[(split, family)] = own
                    for category, choices in (('per_size', own), ('fixed_reference', anchors[(split, family)])):
                        for rank, case_id in choices.items():
                            selected.append({'size_per_family': size, 'split': split, 'family': family,
                                             'category': category, 'rank': rank, 'case_id': case_id})
                evaluate(run, split, selected_ids=sorted({r['case_id'] for r in selected}), cache_fields=True)
                for row in selected:
                    name = f'data/N{size:04d}/{split}/case_{row["case_id"]:06d}.npz'
                    target = root/name
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(Path(run.outdir)/'predictions'/split/target.name, target)
                    selections.append({**row, 'fields': name, 'sha256': file_digest(target)})
        write_rows(root/'selected_cases.csv', selections)
        manifest = {'seed': seed, 'sizes': list(cfg.scaling_sizes), 'reference_size': min(cfg.scaling_sizes),
                    'ranking': 'Cartesian test mean-case relative L2 in Kelvin, separately by family',
                    'sources': sources, 'selections': selections,
                    'training_dataset_sha256': file_digest(cfg.dataset_path),
                    'ood_dataset_sha256': file_digest(cfg.ood_dataset_path)}
        manifest_path.write_text(json.dumps(manifest, indent=2)+'\n')
    if phase in ('all', 'figures'):
        from .plots import render_fields
        import matplotlib.pyplot as plt
        manifest = json.loads(manifest_path.read_text())
        if (manifest['seed'] != seed or manifest['sizes'] != list(cfg.scaling_sizes)
                or manifest['training_dataset_sha256'] != file_digest(cfg.dataset_path)
                or manifest['ood_dataset_sha256'] != file_digest(cfg.ood_dataset_path)):
            raise ValueError('Prediction report settings or datasets changed; evaluate again.')
        for source in manifest['sources']:
            if file_digest(source['checkpoint']) != source['sha256']:
                raise ValueError('Prediction source checkpoint changed; evaluate again.')
        rendered = set()
        for row in manifest['selections']:
            path = root/row['fields']
            if file_digest(path) != row['sha256']:
                raise ValueError('Prediction cache changed; evaluate again.')
            if path not in rendered:
                render_fields(cfg, path)
                rendered.add(path)
        for split in ('test', 'ood'):
            for family in ('circle', 'rectangle'):
                for rank in ('best', 'worst'):
                    rows = [r for r in manifest['selections'] if r['category'] == 'fixed_reference'
                            and r['split'] == split and r['family'] == family and r['rank'] == rank]
                    fields = []
                    for row in rows:
                        with np.load(root/row['fields']) as saved:
                            fields.append(dict(saved))
                    reference = fields[0]
                    if any(not np.array_equal(d['truth'], reference['truth']) or str(d['metadata_json']) != str(reference['metadata_json']) for d in fields):
                        raise ValueError('Fixed-reference comparison changed geometry or operating conditions.')
                    shape = (int(reference['Ny']), int(reference['Nx']))
                    solid = reference['mask'].reshape(shape)
                    low = min(float(reference['truth'][reference['mask']].min()),
                              *(float(d['prediction'][d['mask']].min()) for d in fields))
                    high = max(float(reference['truth'][reference['mask']].max()),
                               *(float(d['prediction'][d['mask']].max()) for d in fields))
                    error_high = max(float(abs(d['prediction']-d['truth'])[d['mask']].max()) for d in fields)
                    fig, axes = plt.subplots(2, len(rows), figsize=(3.2*len(rows), 4.4), squeeze=False, layout='constrained')
                    extent = (0, float(reference['Lx'])*1000, 0, float(reference['Ly'])*1000)
                    for j, (row, d) in enumerate(zip(rows, fields)):
                        for i, values in enumerate((d['prediction'], abs(d['prediction']-d['truth']))):
                            image = axes[i, j].imshow(np.ma.array(values.reshape(shape), mask=~solid), origin='lower', extent=extent,
                                                     vmin=low if i == 0 else 0, vmax=high if i == 0 else max(error_high, 1e-12), cmap='inferno')
                            axes[i, j].set(title=f'N={row["size_per_family"]}: '+('prediction' if i == 0 else 'absolute error'), xlabel='x [mm]', ylabel='y [mm]')
                            fig.colorbar(image, ax=axes[i, j], label='K', shrink=.65)
                    save_figure(cfg, fig, root/'fixed_reference'/split/family/rank)
                    plt.close(fig)
        (root/'README.md').write_text('# Data-study predictions\n\n'
            f'Seed {seed}. The fixed-reference cases come from N={manifest["reference_size"]} per family.\n\n'
            'Each family and ID/OOD group has best/worst cases selected by Cartesian relative L2. '
            'Fixed-reference comparisons hold geometry, mass flow and heat flux unchanged across sizes.\n'
            'Per-size fields, common-scale comparison figures and selected_cases.csv accompany manifest.json.\n')
    return str(root)

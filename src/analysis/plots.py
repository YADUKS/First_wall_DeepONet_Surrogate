"""CPU-only figures from saved fields; no model loading or FE imports."""
from pathlib import Path
import numpy as np
from .metrics import save_figure


def render_fields(cfg, field_path):
    import matplotlib.pyplot as plt
    with np.load(field_path, allow_pickle=False) as fields:
        d = dict(fields)
    shape = (int(d['Ny']), int(d['Nx']))
    solid = d['mask'].reshape(shape)
    truth, prediction = d['truth'].reshape(shape), d['prediction'].reshape(shape)
    x, y = np.linspace(0, float(d['Lx'])*1000, shape[1]), np.linspace(0, float(d['Ly'])*1000, shape[0])
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout='constrained')
    for ax, values, title, label in zip(axes, (truth, prediction, abs(prediction-truth)),
                                      ('FE reference', 'DeepONet prediction', 'Absolute error'),
                                      ('Temperature [K]', 'Temperature [K]', 'Error [K]')):
        kwargs = {'vmin': float(min(truth[solid].min(), prediction[solid].min())),
                  'vmax': float(max(truth[solid].max(), prediction[solid].max()))} if title != 'Absolute error' else {'vmin': 0}
        plot = ax.pcolormesh(x, y, np.ma.array(values, mask=~solid), shading='auto', cmap='inferno', **kwargs)
        ax.set(title=title, xlabel='x [mm]', ylabel='y [mm]', aspect='equal')
        fig.colorbar(plot, ax=ax, label=label, shrink=.75)
    fig.suptitle(f'Mass flow per hole: {float(d["mass_flow"]):.4g} kg/s; heat flux: {float(d["heat_flux"])/1e6:.3g} MW/m²')
    save_figure(cfg, fig, Path(field_path).with_suffix(''))
    plt.close(fig)

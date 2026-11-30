"""The four activation grids share the same architecture and training budget."""
GRID_ACTIVATIONS = {'grid': 'tanh', 'grid_gelu': 'gelu', 'grid_silu': 'silu', 'grid_relu': 'relu'}
ACTIVATIONS = tuple(GRID_ACTIVATIONS.values())
ACTIVATION_LABELS = {'tanh': 'Tanh', 'gelu': 'GELU', 'silu': 'SiLU', 'relu': 'ReLU'}


def grid_stage(activation):
    return next(stage for stage, name in GRID_ACTIVATIONS.items() if name == activation)

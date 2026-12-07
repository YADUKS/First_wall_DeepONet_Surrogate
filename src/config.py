"""One configuration for data generation, training, reporting and Sunbird."""
from dataclasses import dataclass, asdict
import hashlib
import json
from pathlib import Path
import math

PROTOCOL = 'first_wall_surrogate_v1'
FAMILIES = ('circle', 'rectangle')  # rectangle always has rounded corners
DATA_FIELDS = ('Lx', 'Ly', 'Nx', 'Ny', 'maxh', 'order', 'kappa', 'T_inf',
               'helium_rho', 'helium_mu', 'helium_cp', 'helium_k',
               'mass_flow_min', 'mass_flow_max', 'heat_flux_min', 'heat_flux_max',
               'D_min', 'D_max', 'W_min', 'W_max', 'H_min', 'H_max', 'corner_radius',
               'minimum_clearance', 'curved_boundary_segments', 'seed')


@dataclass
class Settings:
    data_root: str = 'data'
    results_root: str = 'outputs'
    study_name: str = 'first_wall'
    run_name: str = ''
    device: str = 'auto'
    cpu_threads: int = 4
    Lx: float = 0.036
    Ly: float = 0.021
    Nx: int = 128
    Ny: int = 96
    maxh: float = 0.0008
    order: int = 2
    kappa: float = 28.3
    T_inf: float = 300.0
    helium_rho: float = 6.6026
    helium_mu: float = 3.13e-5
    helium_cp: float = 5188.8
    helium_k: float = 0.24867
    mass_flow_min: float = 0.01  # kg/s PER HOLE; equal flow in every hole
    mass_flow_max: float = 0.1
    heat_flux_min: float = 0.2e6  # W/m², uniform on the top edge of a case
    heat_flux_max: float = 0.5e6
    D_min: float = 0.008
    D_max: float = 0.014
    W_min: float = 0.008
    W_max: float = 0.014
    H_min: float = 0.006
    H_max: float = 0.012
    corner_radius: float = 0.001
    minimum_clearance: float = 0.0016  # outer walls and between holes
    curved_boundary_segments: int = 96
    seed: int = 42
    training_cases_per_family: int = 800
    validation_cases_per_family: int = 50
    test_cases_per_family: int = 50
    ood_cases_per_family: int = 50
    train_size: int = 0  # per family; zero selects the complete training pool
    tuning_size: int = 200
    scaling_sizes: tuple = (50, 100, 200, 400, 800)
    study_seeds: tuple = (321, 777, 2026, 31415, 27182)
    tuning_seeds: tuple = (123,)
    tuning_activations: tuple = ('tanh', 'gelu', 'silu', 'relu')
    tuning_layers: tuple = (2, 4, 6, 8, 10)
    tuning_neurons: tuple = (10, 20, 40, 80, 160)
    tuning_learning_rates: tuple = (3e-4, 1e-3, 3e-3)
    tuning_epochs: int = 2000
    epochs: int = 5000
    batch_size: int = 8
    lr: float = 1e-3
    latent_dim: int = 128
    branch_hidden: tuple = (256, 256)
    trunk_hidden: tuple = (128, 128)
    deeponet_activation: str = 'tanh'
    operator: str = 'deeponet'
    variant: str = 'custom'
    reference_flux: bool = False
    precision: str = 'fp32'
    point_chunk: int = 2048
    grad_clip: float = 1.0
    checkpoint_every: int = 50
    resume: bool = False
    training_seed: int = 123
    early_stop_patience: int = 800
    scheduler_patience: int = 200
    scheduler_factor: float = 0.5
    save_pdf_figures: bool = True
    test_case_number: int = 0

    def __post_init__(self):
        from src.activation_spec import ACTIVATIONS
        if not isinstance(self.reference_flux, bool):
            raise ValueError('reference_flux must be a boolean.')
        for name in ('Lx', 'Ly', 'maxh', 'kappa', 'T_inf', 'helium_rho', 'helium_mu',
                     'helium_cp', 'helium_k', 'lr', 'corner_radius', 'minimum_clearance'):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f'{name} must be finite and positive.')
        for stem in ('mass_flow', 'heat_flux', 'D', 'W', 'H'):
            lo, hi = getattr(self, stem+'_min'), getattr(self, stem+'_max')
            if not (math.isfinite(lo) and math.isfinite(hi) and 0 < lo < hi):
                raise ValueError(f'{stem} needs finite positive minimum < maximum.')
        if 2*self.corner_radius >= min(self.W_min, self.H_min):
            raise ValueError('Corner radius must be smaller than half the minimum side.')
        for name in ('Nx', 'Ny', 'order', 'cpu_threads', 'training_cases_per_family',
                     'validation_cases_per_family', 'test_cases_per_family', 'ood_cases_per_family',
                     'epochs', 'tuning_epochs', 'batch_size', 'latent_dim', 'point_chunk',
                     'checkpoint_every', 'early_stop_patience', 'scheduler_patience', 'curved_boundary_segments'):
            value = getattr(self, name)
            if isinstance(value, bool) or int(value) != value or value < 1:
                raise ValueError(f'{name} must be a positive integer.')
            setattr(self, name, int(value))
        if min(self.Nx, self.Ny) < 8 or self.curved_boundary_segments < 24:
            raise ValueError('Use a grid of at least 8x8 and at least 24 curved-boundary segments.')
        for name in ('branch_hidden', 'trunk_hidden', 'scaling_sizes', 'tuning_layers', 'tuning_neurons'):
            values = tuple(getattr(self, name))
            if not values or any(isinstance(v, bool) or int(v) != v or v < 1 for v in values):
                raise ValueError(f'{name} must contain positive integers.')
            setattr(self, name, values)
        for name in ('study_seeds', 'tuning_seeds'):
            values = tuple(getattr(self, name))
            if not values or len(set(values)) != len(values) or any(int(v) != v or v < 0 for v in values):
                raise ValueError(f'{name} must contain distinct nonnegative integer seeds.')
            setattr(self, name, values)
        if self.scaling_sizes != tuple(sorted(set(self.scaling_sizes))):
            raise ValueError('scaling_sizes must be increasing and distinct.')
        for name in ('tuning_layers', 'tuning_neurons'):
            if len(set(getattr(self, name))) != len(getattr(self, name)):
                raise ValueError(f'{name} must contain distinct choices.')
        if not self.tuning_learning_rates or any(not math.isfinite(v) or v <= 0 for v in self.tuning_learning_rates):
            raise ValueError('tuning_learning_rates must contain positive finite values.')
        self.tuning_activations = tuple(self.tuning_activations)
        if (not self.tuning_activations or len(set(self.tuning_activations)) != len(self.tuning_activations)
                or any(v not in ACTIVATIONS for v in self.tuning_activations)
                or self.deeponet_activation not in ACTIVATIONS):
            raise ValueError('Choose distinct activations from tanh, gelu, silu and relu.')
        if self.train_size < 0 or self.train_size > self.training_cases_per_family:
            raise ValueError('train_size must lie within the per-family training pool.')
        if not 0 < self.scheduler_factor < 1 or self.precision != 'fp32':
            raise ValueError('Use FP32 and a scheduler factor between zero and one.')
        for name in ('seed', 'training_seed'):
            if isinstance(getattr(self, name), bool) or int(getattr(self, name)) != getattr(self, name) or getattr(self, name) < 0:
                raise ValueError(f'{name} must be a nonnegative integer.')
            setattr(self, name, int(getattr(self, name)))
        if not math.isfinite(self.grad_clip) or self.grad_clip < 0:
            raise ValueError('grad_clip must be finite and nonnegative.')
        for value in (self.study_name, self.run_name):
            if value in ('.', '..') or '/' in value or '\\' in value:
                raise ValueError('Study and run names must be simple directory names.')
        if not self.study_name:
            raise ValueError('study_name must not be empty.')

    @property
    def physics(self):
        return {'protocol': PROTOCOL, **{name: getattr(self, name) for name in DATA_FIELDS},
                'roughness_m': 0.0, 'flow_definition': 'equal_mass_flow_per_hole',
                'correlation': 'smooth_colebrook_darcy_gnielinski_Re_gt_3000'}

    @property
    def data_id(self):
        spec = {**self.physics, 'training_cases_per_family': self.training_cases_per_family,
                'validation_cases_per_family': self.validation_cases_per_family,
                'test_cases_per_family': self.test_cases_per_family,
                'design': 'nested_halton_train_independent_lhs_holdouts_v1'}
        return hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:12]

    @property
    def case_tag(self):
        return f'{self.study_name}_{self.data_id}'

    @property
    def dataset_path(self):
        return str(Path(self.data_root)/f'study_{self.data_id}'/'dataset.npz')

    @property
    def ood_dataset_path(self):
        return str(Path(self.dataset_path).parent/f'ood_two_holes_N{self.ood_cases_per_family:04d}.npz')

    @property
    def output_root(self):
        return Path(self.results_root)

    @property
    def study_dir(self):
        return self.output_root/'study_results'/self.case_tag

    @property
    def outdir(self):
        return str(self.study_dir/self.run_name)

    @property
    def log_outdir(self):
        return str(self.output_root/'logs'/self.case_tag/self.run_name)

    @property
    def checkpoint_outdir(self):
        return str(self.output_root/'checkpoints'/self.case_tag/self.run_name)

    @property
    def model_path(self):
        return str(Path(self.checkpoint_outdir)/'best_model.pt')

    @property
    def training_geometry_counts(self):
        return {family: self.training_cases_per_family for family in FAMILIES}

    def existing_output_path(self, kind, *parts):
        return self.output_root/kind/self.case_tag/Path(*parts)

    def ensure_directories(self):
        for path in (self.outdir, self.log_outdir, self.checkpoint_outdir):
            Path(path).mkdir(parents=True, exist_ok=True)

    def save(self, path):
        Path(path).write_text(json.dumps(asdict(self), indent=2)+'\n', encoding='utf-8')

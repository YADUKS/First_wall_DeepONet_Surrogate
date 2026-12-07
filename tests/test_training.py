"""Input conditioning, chunked gradients and checkpoint resume, without FE imports."""
from dataclasses import replace
from pathlib import Path
import copy
import json
import tempfile
import shutil
import unittest
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from src.config import Settings
from src.activation_spec import ACTIVATIONS, GRID_ACTIVATIONS
from src.models.build import build_model, model_from_checkpoint
from src.training.runtime import (train_epoch, predict_tensor, predict_query_points,
                                  conditioned_branch_input, normalize_trunk_coordinates)
from src.training.trainer import train_model, training_normalization
from src.training.tuning import cells
from src.data.dataset import load_bundle


def smoke_settings():
    return Settings(**json.loads(Path('verification/smoke/study.json').read_text()))


class TrainingTests(unittest.TestCase):
    def test_all_four_activations_and_equal_grid_budgets(self):
        cfg = Settings()
        self.assertEqual(ACTIVATIONS, ('tanh', 'gelu', 'silu', 'relu'))
        for stage, activation in GRID_ACTIVATIONS.items():
            grid = cells(cfg, stage)
            self.assertEqual(len(grid), 25)
            self.assertTrue(all(c['fields']['deeponet_activation'] == activation for c in grid))
            torch.manual_seed(13)
            model = build_model(replace(cfg, branch_hidden=(8,), trunk_hidden=(8,), latent_dim=4,
                                        deeponet_activation=activation), 2, 2)
            norm = {'sdf_mean': 0., 'sdf_std': 1., 'operating_mean': [.05, 3e5], 'operating_std': [.03, 1e5]}
            sdf = torch.ones(2, 4)
            operating = torch.tensor([[.02, 2e5], [.08, 5e5]], dtype=torch.float64)
            result = predict_tensor(model, sdf, torch.rand(4, 2), norm, operating=operating)
            self.assertEqual(result.shape, (2, 4))
            self.assertFalse(torch.equal(result[0], result[1]))
            restored = model_from_checkpoint({'model_kind': 'deeponet', 'architecture': model.architecture})
            restored.load_state_dict(model.state_dict())
            self.assertEqual(model.architecture['branch_in'], 6)

    def test_chunked_gradients_include_operating_inputs(self):
        cfg = Settings(device='cpu', branch_hidden=(5,), trunk_hidden=(5,), latent_dim=4,
                       point_chunk=4, grad_clip=0)
        torch.manual_seed(4)
        full = build_model(cfg, 2, 2)
        chunked = copy.deepcopy(full)
        sdf, mask, temp, operating = torch.rand(2, 4), torch.ones(2, 4), torch.rand(2, 4), torch.rand(2, 2)
        coords = torch.rand(4, 2)
        norm = {'sdf_mean': 0., 'sdf_std': 1., 'operating_mean': [0., 0.], 'operating_std': [1., 1.]}
        loader = DataLoader(TensorDataset(sdf, mask, temp, operating), batch_size=2)
        for model, chunk in ((full, 4), (chunked, 1)):
            train_epoch(model, loader, coords, torch.optim.SGD(model.parameters(), lr=.01), replace(cfg, point_chunk=chunk), norm, torch.device('cpu'))
        for a, b in zip(full.parameters(), chunked.parameters()):
            torch.testing.assert_close(a, b, rtol=1e-6, atol=1e-7)
        self.assertGreater(float(full.branch[0].weight.grad[:, -2:].abs().sum()), 0)
        with self.assertRaisesRegex(ValueError, 'operating'):
            conditioned_branch_input(sdf, None, norm)

    def test_reference_flux_scales_rise_in_both_inference_paths(self):
        base = smoke_settings()
        cfg = replace(base, reference_flux=True)
        self.assertEqual(cfg.dataset_path, base.dataset_path)
        self.assertEqual(cfg.ood_dataset_path, base.ood_dataset_path)
        data = load_bundle(cfg)
        norm = training_normalization(data, cfg)
        model = build_model(cfg, cfg.Ny, cfg.Nx)
        self.assertEqual(model.architecture['branch_in'], cfg.Ny * cfg.Nx + 1)
        with torch.no_grad():
            model.bias.fill_(.4)
        sdf = torch.as_tensor(data['sdf'][[0, 0]])
        coords = torch.as_tensor(normalize_trunk_coordinates(data['coords'], cfg.Lx, cfg.Ly))
        operating = torch.tensor([[.04, 200_000], [.04, 500_000]])
        grid = predict_tensor(model, sdf, coords, norm, chunk=59, operating=operating)
        queries = predict_query_points(model, sdf, coords[::3], sdf[:, ::3], norm, chunk=59, operating=operating)
        torch.testing.assert_close(queries, grid[:, ::3])
        scale = norm['T_max'] - norm['T_min']
        ambient = norm['ambient_scaled']
        self.assertGreater(float(((grid[0] - ambient) * scale).abs().max()), 1.)
        for result in (grid, queries):
            torch.testing.assert_close(result[1] - ambient, 2.5 * (result[0] - ambient))

    def test_frozen_training_only_scales_and_ood_exclusion(self):
        cfg = smoke_settings()
        small, large = load_bundle(replace(cfg, train_size=1)), load_bundle(replace(cfg, train_size=3))
        np.testing.assert_array_equal(small['train_idx'], large['train_idx'][:2])
        for key in ('T_min', 'T_max', 'operating_mean', 'operating_std', 'val_idx', 'test_idx'):
            np.testing.assert_array_equal(small[key], large[key])
        ood = load_bundle(cfg, ood=True)
        self.assertTrue(np.all(ood['hole_count'] == 2))
        self.assertTrue(np.all(large['hole_count'] == 1))
        np.testing.assert_array_equal(ood['operating_mean'], small['operating_mean'])

    def test_resume_matches_continuous_training(self):
        base = smoke_settings()
        with tempfile.TemporaryDirectory() as directory:
            cfg = replace(base, results_root=directory, run_name='continuous', epochs=2)
            train_model(cfg, score_validation=False)
            interrupted = replace(cfg, run_name='resumed', epochs=1)
            train_model(interrupted, score_validation=False)
            train_model(replace(interrupted, epochs=2, resume=True), score_validation=False)
            a = torch.load(Path(cfg.checkpoint_outdir)/'last_checkpoint.pt', weights_only=True)
            b = torch.load(Path(interrupted.checkpoint_outdir)/'last_checkpoint.pt', weights_only=True)
            self.assertEqual(a['history'], b['history'])
            self.assertIn('operating_mean', a['normalization'])
            for key in a['model_state']:
                torch.testing.assert_close(a['model_state'][key], b['model_state'][key], rtol=0, atol=0)

    def test_dataset_rejects_operating_mismatch_and_ood_training(self):
        base = smoke_settings()
        with tempfile.TemporaryDirectory() as directory:
            cfg = replace(base, data_root=directory)
            path = Path(cfg.dataset_path)
            path.parent.mkdir(parents=True)
            shutil.copyfile(base.dataset_path, path)
            with np.load(path) as saved:
                data = dict(saved)
            data['operating'][0, 0] += .01
            np.savez(path, **data)
            with self.assertRaisesRegex(ValueError, 'metadata'):
                load_bundle(cfg)
            shutil.copyfile(base.ood_dataset_path, path)
            with self.assertRaisesRegex(ValueError, 'single-hole'):
                load_bundle(cfg)

    def test_validation_temperatures_do_not_fit_normalization(self):
        base = smoke_settings()
        reference = load_bundle(base)
        with tempfile.TemporaryDirectory() as directory:
            cfg = replace(base, data_root=directory)
            path = Path(cfg.dataset_path)
            path.parent.mkdir(parents=True)
            with np.load(base.dataset_path) as saved:
                data = dict(saved)
            for index in data['val_idx']:
                data['temp_physical'][index][data['mask'][index] > .5] = 99999
            np.savez(path, **data)
            modified = load_bundle(cfg)
            np.testing.assert_array_equal(modified['T_max'], reference['T_max'])
            self.assertGreater(float(modified['temp'][modified['val_idx']].max()), 1)


if __name__ == '__main__':
    unittest.main()

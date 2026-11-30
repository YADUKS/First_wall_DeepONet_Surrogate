"""Synchronized latency and scratch-copy epoch timings; saved weights stay intact."""
import copy
import json
import platform
import time
from pathlib import Path
import numpy as np


def hardware_report():
    import torch
    return {'os': platform.platform(), 'cpu_model': platform.processor(), 'torch_version': str(torch.__version__),
            'cuda_available': torch.cuda.is_available(),
            'gpu': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}


def _measure(function, device, repeats, warmups=1):
    import torch
    def sync():
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
    for _ in range(warmups):
        function()
    times = []
    for _ in range(repeats):
        sync()
        start = time.perf_counter_ns()
        function()
        sync()
        times.append((time.perf_counter_ns()-start)/1e9)
    return {'median_s': float(np.median(times)), 'p05_s': float(np.quantile(times, .05)),
            'p95_s': float(np.quantile(times, .95)), 'samples_s': times}


def benchmark_model(cfg, repeats=30, epoch_repeats=3):
    import torch
    from src.data.dataset import load_bundle, make_loaders
    from src.data.design import file_digest
    from src.training.runtime import configure_device, load_checkpoint, predict_tensor, train_epoch, validate
    if repeats < 1 or epoch_repeats < 1:
        raise ValueError('Benchmark repeat counts must be positive.')
    data = load_bundle(cfg)
    device = configure_device(cfg)
    model, checkpoint, coords = load_checkpoint(cfg, data, device)
    norm = checkpoint['normalization']
    data['train_idx'] = np.array(checkpoint['splits']['train_idx'])
    train, val, _ = make_loaders(data, cfg)
    digest = file_digest(cfg.model_path)
    report = {'hardware': hardware_report(), 'checkpoint_sha256': digest,
              'parameters': sum(p.numel() for p in model.parameters()), 'inference_cases': []}
    scratch = copy.deepcopy(model)
    optimizer = torch.optim.Adam(scratch.parameters(), lr=checkpoint['settings']['lr'])
    report['training_epoch'] = _measure(lambda: train_epoch(scratch, train, coords, optimizer, cfg, norm, device), device, epoch_repeats)
    del scratch, optimizer
    report['validation_pass'] = _measure(lambda: validate(model, val, coords, cfg, norm, device), device, epoch_repeats)
    with torch.inference_mode():
        for index in data['test_idx'][:5]:
            sdf = torch.as_tensor(data['sdf'][index:index+1], device=device)
            operating = torch.as_tensor(data['operating'][index:index+1], device=device)
            timing = _measure(lambda: predict_tensor(model, sdf, coords, norm, cfg.point_chunk, operating=operating), device, repeats, 3)
            report['inference_cases'].append({'case_id': int(index), **timing})
    report['peak_cuda_memory_bytes'] = int(torch.cuda.max_memory_allocated(device)) if device.type == 'cuda' else None
    if file_digest(cfg.model_path) != digest:
        raise RuntimeError('Benchmark changed the checkpoint.')
    folder = Path(cfg.outdir)/'benchmarks'
    folder.mkdir(parents=True, exist_ok=True)
    (folder/'benchmark_summary.json').write_text(json.dumps(report, indent=2)+'\n')
    return report

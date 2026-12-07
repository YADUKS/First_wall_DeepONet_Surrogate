"""Isolate native FE and Torch runtimes; run an actual small study end to end."""
from dataclasses import replace
from pathlib import Path
import json
import os
import subprocess
import sys

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from src.config import Settings

env = dict(os.environ, MPLBACKEND='Agg', OMP_NUM_THREADS='1')


def command(*args):
    subprocess.run([sys.executable, '-u', *args], cwd=root, env=env, check=True)


command('-m', 'unittest', 'tests.test_physics', '-v')
command('run.py', 'smoke', '--device', 'cpu', '--cpu-threads', '1')
command('-m', 'unittest', 'tests.test_training', '-v')
cfg = Settings(**json.loads((root/'verification/smoke/study.json').read_text()))
cfg = replace(cfg, results_root='verification/mini_study', train_size=0,
              tuning_layers=(1,), tuning_neurons=(4,), tuning_epochs=1,
              study_seeds=(321, 777), save_pdf_figures=False)
path = root/'verification/mini_study.json'
cfg.save(path)


def stage(name, *args):
    command('run.py', name, '--config', str(path), *args)


for name in ('grid', 'grid_gelu', 'grid_silu', 'grid_relu', 'lr'):
    stage('tune', '--stage-name', name)
    stage('tune-select', '--stage-name', name)
stage('report-activations', '--report-phase', 'evaluate')
stage('report-activations', '--report-phase', 'figures')
stage('train-scaling', '--seeds', '123,321,777')
stage('scaling-report')
stage('scaling-report', '--baseline-seed', '123')
for size in cfg.scaling_sizes:
    stage('summarize', '--train-size', str(size))
    stage('summarize', '--train-size', str(size), '--baseline-seed', '123')
stage('report-data-predictions', '--report-phase', 'evaluate')
stage('report-data-predictions', '--report-phase', 'figures')
stage('report-test-extremes', '--report-sizes', '1,2', '--report-phase', 'evaluate')
stage('report-test-extremes', '--report-sizes', '1,2', '--report-phase', 'figures')
stage('train-scaling', '--reference-flux', '--train-size', '2', '--seeds', '321,777')
stage('compare-reference-flux', '--train-size', '2')
stage('report-test-extremes', '--reference-flux', '--report-sizes', '2', '--report-phase', 'evaluate')
stage('report-test-extremes', '--reference-flux', '--report-sizes', '2', '--report-phase', 'figures')
run = 'scale_deeponet_N0002_seed321'
stage('plot', '--run-name', run)
stage('plot', '--run-name', run, '--split', 'ood')
stage('operating-report', '--run-name', run)
stage('benchmark', '--run-name', run, '--benchmark-repeats', '3', '--benchmark-epochs', '1')
stage('mesh-check')
print('All physics, conditioning, resume and complete mini-study checks passed.', flush=True)

"""Parameter-space designs: nested Halton training, independent LHS evaluation.

Halton is unscrambled and begins at index 1, as in the reference study. LHS
uses a seeded generator. FE grid sampling remains in src/fem/sampling.py.
"""
import hashlib
import json

import numpy as np

def halton_sequence(n_points, n_dim, start=1):
    """Return a size-independent prefix using successive prime bases."""
    if n_points < 0 or n_dim < 1 or start < 1:
        raise ValueError("Halton requires n_points >= 0, n_dim >= 1, start >= 1.")
    primes = []
    candidate = 2
    while len(primes) < n_dim:
        if all(candidate % prime for prime in primes if prime * prime <= candidate):
            primes.append(candidate)
        candidate += 1
    result = np.zeros((n_points, n_dim), dtype=np.float64)
    for column, base in enumerate(primes):
        indices = np.arange(start, start + n_points, dtype=np.int64)
        factor = 1.0 / base
        while np.any(indices):
            result[:, column] += (indices % base) * factor
            indices //= base
            factor /= base
    return result


def latin_hypercube_sampling(n_samples, n_dim, seed=42):
    if n_samples < 0 or n_dim < 1:
        raise ValueError("LHS requires n_samples >= 0 and n_dim >= 1.")
    rng = np.random.default_rng(int(seed))
    samples = np.empty((n_samples, n_dim), dtype=np.float64)
    for dimension in range(n_dim):
        values = (np.arange(n_samples) + rng.random(n_samples)) / max(n_samples, 1)
        rng.shuffle(values)
        samples[:, dimension] = values
    return samples


def file_digest(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()

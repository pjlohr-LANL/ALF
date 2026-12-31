"""Draw minibatches from reference-gap intervals within a member's final training split.

Only the training loader imports PyTorch. Configuration checks and row allocation use NumPy.
"""

import numpy as np

from alframework.tools.config import finite_float, integer
from alframework.tools.excited_state_schema import gap_edges_eV
from alframework.tools.splits import frame_gaps


def reference_energy_scale(states, properties, setting):
    """The factor ``properties_list`` applied to every state energy, which recovers eV. States share one scale."""
    energy = properties[states[0]['energy_key']]
    scale = float(energy[2]) if len(energy) > 2 else 1.
    if scale <= 0:
        raise ValueError(f"{setting} requires a positive energy scale to recover eV. Received {scale!r}.")
    return scale


def sampling_settings(options, states, properties):
    """Validate the ML setting without loading the training framework or reading labels."""
    if not isinstance(options, dict) or options.get('method') != 'gap_stratified':
        raise ValueError(f"minibatch_sampling requires method 'gap_stratified'. Received {options!r}.")
    unknown = set(options) - {'method', 'pair', 'gap_edges_eV', 'gap_weights'}
    if unknown:
        raise ValueError(f"Unknown minibatch_sampling settings: {sorted(unknown)}.")
    pair = options.get('pair')
    if not isinstance(pair, (list, tuple)) or len(pair) != 2:
        raise ValueError(f"minibatch_sampling.pair must name two ordered states. Received {pair!r}.")
    pair = [integer(i, 'minibatch_sampling.pair', minimum=0, maximum=len(states) - 1) for i in pair]
    if pair[0] >= pair[1]:
        raise ValueError(f"minibatch_sampling.pair must give the lower state first. Received {pair!r}.")
    # The state schema already checks that all energies have the same scale.
    scale = reference_energy_scale(states, properties, 'minibatch_sampling')
    edges = gap_edges_eV(options.get('gap_edges_eV'), 'minibatch_sampling.gap_edges_eV')
    weights = options.get('gap_weights')
    if not isinstance(weights, (list, tuple)) or len(weights) != len(edges) + 1:
        raise ValueError(f"minibatch_sampling.gap_weights needs {len(edges) + 1} weights, one for each interval. "
                         f"Received {weights!r}.")
    weights = [finite_float(w, 'minibatch_sampling.gap_weights', positive=True) for w in weights]
    return dict(method='gap_stratified', pair=pair, gap_edges_eV=edges, gap_weights=weights), scale


def reference_gaps_eV(arrays, states, pair, scale, setting):
    """Absolute gaps for one state pair, from stored energies before conversion to model precision."""
    energies = {i: np.asarray(arrays[states[i]['energy_db_name']]).reshape(-1) for i in pair}
    gaps = frame_gaps(energies, [pair]) / scale
    if not np.isfinite(gaps).all():
        raise ValueError(f"{setting} {pair} has nonfinite reference gaps. Check the training labels.")
    return gaps


def training_bins(arrays, states, settings, scale):
    """Use the stored state energies, including when the loss has no explicit gap target."""
    gaps = reference_gaps_eV(arrays, states, settings['pair'], scale, 'minibatch_sampling.pair')
    return np.searchsorted(settings['gap_edges_eV'], gaps, side='right')


def _shares(size, counts, weights):
    """Allocate the available rows in proportion to weight, capping each share at its bin size."""
    shares = np.zeros(len(counts))
    active = counts > 0
    while size:
        relative = weights[active] / weights[active].max()
        shares[active] = size * relative / relative.sum()
        full = active & (shares >= counts)
        if not full.any():
            break
        shares[full] = counts[full]
        size -= counts[full].sum()
        active[full] = False
    return shares.cumsum()


def gap_batches(bins, weights, batch_size, rng, *, replicas=1):
    """Yield one epoch of row positions. Cycle through each shuffled bin without repeating within a batch.

    Randomly shift the rounding boundaries together so small batches retain the target proportions in
    expectation. Recalculate shares for a short final batch. The epoch length equals the training split
    size, with padding only when distributed ranks would otherwise have different lengths.
    """
    weights = np.asarray(weights, dtype=float)
    counts = np.bincount(bins, minlength=len(weights))
    groups = np.split(np.argsort(bins, kind='stable'), counts.cumsum()[:-1])
    for group in groups:
        rng.shuffle(group)
    starts = np.zeros(len(counts), dtype=int)
    full = _shares(batch_size, counts, weights) if batch_size <= len(bins) else None
    for offset in range(0, len(bins), batch_size):
        size = min(batch_size, len(bins) - offset)
        padded = size + (-size % replicas)
        size = min(padded, len(bins))
        shares = full if size == batch_size else _shares(size, counts, weights)
        ends = np.floor(shares + rng.random()).astype(int)
        ends[-1] = size
        take = np.diff(ends, prepend=0)
        batch = np.concatenate([group.take(np.arange(start, start + n), mode='wrap')
                                for group, start, n in zip(groups, starts, take) if n])
        starts += take
        rng.shuffle(batch)
        # Padding requires a duplicate only when the entire split fits into a single global batch.
        yield batch if padded == size else np.resize(batch, padded)


def training_loader(database, loader, bins, settings, seed):
    """Keep HIPPYNN's dataset and collation. Partition each global batch across Lightning ranks."""
    import torch
    from torch.utils.data import DataLoader, DistributedSampler

    # Lightning preserves a DistributedSampler and calls set_epoch even when it reuses the loader.
    class GapSampler(DistributedSampler):
        def __iter__(self):
            # Single-device HIPPYNN rebuilds the loader and checkpoints the CPU RNG each epoch.
            epoch = self.epoch
            if self.num_replicas == 1:
                epoch = torch.empty((), dtype=torch.int64, device='cpu').random_().item()
            rng = np.random.default_rng([self.seed, epoch])
            width = loader.batch_size * self.num_replicas
            for batch in gap_batches(bins, settings['gap_weights'], width, rng, replicas=self.num_replicas):
                yield from batch[self.rank::self.num_replicas].tolist()

    distributed = torch.distributed.is_available() and torch.distributed.is_initialized()
    sampler = GapSampler(loader.dataset, seed=seed, num_replicas=None if distributed else 1,
                         rank=None if distributed else 0)
    return DataLoader(loader.dataset, batch_size=loader.batch_size, sampler=sampler, collate_fn=loader.collate_fn,
                      pin_memory=loader.pin_memory, num_workers=loader.num_workers, **database.dataloader_kwargs)

"""Ensemble disagreement in the curvature of ground-state energy surfaces.

Use a common set of directions to compare signed Hessian-vector products at a fixed geometry.
Only one member's derivative graph is needed at a time. PyTorch is imported only for scoring.
"""

import math

import numpy as np

from alframework.tools.config import integer
from alframework.tools.probes import gaussian_probes

#: Per-element and per-product-component RMS spreads in eV/Å².
ENSEMBLE_CURVATURE_SIGNALS = ("ensemble_hessian", "ensemble_hvp_rms")
#: Direction family used when a positive probe count enables ensemble scoring.
DEFAULT_HESSIAN_PROBE_METHOD = "orthogonal"
#: Bound the number of running means held on the scoring device for each Cartesian component.
_PROBE_BLOCK = 16


def curvature_settings(options):
    """Validate the ensemble loader's sampling options before loading checkpoints."""
    prefix = "batched_calculator_options."
    count = integer(options.get("hessian_probes", 0), prefix + "hessian_probes", minimum=0)
    method = options.get("hessian_probe_method", DEFAULT_HESSIAN_PROBE_METHOD)
    seed = integer(options.get("hessian_probe_seed", 0), prefix + "hessian_probe_seed", minimum=0, maximum=2**63 - 1)
    if method not in ("gaussian", "orthogonal"):
        raise ValueError(f"{prefix}hessian_probe_method must be 'gaussian' or 'orthogonal', received {method!r}.")
    if not count and (method != DEFAULT_HESSIAN_PROBE_METHOD or seed):
        override = f"hessian_probe_seed={seed!r}" if seed else f"hessian_probe_method={method!r}"
        raise ValueError(f"{prefix}hessian_probes is 0. Set a positive count to use {prefix}{override} "
                         "or omit the probe overrides.")
    if count and options.get("compile_networks"):
        raise ValueError(f"{prefix}compile_networks=True is incompatible with {prefix}hessian_probes={count}. "
                         "Disable compilation or set the probe count to 0.")
    return count, method, seed


def _probe_blocks(counts, probes, method, seed, positions):
    """Generate directions once per atom count, independent of the packing order and the MD random stream.

    A thin QR gives orthogonal directions with norm √(3N). For a complete basis, stream scaled
    Cartesian axes instead. Smaller frames in a mixed batch have zero directions after their last axis.
    """
    import torch

    def draw(k, n, start, dtype):
        # Mix all seed bits and separate blocks. Adding the offset to the seed would reuse another run's probes.
        stream = np.random.SeedSequence([seed, n, start]).generate_state(1)[0]
        return gaussian_probes(k, n, seed=stream, device="cpu", dtype=dtype)

    sizes = set(counts)
    orthogonal = method == "orthogonal"
    frames = {}
    if orthogonal:
        for n in sizes:
            if probes < 3 * n:
                sample = draw(probes, n, 0, torch.float64)
                basis, _ = torch.linalg.qr(sample.flatten(1).T, mode="reduced")
                frames[n] = basis.T.reshape(probes, n, 3) * math.sqrt(3 * n)
    limit = min(probes, 3 * max(sizes)) if orthogonal else probes
    for start in range(0, limit, _PROBE_BLOCK):
        width = min(_PROBE_BLOCK, limit - start)
        directions = {}
        for n in sizes:
            if not orthogonal:
                block = draw(width, n, start, positions.dtype)
            elif n in frames:
                block = frames[n][start:start + width].to(positions.dtype)
            else:
                block = torch.zeros((width, n, 3), dtype=positions.dtype, device="cpu")
                block.flatten(1).diagonal(offset=start).fill_(math.sqrt(3 * n))
            directions[n] = block
        yield torch.cat([directions[n] for n in counts], dim=1).to(positions.device)


def _products(gradient, positions, directions):
    """Differentiate the energy gradient along each probe. Constant and linear terms have zero curvature."""
    import torch

    if not gradient.requires_grad:
        yield from torch.zeros_like(directions)
    else:
        for index, direction in enumerate(directions):
            yield torch.autograd.grad(gradient, positions, direction, retain_graph=index + 1 < len(directions))[0]


def ensemble_curvature(energies, positions, counts, probes, method, seed):
    """Return both curvature signals for each packed frame.

    For each block, ``energies()`` yields independent graphs of the member energies in eV as functions
    of the same packed ``positions`` in Å. A probe has unit covariance, so the expected squared norm of
    the product disagreement equals the squared Frobenius norm of the Hessian disagreement.
    """
    import torch

    counts = tuple(map(int, counts))
    squared = torch.zeros_like(positions)
    finite = torch.ones((), dtype=torch.bool, device=positions.device)
    for directions in _probe_blocks(counts, probes, method, seed, positions):
        means = torch.zeros_like(directions)
        members = 0
        for members, energy in enumerate(energies(), 1):
            gradient = (torch.autograd.grad(energy.sum(), positions, create_graph=True)[0]
                        if energy.requires_grad else torch.zeros_like(positions))
            # A constant or linear term can have a nonfinite value but a zero second derivative.
            finite &= energy.detach().isfinite().all() & gradient.detach().isfinite().all()
            for mean, product in zip(means, _products(gradient, positions, directions), strict=True):
                # Welford's update avoids subtracting two large squared products for nearly identical members.
                delta = product - mean
                mean.add_(delta, alpha=1 / members)
                squared.addcmul_(delta, delta, value=(members - 1) / members)
        if members < 2:
            raise ValueError(f"Ensemble curvature requires at least two members, received {members}.")

    totals = torch.stack([frame.sum() for frame in squared.split(counts)])
    rows = []
    for n, total in zip(counts, totals.masked_fill(~finite, math.nan).tolist(), strict=True):
        if not math.isfinite(total):
            raise FloatingPointError("Nonfinite ensemble curvature. Check the model derivatives and geometry.")
        d = 3 * n
        k = min(probes, d) if method == "orthogonal" else probes
        rms = math.sqrt(total / (members * k * d))
        rows.append({"uncertainty": dict(zip(ENSEMBLE_CURVATURE_SIGNALS, (rms / math.sqrt(d), rms)))})
    return rows

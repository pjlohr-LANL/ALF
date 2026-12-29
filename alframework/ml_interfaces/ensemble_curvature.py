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
#: Ensemble-specific options. NTK loaders share the probe count but use their own directions.
ENSEMBLE_PROBE_OPTIONS = ("hessian_probe_method", "hessian_probe_seed")
#: Probe family for ensemble scoring when the sampler requests a positive count.
DEFAULT_HESSIAN_PROBE_METHOD = "orthogonal"
#: Bound the number of running means held on the scoring device for each Cartesian component.
_PROBE_BLOCK = 16


def _validate_probe_method(method):
    if method not in ("orthogonal", "gaussian"):
        raise ValueError("batched_calculator_options.hessian_probe_method must be 'orthogonal' or 'gaussian', "
                         f"received {method!r}.")


def curvature_settings(options):
    """Validate the ensemble loader's sampling options before loading checkpoints."""
    prefix = "batched_calculator_options."
    count = integer(options.get("hessian_probes", 0), prefix + "hessian_probes", minimum=0)
    seed = integer(options.get("hessian_probe_seed", 0), prefix + "hessian_probe_seed", minimum=0, maximum=2**63 - 1)
    method = options.get("hessian_probe_method", DEFAULT_HESSIAN_PROBE_METHOD)
    _validate_probe_method(method)
    if not count and (seed or method != DEFAULT_HESSIAN_PROBE_METHOD):
        override = f"hessian_probe_seed={seed!r}" if seed else f"hessian_probe_method={method!r}"
        raise ValueError(f"{prefix}hessian_probes is 0. Set a positive count to use {prefix}{override} "
                         "or omit the probe overrides.")
    if count and options.get("compile_networks"):
        raise ValueError(f"{prefix}compile_networks=True is incompatible with {prefix}hessian_probes={count}. "
                         "Disable compilation or set the probe count to 0.")
    return count, seed, method


def _probe_blocks(counts, probes, seed, positions, method=DEFAULT_HESSIAN_PROBE_METHOD):
    """Share directions by atom count, independent of the packing order and the MD random stream.

    A thin QR of Gaussian draws gives mutually orthogonal directions. Scaling them to length √(3N) gives
    E[v vᵀ] = I as for independent Gaussian probes. For a complete orthogonal basis, stream scaled Cartesian
    axes instead. Smaller frames in a mixed batch have zero directions after their last axis.
    """
    import torch

    def draw(k, n, start, dtype):
        # Mix all seed bits and separate blocks without reusing a neighboring seed's directions.
        stream = np.random.SeedSequence([seed, n, start]).generate_state(1)[0]
        return gaussian_probes(k, n, seed=stream, device="cpu", dtype=dtype)

    _validate_probe_method(method)
    sizes = set(counts)
    orthogonal = method == "orthogonal"
    frames = {}
    limit = probes
    if orthogonal:
        limit = min(probes, 3 * max(sizes))
        for n in sizes:
            if probes < 3 * n:
                sample = draw(probes, n, 0, torch.float64)
                basis, _ = torch.linalg.qr(sample.flatten(1).T, mode="reduced")
                frames[n] = basis.T.reshape(probes, n, 3) * math.sqrt(3 * n)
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


def _position_derivative(value, positions, direction=None, **options):
    """A constant energy or a linear energy's gradient can depend on trainable parameters alone."""
    import torch

    if value.requires_grad:
        derivative, = torch.autograd.grad(value, positions, grad_outputs=direction, allow_unused=True, **options)
        if derivative is not None:
            return derivative
    return torch.zeros_like(positions)


def _products(gradient, positions, directions):
    """Differentiate the energy gradient along each probe."""
    for index, direction in enumerate(directions):
        yield _position_derivative(gradient, positions, direction, retain_graph=index + 1 < len(directions))


def ensemble_curvature(energies, positions, counts, probes, seed, method=DEFAULT_HESSIAN_PROBE_METHOD):
    """Return both curvature signals for each packed frame.

    Call this function only with a positive probe count. Loaders skip scoring when the count is zero.
    For each block, ``energies()`` yields independent graphs of the member energies in eV as functions
    of the same packed ``positions`` in Å. The mean of v vᵀ is the identity in expectation for random
    probes and exactly over the complete scaled Cartesian basis. The corresponding mean of ‖A v‖² is
    therefore the squared Frobenius norm of the Hessian disagreement A.
    """
    import torch

    probes = integer(probes, "probes", minimum=1)
    counts = tuple(map(int, counts))
    squared = torch.zeros_like(positions)
    finite = torch.ones((), dtype=torch.bool, device=positions.device)
    for directions in _probe_blocks(counts, probes, seed, positions, method):
        means = torch.zeros_like(directions)
        members = 0
        for members, energy in enumerate(energies(), 1):
            gradient = _position_derivative(energy.sum(), positions, create_graph=True)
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

"""Ensemble disagreement in the curvature of energies, gaps and half-squared gaps.

Use a common set of directions to compare signed Hessian-vector products at a fixed geometry.
Only one member's derivative graph is needed at a time. PyTorch is imported only for scoring.
For biased dynamics, the module also differentiates these scores and the members' force spread.
"""

import math

import numpy as np

from alframework.tools.config import integer
from alframework.tools.excited_state_schema import parse_gap_key
from alframework.tools.probes import gaussian_probes

#: Per-element and per-product-component RMS spreads, suffixed by target for multi-state models.
ENSEMBLE_CURVATURE_SIGNALS = ("ensemble_hessian", "ensemble_hvp_rms")
#: Ensemble-specific options. NTK loaders share the probe count but use their own directions.
ENSEMBLE_PROBE_OPTIONS = ("hessian_probe_method", "hessian_probe_seed", "hessian_targets")
#: Probe family for ensemble scoring when the sampler requests a positive count.
DEFAULT_HESSIAN_PROBE_METHOD = "orthogonal"
#: Bound the number of probe directions held on the scoring device for each Cartesian component.
_PROBE_BLOCK = 16
#: Prefix for half the squared energy gap between two states.
_HALF_SQUARED = "half_squared_"


def curvature_signals(targets=None):
    """Both score names in order for each requested observable."""
    if targets is None:
        return ENSEMBLE_CURVATURE_SIGNALS
    return tuple(f"{key}_{name}" for name in targets for key in ENSEMBLE_CURVATURE_SIGNALS)


def _target_states(name):
    """Parse a canonical state, gap or half-squared gap independently of the loaded model."""
    if name.startswith("E") and name[1:].isdecimal():
        state = int(name[1:])
        return (state,) if name == f"E{state}" else None
    pair = parse_gap_key(name.removeprefix(_HALF_SQUARED))
    return pair if pair is not None and pair[0] < pair[1] else None


def is_curvature_signal(name, *, include_unknown_targets=False):
    """Only ALF score names require an ensemble. Built-in loaders also diagnose misspelled targets."""
    for key in ENSEMBLE_CURVATURE_SIGNALS:
        if name == key:
            return True
        if name.startswith(key + "_"):
            if include_unknown_targets:
                return True
            try:
                return _target_states(name.removeprefix(key + "_")) is not None
            except ValueError:
                return False
    return False


def curvature_targets(names, n_states):
    """Map explicit target names to the states needed to evaluate them, independently of gap labels."""
    setting = "batched_calculator_options.hessian_targets"
    if not isinstance(names, (list, tuple)) or not names:
        raise ValueError(f"{setting} must be a nonempty list when hessian_probes is positive, received {names!r}. "
                         "Choose state energies, gaps or half-squared gaps.")
    targets = {}
    for name in names:
        if not isinstance(name, str):
            raise ValueError(f"{setting} entries must be strings such as 'E1', received {name!r}.")
        if name in targets:
            raise ValueError(f"{setting} repeats {name!r}. Request each target once.")
        try:
            states = _target_states(name)
        except ValueError as exc:
            raise ValueError(f"Invalid {setting} entry {name!r}. {exc}") from exc
        if states is None or states[-1] >= n_states:
            raise ValueError(f"Invalid {setting} entry {name!r}. Use a state from E0 to E{n_states - 1} or "
                             "an increasing pair of those states as in 'dE01' or 'half_squared_dE01'.")
        targets[name] = states
    return targets


def _observables(energy, targets):
    """Form each member's scalar before differentiation to preserve correlations between states."""
    if targets is None:
        yield energy
        return
    for name, states in targets.items():
        if len(states) == 1:
            yield energy[states[0]]
        else:
            lower, upper = states
            gap = energy[upper] - energy[lower]
            yield 0.5 * gap.square() if name.startswith(_HALF_SQUARED) else gap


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


def force_response(energies, positions, slopes):
    """The gradient in ``positions`` of (slopes · F).sum(), for member forces F = -∂E/∂x and fixed ``slopes``.

    ``energies()`` yields the member energies as for :func:`ensemble_curvature`. ``slopes`` is ``[members, atoms, 3]``.
    """
    total = positions.new_zeros(positions.shape)
    for energy, slope in zip(energies(), slopes, strict=True):
        gradient = _position_derivative(energy.sum(), positions, create_graph=True)
        total -= _position_derivative(gradient, positions, slope.to(positions))
    return total


def _component_count(n_atoms, probes, method):
    """The number of product components averaged per member. Complete orthogonal bases stop at 3N axes."""
    size = 3 * n_atoms
    return size * (min(probes, size) if method == "orthogonal" else probes)


def _observable_gradient(value, positions, finite):
    """Update ``finite`` on device since a nonfinite constant or slope can have zero curvature."""
    gradient = _position_derivative(value.sum(), positions, create_graph=True)
    finite &= value.detach().isfinite().all() & gradient.detach().isfinite().all()
    return gradient


def _product_center(gradients, positions, directions):
    """The first member's products and the mean offset from them for one block of directions.

    Subtract the first product before averaging. Otherwise even identical products can differ from their rounded
    mean, and dividing by that spurious spread gives a finite bias force.
    """
    import torch

    members = 0
    offsets = torch.zeros_like(directions)
    for members, gradient in enumerate(gradients, 1):
        products = torch.stack(list(_products(gradient, positions, directions, False)))
        if members == 1:
            reference = products
        else:
            offsets += products - reference
    if members < 2:
        raise ValueError(f"Ensemble curvature requires at least two members, received {members}.")
    return reference, offsets / members, members


def curvature_gradient(energies, positions, counts, probes, seed, method=DEFAULT_HESSIAN_PROBE_METHOD, *, target=None):
    """The ``ensemble_hvp_rms`` score of each frame and its gradient ``[atoms, 3]``, along the same directions.

    For products h_m = H_m v with mean h̄, the score s = sqrt(mean (h_m - h̄)²) has slope (h_m - h̄) / s in h_m,
    divided by the number averaged. For each probe block, find the center, then accumulate the squared deviations and
    their derivatives one member at a time. Only the final normalization needs the score over all probes.
    ``target`` is a ``(name, states)`` item of :func:`curvature_targets`.
    """
    import torch

    probes = integer(probes, "probes", minimum=1)
    counts = tuple(map(int, counts))
    targets = None if target is None else dict([target])
    finite = torch.ones((), dtype=torch.bool, device=positions.device)

    def gradients():
        for energy in energies():
            [value] = _observables(energy, targets)
            yield _observable_gradient(value, positions, finite)

    squared, total = torch.zeros_like(positions), torch.zeros_like(positions)
    for directions in _probe_blocks(counts, probes, seed, positions, method):
        reference, mean, members = _product_center(gradients(), positions, directions)
        for gradient in gradients():
            for i, direction in enumerate(directions):
                product = _position_derivative(gradient, positions, direction, create_graph=True)
                deviation = product.detach() - reference[i] - mean[i]
                squared.addcmul_(deviation, deviation)
                total += _position_derivative(product, positions, deviation, retain_graph=i + 1 < len(directions))
    averaged = squared.new_tensor([members * _component_count(n, probes, method) for n in counts])
    scores = (torch.stack([frame.sum() for frame in squared.split(counts)]) / averaged).sqrt()
    scale = torch.where(scores > 0, 1 / (averaged * scores), 0)
    repeats = torch.as_tensor(counts, device=positions.device)
    total *= scale.repeat_interleave(repeats, output_size=len(positions))[:, None]
    if not (finite & scores.isfinite().all() & total.isfinite().all()):
        raise FloatingPointError("Nonfinite ensemble curvature gradient. Check the model derivatives and geometry.")
    return scores, total


def curvature_signal_gradient(name, energies, positions, counts, settings, targets=None):
    """One of :func:`curvature_signals` for each frame, in eV/Å² (eV²/Å² for a half-squared gap), and its gradient."""
    key = next(key for key in ENSEMBLE_CURVATURE_SIGNALS if name.startswith(key))
    target = None if targets is None else (name[len(key) + 1:], targets[name[len(key) + 1:]])
    scores, gradient = curvature_gradient(energies, positions, counts, *settings, target=target)
    if key == "ensemble_hessian":
        # Per Hessian element: 3N times as many as product components.
        scale = scores.new_tensor([1 / math.sqrt(3 * n) for n in counts])
        scores = scores * scale
        gradient *= scale.repeat_interleave(scores.new_tensor(counts).long(), output_size=len(positions))[:, None]
    return scores, gradient


def _products(gradient, positions, directions, more_targets):
    """Differentiate the energy gradient along each probe."""
    for index, direction in enumerate(directions):
        retain = more_targets or index + 1 < len(directions)
        yield _position_derivative(gradient, positions, direction, retain_graph=retain)


def ensemble_curvature(energies, positions, counts, probes, seed, method=DEFAULT_HESSIAN_PROBE_METHOD, *,
                       targets=None):
    """Return both curvature signals for each requested target and packed frame.

    Call this function only with a positive probe count. Loaders skip scoring when the count is zero.
    For each block, ``energies()`` yields independent graphs of the member energies in eV as functions
    of the same packed ``positions`` in Å. With :func:`curvature_targets`, each member supplies a
    mapping from state index to energies. All targets reuse the forward graph and the same directions.
    The mean of v vᵀ is the identity in expectation for random probes and exactly over the complete
    scaled Cartesian basis. The corresponding mean of ‖A v‖² is therefore the squared Frobenius norm
    of the Hessian disagreement A.
    """
    import torch

    probes = integer(probes, "probes", minimum=1)
    counts = tuple(map(int, counts))
    names = curvature_signals(targets)
    size = len(targets) if targets is not None else 1
    squared = positions.new_zeros((size, *positions.shape))
    finite = torch.ones((), dtype=torch.bool, device=positions.device)
    for directions in _probe_blocks(counts, probes, seed, positions, method):
        means = directions.new_zeros((size, *directions.shape))
        members = 0
        for members, energy in enumerate(energies(), 1):
            for i, value in enumerate(_observables(energy, targets)):
                gradient = _observable_gradient(value, positions, finite)
                products = _products(gradient, positions, directions, more_targets=i + 1 < size)
                for mean, product in zip(means[i], products, strict=True):
                    # Welford's update avoids subtracting two large squared products for nearly identical members.
                    delta = product - mean
                    mean.add_(delta, alpha=1 / members)
                    squared[i].addcmul_(delta, delta, value=(members - 1) / members)
        if members < 2:
            raise ValueError(f"Ensemble curvature requires at least two members, received {members}.")

    totals = torch.stack([frame.sum((1, 2)) for frame in squared.split(counts, dim=1)])
    rows = []
    for n, frame in zip(counts, totals.masked_fill(~finite, math.nan).tolist(), strict=True):
        averaged = members * _component_count(n, probes, method)
        scores = []
        for total in frame:
            if not math.isfinite(total):
                raise FloatingPointError("Nonfinite ensemble curvature. Check the model derivatives and geometry.")
            rms = math.sqrt(total / averaged)
            scores.extend((rms / math.sqrt(3 * n), rms))
        rows.append({"uncertainty": dict(zip(names, scores, strict=True))})
    return rows

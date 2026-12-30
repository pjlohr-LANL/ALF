"""Settings and names of NTK scores, resolved the same way by the coordinator and its workers.

The coordinator checks a sampler's score settings and knows which scores dynamics can follow before any worker loads
the model, so nothing here imports PyTorch. :mod:`alframework.ml_interfaces.ntk.estimator` computes the scores.
"""

from itertools import combinations

import numpy as np

from alframework.tools.config import integer
from alframework.tools.excited_state_schema import gap_key_for_pair


def validate_ground_ntk_scores(options, *, prefix=""):
    """Check the shared ground-state NTK loader options without importing the worker's ML stack."""
    if "force_score" in options and options["force_score"] not in ("projected", "exact", "selected"):
        raise ValueError(f"{prefix}force_score must be 'projected', 'exact', or 'selected'. "
                         f"Received {options['force_score']!r}.")
    if "force_probes" in options:
        integer(options["force_probes"], prefix + "force_probes", minimum=1)
    if "energy_score" in options and type(options["energy_score"]) is not bool:
        raise ValueError(f"{prefix}energy_score must be true or false. Received {options['energy_score']!r}.")


def packed_ntk_reports_rows(n_states, *, energy_only):
    """A one-state energy-only basis supplies adaptive pick rows and omits force scores by default."""
    return n_states == 1 and energy_only


def ntk_force_probe_count(forces, force_probes, *, default_exact, prefix=""):
    """Resolve the same NTK force scores on the coordinator and worker, without loading PyTorch.

    None skips force scores, zero uses exact rows and a positive count estimates RMS with that many probes.
    """
    if forces is not None and not isinstance(forces, (bool, np.bool_)):
        raise ValueError(f"{prefix}forces must be true, false or null. Received {forces!r}.")
    count = integer(force_probes, prefix + "force_probes", minimum=0)
    if forces or (forces is None and default_exact and not count):
        return 0
    return count or None


def ntk_gap_pairs(pairs, n_states, *, prefix=""):
    """Check explicitly requested NTK gap scores against the available states."""
    name = prefix + "gap_pairs"
    if not isinstance(pairs, (list, tuple)) or not pairs:
        raise ValueError(f"{name} must be a nonempty list of lower and upper state pairs. Received {pairs!r}.")
    for pair in pairs:
        if (not isinstance(pair, (list, tuple)) or len(pair) != 2
                or any(isinstance(i, (bool, np.bool_)) or not isinstance(i, (int, np.integer)) for i in pair)
                or not 0 <= pair[0] < pair[1] < n_states):
            raise ValueError(f"Each {name} entry must give two ordered states below {n_states}. Received {pair!r}.")
    if len(set(map(tuple, pairs))) != len(pairs):
        raise ValueError(f"{name} must be distinct. Received {pairs!r}.")
    return pairs


def ntk_signals(state_names, *, forces=(), hessian=False, gap_pairs=None) -> dict[str, tuple[str, tuple[float, ...]]]:
    """The NTK scores dynamics can be biased with, by the names acquisition reads.

    Each maps to the quantity whose posterior standard deviation it is and the coefficient of every state it combines:
    the ``"energy"`` of a state or gap, and of a single state the ``"force_rms"`` and ``"force_max"`` in ``forces``,
    and with ``hessian`` the ``"hessian"`` and ``"hvp_rms"``. A one-state model has no state suffix (``ntk_energy``).
    By default every state pair is available. ASE ensemble members supply only the gaps they report.
    """

    states = range(len(state_names))
    signals = {}
    for index, name in enumerate(state_names):
        suffix = f"_{name}" if len(states) > 1 else ""
        coefficients = tuple(float(state == index) for state in states)
        for kind in ("energy", *forces, *(("hessian", "hvp_rms") if hessian else ())):
            signals[f"ntk_{kind}{suffix}"] = kind, coefficients
    pairs = combinations(states, 2) if gap_pairs is None else gap_pairs
    for lower, upper in pairs:
        signals[f"ntk_{gap_key_for_pair(lower, upper)}"] = "energy", tuple(
            float(state == upper) - float(state == lower) for state in states)
    return signals

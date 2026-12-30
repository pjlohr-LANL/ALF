"""The dynamics biases of ``MLMD_calculator_options``, shared by every engine.

``well_params`` is a spherical well: each atom farther than ``r_start`` from ``origin`` feels a constant inward
force ``force`` (eV/Angstrom), times its mass when ``mass_weighted`` (default), with energy ``force * depth``
(times the mass). For uncertainty-driven dynamics, add ``udd_bias_weight * sigma`` to the energy and its
negative gradient to the forces. Negative weights favor uncertain structures.

``udd_bias_signal`` names sigma as acquisition does. The default, ``"Es"``, is the population standard deviation of
the members' total energies in eV, whose gradient follows from the members' forces.
:mod:`alframework.samplers.engines.bias_signals` has the others and their gradients. The weight times the signal is
an energy in eV. ``udd_bias_eps`` (default ``1e-12``) has the signal's unit. At or below it, only the bias force is
zeroed.

The functions take NumPy arrays or torch tensors and return the same kind, so the ASE calculator, the packed
engines and LAMMPS's ML-IAP ensemble apply the same formulas.
"""

from typing import NamedTuple

from alframework.ml_interfaces.ensemble_curvature import is_curvature_signal
from alframework.ml_interfaces.ensemble_inference import SelectedStateEvaluator, energy_spread
from alframework.samplers.engines.bias_signals import ENSEMBLE_ENERGY, ensemble_spread, evaluator_spreads, spread_names
from alframework.tools.config import finite_float

CALCULATOR_OPTIONS = ('well_params', 'udd_bias_weight', 'udd_bias_eps', 'udd_bias_signal', 'debug_print')
WELL_PARAMS = ('r_start', 'force', 'origin', 'zero_properties', 'mass_weighted')


class UDDSettings(NamedTuple):
    """The bias of uncertainty-driven dynamics: its weight (or None), force threshold and signal."""
    weight: float
    eps: float
    signal: str = ENSEMBLE_ENERGY


def _signal_hint(signal, signals):
    """What usually makes a signal available."""
    if tuple(signals) == (ENSEMBLE_ENERGY,):
        return " For any other uncertainty, set driver.engine to 'ase', 'torchsim' or 'alchemi'."
    if signal == 'gap_std':
        return ' Set gap_uncertainty to choose the pair of states.'
    if is_curvature_signal(signal, include_unknown_targets=True) and any(map(is_curvature_signal, signals)):
        return (' Choose a listed Hessian score or set batched_calculator_options.hessian_targets to include '
                'the requested excited-state target.')
    if signal.startswith(('ensemble_h', 'ntk_hessian', 'ntk_hvp')):
        return (' Hessian scores need mlmd_trajectories_task with a batched_calculator and a positive hessian_probes '
                'count.')
    if signal.startswith('ntk_'):
        return (' NTK scores need mlmd_trajectories_task with a batched_calculator that loads an NTK basis and reports '
                'them.')
    return ''


def udd_settings(weight, eps=1e-12, signal=None, *, n_models=None, signals=None, spreads=None, source='', prefix=''):
    """Check the signed bias, its force threshold and its signal before dynamics.

    ``signals`` lists what ``source`` supplies (None if unknown). For a loaded model, pass its own signals and
    the ``spreads`` of its outputs separately so a name cannot select both.
    """
    if weight is not None:
        weight = finite_float(weight, prefix + 'udd_bias_weight')
    elif signal is not None:
        raise ValueError(f'{prefix}udd_bias_signal={signal!r} needs udd_bias_weight. Set the weight or remove the '
                         'signal.')
    signal = ENSEMBLE_ENERGY if signal is None else signal
    if not isinstance(signal, str) or not signal:
        raise ValueError(f'{prefix}udd_bias_signal must name an uncertainty, such as {ENSEMBLE_ENERGY!r} for the '
                         f'ensemble energy spread. Received {signal!r}.')
    eps = finite_float(eps, prefix + 'udd_bias_eps', minimum=0,
                       unit='in eV' if signal == ENSEMBLE_ENERGY else 'in the unit of udd_bias_signal')
    if weight and signal in (spreads or ()) and signal in (signals or ()):
        raise ValueError(f"{prefix}udd_bias_signal={signal!r} names both an ensemble spread and a model signal. "
                         "Give the model signal a distinct name in bias_signals and acquisition.")
    if weight and n_models is not None and n_models < 2:
        is_spread = signal in spreads if spreads is not None else ensemble_spread(signal, gap_pair=(0, 1)) is not None
        if is_spread:
            raise ValueError(f'{prefix}udd_bias_weight={weight} needs at least two ensemble members to measure their '
                             f'disagreement ({signal!r}). Received {n_models}. Supply an ensemble, disable the bias, or '
                             "name an uncertainty of the model's own in udd_bias_signal.")
    elif spreads is not None and signals is not None:
        signals = (*spreads, *signals)
    if weight and signals is not None and signal not in signals:
        raise ValueError(f'{source} cannot bias dynamics with {prefix}udd_bias_signal={signal!r}. It supports '
                         f'{list(signals)!r}.{_signal_hint(signal, signals)}')
    return UDDSettings(weight, eps, signal)


def energy_bias_states(signal, gap_pair, selected_states):
    """States whose forces supply an energy or gap spread's gradient. Es follows the selected state."""
    spread = ensemble_spread(signal, gap_pair)
    if spread is None or spread.reduce is not None:
        return ()
    return spread.states or selected_states


def configured_udd(options, *, legacy_weight=None, evaluator=None, **checks):
    """Read the bias from MLMD_calculator_options, allowing the UDD task's legacy weight. ``checks`` are the
    remaining arguments of :func:`udd_settings`."""
    if options is None:
        options = {}
    if not isinstance(options, dict):
        raise ValueError(f'MLMD_calculator_options must be a dictionary or null. Received {options!r}.')
    weight = options.get('udd_bias_weight')
    if legacy_weight is not None:
        legacy_weight = finite_float(legacy_weight, 'udd_bias_weight')
        if weight is None:
            weight = legacy_weight
        elif weight != legacy_weight:
            raise ValueError(f'Top-level udd_bias_weight={legacy_weight} conflicts with '
                             f'MLMD_calculator_options.udd_bias_weight={weight!r}. Keep only the nested setting.')
    if evaluator is not None:
        checks.update(n_models=evaluator.n_models, spreads=evaluator_spreads(evaluator),
                      signals=getattr(evaluator, 'bias_signals', ()))
    udd = udd_settings(weight, options.get('udd_bias_eps', 1e-12), options.get('udd_bias_signal'),
                       prefix='MLMD_calculator_options.', **checks)
    if udd.weight and isinstance(evaluator, SelectedStateEvaluator) and udd.signal not in evaluator.bias_signals:
        states = energy_bias_states(udd.signal, evaluator.gap_pair, (evaluator.selected_state,))
        validate = getattr(evaluator.evaluator, 'validate_energy_bias', None)
        if callable(validate) and states:
            validate(udd.signal, states)
    return udd


def check_udd_placement(config, *, allow_legacy=False):
    """The dynamics engine reads the bias from MLMD_calculator_options, even with a batched model loader."""
    loader = config.get('batched_calculator_options')
    for key in ('udd_bias_signal', 'udd_bias_eps', 'udd_bias_weight'):
        if isinstance(loader, dict) and key in loader:
            raise ValueError(f'This sampler does not read batched_calculator_options.{key}={loader[key]!r}. '
                             f'Set MLMD_calculator_options.{key} instead.')
        if key == 'udd_bias_weight' and (allow_legacy or config.get(key) is None):
            continue
        if key in config:
            raise ValueError(f'This sampler does not read top-level {key}={config[key]!r}. '
                             f'Set MLMD_calculator_options.{key} instead.')


def sampler_udd(config, *, allow_legacy=False, **checks):
    """Check bias placement before loading models, then check the ensemble size and signals when known."""
    check_udd_placement(config, allow_legacy=allow_legacy)
    if checks.get('n_models') == 1:
        # Only a state-aware loader can reserve state names. A custom loader declares its outputs on the worker.
        from alframework.samplers.batched_mlmd import _external_loader
        if config.get('model_mode') != 'excited_state' or _external_loader(config.get('batched_calculator')):
            checks['spreads'] = spread_names()
    return configured_udd(config.get('MLMD_calculator_options'), legacy_weight=config.get('udd_bias_weight'), **checks)


def calculator_options(options, engine_name, *, n_models=None, evaluator=None):
    """``MLMD_calculator_options`` checked for an engine: ``well_params`` (a dict or None), ``udd_bias_weight`` (a
    float or None), ``udd_bias_eps`` and ``udd_bias_signal``. Without an evaluator only the ensemble energy spread
    is available. ``debug_print`` is accepted and has no effect."""
    udd = configured_udd(options, n_models=n_models, evaluator=evaluator, signals=(ENSEMBLE_ENERGY,),
                         source=f'The {engine_name} engine')
    options = options or {}
    unknown = set(options) - set(CALCULATOR_OPTIONS)
    if unknown:
        raise ValueError(f'Unknown MLMD_calculator_options for the {engine_name} engine: {sorted(unknown)}.')
    well = options.get('well_params')
    if well is not None:
        unknown = set(well) - set(WELL_PARAMS)
        if unknown:
            raise ValueError(f'Unknown well_params: {sorted(unknown)}.')
    return {'well_params': None if well is None else dict(well), 'udd_bias_weight': udd.weight,
            'udd_bias_eps': udd.eps, 'udd_bias_signal': udd.signal}


def _like(values, data):
    """``data`` as an array of the same kind, dtype and device as ``values``."""
    if hasattr(values, 'new_tensor'):
        return values.new_tensor(data)
    import numpy as np
    return np.asarray(data, dtype=values.dtype)


def well_atom_energies_forces(positions, masses, params):
    """Each atom's well energy (eV) and force (eV/Angstrom) at ``positions`` (n, 3) for ``well_params``."""
    relative = positions - _like(positions, params.get('origin', [0.0, 0.0, 0.0]))
    weights = masses if params.get('mass_weighted', True) else masses * 0 + 1
    distance = ((relative ** 2).sum(1)) ** 0.5
    depth = distance - params['r_start']
    outside = depth > 0
    # The direction at the origin is zero, including when the well radius is zero.
    unit = relative / (distance + (distance == 0))[:, None]
    energies = weights * depth * outside * params['force']
    forces = -(unit * (outside * weights * params['force'])[:, None])
    return energies, forces


def udd_coefficients(member_energies, weight, eps):
    """The uncertainty-driven-dynamics bias of an ensemble, as per-member coefficients.

    Args:
        member_energies: Each member's energy, shape (members, ...), such as one energy per system.
        weight (float): ``udd_bias_weight``.
        eps (float): ``udd_bias_eps``.

    Returns:
        ``(coefficients, energy_bias)``: the bias force (or the bias of any quantity linear in the energy, such as
        pair forces) is ``sum_k coefficients[k] * (F_k - mean F)``, and the energy bias is ``weight * sigma``, with
        ``sigma`` the members' population standard deviation. The coefficients are zero where ``sigma <= eps``.
    """
    count = member_energies.shape[0]
    deviations, spread = energy_spread(member_energies)
    active = spread > eps
    scale = weight * active / (count * (spread + ~active))
    return deviations * scale, weight * spread

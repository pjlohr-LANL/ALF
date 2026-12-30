"""The dynamics biases of ``MLMD_calculator_options``, shared by every engine.

``well_params`` is a spherical well: each atom farther than ``r_start`` from ``origin`` feels a constant inward
force ``force`` (eV/Angstrom), times its mass when ``mass_weighted`` (default), with energy ``force * depth``
(times the mass). For uncertainty-driven dynamics, add ``udd_bias_weight * sigma`` to the energy and its
negative gradient to the forces. Negative weights favor uncertain structures.

``udd_bias_signal`` names sigma as acquisition does. The default, :data:`ENSEMBLE_ENERGY`, is the population
standard deviation of the members' total energies in eV, whose gradient follows from the members' forces. Any other
name is a score the model differentiates itself, such as ``ntk_energy``. The packed engines read it through the
evaluator's ``evaluate_signal`` (see :mod:`alframework.ml_interfaces.ensemble_inference`). The weight times the
signal is an energy in eV. ``udd_bias_eps`` (default ``1e-12``) has the signal's unit. At or below it, only the bias
force is zeroed.

The functions take NumPy arrays or torch tensors and return the same kind, so the ASE calculator, the packed
engines and LAMMPS's ML-IAP ensemble apply the same formulas.
"""

from typing import NamedTuple

from alframework.tools.config import finite_float

CALCULATOR_OPTIONS = ('well_params', 'udd_bias_weight', 'udd_bias_eps', 'udd_bias_signal', 'debug_print')
WELL_PARAMS = ('r_start', 'force', 'origin', 'zero_properties', 'mass_weighted')
#: The spread of the members' total energies, which every engine can bias with.
ENSEMBLE_ENERGY = 'Es'
MODEL_SIGNAL_REMEDY = (f"It supports only {ENSEMBLE_ENERGY!r}, the ensemble energy spread. A signal of the model's own "
                       "needs mlmd_trajectories_task, driver.engine 'torchsim' or 'alchemi', and a batched_calculator "
                       'that provides it, such as an NTK loader.')


class UDDSettings(NamedTuple):
    """The bias of uncertainty-driven dynamics: its weight (or None), force threshold and signal."""
    weight: float
    eps: float
    signal: str = ENSEMBLE_ENERGY


def udd_settings(weight, eps=1e-12, signal=None, *, n_models=None, model_signals=None, source='', prefix=''):
    """Check the signed bias, its force threshold and its signal before dynamics.

    ``model_signals`` lists the other signals that ``source``, the engine or model named in the error, can bias with.
    Leave it at None where they aren't known yet.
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
    if weight and signal == ENSEMBLE_ENERGY and n_models is not None and n_models < 2:
        raise ValueError(f'{prefix}udd_bias_weight={weight} needs at least two ensemble members to measure energy '
                         f'disagreement. Received {n_models}. Supply an ensemble, disable the bias, or name an '
                         "uncertainty of the model's own in udd_bias_signal.")
    if weight and signal != ENSEMBLE_ENERGY and model_signals is not None and signal not in model_signals:
        remedy = f"Its model's own signals are {list(model_signals)!r}." if model_signals else MODEL_SIGNAL_REMEDY
        raise ValueError(f'{source} cannot bias dynamics with {prefix}udd_bias_signal={signal!r}. {remedy}')
    return UDDSettings(weight, eps, signal)


def configured_udd(options, *, legacy_weight=None, **checks):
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
    return udd_settings(weight, options.get('udd_bias_eps', 1e-12), options.get('udd_bias_signal'),
                        prefix='MLMD_calculator_options.', **checks)


def sampler_udd(config, *, allow_legacy=False, **checks):
    """Check weight placement before loading models, then check the ensemble size and signals when known."""
    legacy = config.get('udd_bias_weight')
    if legacy is not None and not allow_legacy:
        raise ValueError(f'This sampler does not read top-level udd_bias_weight={legacy!r}. '
                         'Set MLMD_calculator_options.udd_bias_weight instead.')
    return configured_udd(config.get('MLMD_calculator_options'), legacy_weight=legacy, **checks)


def calculator_options(options, engine_name, *, n_models=None, model_signals=()):
    """``MLMD_calculator_options`` checked for an engine: ``well_params`` (a dict or None), ``udd_bias_weight`` (a
    float or None), ``udd_bias_eps`` and ``udd_bias_signal``. ``model_signals`` lists what the engine's model can
    bias with besides the ensemble energy spread. ``debug_print`` is accepted and has no effect."""
    udd = configured_udd(options, n_models=n_models, model_signals=model_signals,
                         source=f'The {engine_name} engine with this model' if model_signals
                         else f'The {engine_name} engine')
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
    deviations = member_energies - member_energies.mean(0)
    spread = ((deviations ** 2).mean(0)) ** 0.5
    active = spread > eps
    scale = weight * active / (count * (spread + ~active))
    return deviations * scale, weight * spread

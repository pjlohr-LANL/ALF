"""The uncertainties that can drive biased dynamics, and their gradients.

A bias on an uncertainty s needs s and its gradient at every step (``MLMD_calculator_options.udd_bias_signal``).
There are two kinds of signal, both named as acquisition names them:

- *Ensemble spreads* come from the members' predictions, whatever the model: ``Es``, ``Fs``, ``Fsmax`` and ``Fsrms``
  of the propagated state, and with several states ``E1_stdev``, ``F1_stdev_mean``, ``F1_stdev_max``,
  ``F1_stdev_rms``, ``dE01_stdev`` and the configured ``gap_std``. The members' forces give the gradient of an energy
  or gap spread at no cost. For a force spread, the chain rule gives ds/dx = sum_m c_m dF_m/dx with
  c_m = ds/dF_m. Conservative forces have a symmetric dF_m/dx, so each term is the change of member m's forces along
  the one direction c_m. An evaluator can supply the sum exactly through ``force_response``. For any other, a central
  difference takes two more force calculations per member, however many atoms there are.
- *A model's own signals* are the names in its evaluator's ``bias_signals``, which ``evaluate_signal`` differentiates
  (see :mod:`alframework.ml_interfaces.ensemble_inference`): curvature spreads, NTK scores, novelty and any other.

The formulas take NumPy arrays or torch tensors and return the same kind, so the ASE calculator needs no PyTorch.
"""

import re
from typing import NamedTuple

from alframework.ml_interfaces.ensemble_inference import ADJACENT_GAPS, SelectedStateEvaluator
from alframework.tools.excited_state_schema import gap_key_for_pair, parse_gap_key

#: The spread of the propagated state's total energies, the default bias.
ENSEMBLE_ENERGY = 'Es'
#: Largest displacement of an atom, in angstroms, in the central difference of a member's forces. Its error grows
#: with the square of the step, and the noise of single-precision forces with its inverse.
RESPONSE_STEP = 0.003
_FORCE_SPREADS = {'Fs': 'mean', 'Fsmax': 'max', 'Fsrms': 'rms'}
_STATE_SPREAD = re.compile(r'E(0|[1-9]\d*)_stdev|F(0|[1-9]\d*)_stdev_(mean|max|rms)')


class Spread(NamedTuple):
    """A standard deviation over the members: of an energy or gap (``reduce`` is None), or of force components.

    ``states`` is empty for the propagated state. It holds one state, an ordered pair, or ``ADJACENT_GAPS`` for the
    largest spread among adjacent gaps.
    """
    states: tuple = ()
    reduce: str = None


def ensemble_spread(name, gap_pair=None):
    """The :class:`Spread` an acquisition signal names, or None if it isn't one. ``gap_std`` needs ``gap_pair``."""
    if name == ENSEMBLE_ENERGY:
        return Spread()
    if name in _FORCE_SPREADS:
        return Spread(reduce=_FORCE_SPREADS[name])
    if name == 'gap_std':
        return None if gap_pair is None else Spread(gap_pair if gap_pair == ADJACENT_GAPS else tuple(gap_pair))
    if not isinstance(name, str):
        return None
    state = _STATE_SPREAD.fullmatch(name)
    if state:
        energy, force, reduce = state.groups()
        return Spread((int(energy if force is None else force),), reduce)
    try:
        pair = parse_gap_key(name.removesuffix('_stdev')) if name.endswith('_stdev') else None
    except ValueError:
        return None
    return Spread(pair) if pair is not None and pair[0] < pair[1] else None


def spread_names(n_states=0, gap_pair=None):
    """The ensemble spreads of a model with this many resolved states (0 for a ground-state model)."""
    names = [ENSEMBLE_ENERGY, *_FORCE_SPREADS]
    for state in range(n_states):
        names += [f'E{state}_stdev', *(f'F{state}_stdev_{reduce}' for reduce in _FORCE_SPREADS.values())]
    names += [f'{gap_key_for_pair(lower, upper)}_stdev' for upper in range(n_states) for lower in range(upper)]
    return (*names, 'gap_std') if gap_pair is not None else tuple(names)


def evaluator_signals(evaluator):
    """Every signal an evaluator's dynamics can be biased with."""
    own = tuple(getattr(evaluator, 'bias_signals', ()))
    if evaluator.n_models < 2:
        return own
    if isinstance(evaluator, SelectedStateEvaluator):
        return spread_names(evaluator.evaluator.n_states, evaluator.gap_pair) + own
    return spread_names() + own


# -- formulas for NumPy arrays or torch tensors ----------------------------------------------------------------

def _by_system(values, system_idx, n_systems, reduce='sum'):
    """The sum or maximum of nonnegative per-atom ``values`` ``[atoms]`` over each system."""
    if hasattr(values, 'new_zeros'):
        zeros = values.new_zeros(n_systems)
        return (zeros.index_add_(0, system_idx, values) if reduce == 'sum'
                else zeros.scatter_reduce_(0, system_idx, values, reduce='amax'))
    import numpy as np
    result = np.zeros(n_systems, dtype=values.dtype)
    (np.add if reduce == 'sum' else np.maximum).at(result, system_idx, values)
    return result


def _nonzero(values):
    """``values`` with 1 in place of 0, to divide by."""
    return values + (values == 0)


def _deviations(values):
    """Center differences to the first member so agreement is exact even if the unshifted mean would round.

    A rounding error alone can give a full bias force when divided by an equally small spread.
    """
    offsets = values - values[0]
    return offsets - offsets.mean(0)


def energy_spread_gradient(energies, forces, system_idx):
    """The spread of member energies ``[members, systems]`` and its gradient, from forces ``[members, atoms, 3]``."""
    deviations = _deviations(energies)
    spread = (deviations ** 2).mean(0) ** 0.5
    slopes = deviations / (len(energies) * _nonzero(spread))
    # The slopes add up to zero. Subtracting the mean force first avoids a difference of large numbers.
    return spread, -(slopes[:, system_idx, None] * _deviations(forces)).sum(0)


def force_spread_slopes(forces, reduce, system_idx, n_systems):
    """The mean, maximum or RMS over a system's force components of their spread, and its slope in each member force.

    ``forces`` is ``[members, atoms, 3]``. Returns values ``[systems]`` and slopes shaped like ``forces``. A component
    on which the members agree contributes no slope. Tied maxima share it.
    """
    deviations = _deviations(forces)
    variance = (deviations ** 2).mean(0)
    spread = variance ** 0.5
    if reduce == 'max':
        largest = spread.max(-1)
        values = _by_system(getattr(largest, 'values', largest), system_idx, n_systems, 'max')
        chosen = (spread == values[system_idx, None]) * (spread * 0 + 1)
        ties = _by_system(chosen.sum(-1), system_idx, n_systems)
        weights = chosen / (_nonzero(spread) * ties[system_idx, None])
    else:
        components = 3 * _by_system(spread[:, 0] * 0 + 1, system_idx, n_systems)
        if reduce == 'mean':
            values = _by_system(spread.sum(-1), system_idx, n_systems) / components
            weights = 1 / (_nonzero(spread) * components[system_idx, None])
        else:
            values = (_by_system(variance.sum(-1), system_idx, n_systems) / components) ** 0.5
            weights = (1 / (components * _nonzero(values)))[system_idx, None]
    return values, deviations * weights / len(forces)


def finite_difference_response(member_forces, positions, slopes, system_idx, n_systems, step=RESPONSE_STEP):
    """sum_m slopes_m · dF_m/dx, from ``member_forces(member, positions)`` at two displaced geometries per member.

    Each system moves along its own slope, scaled so that its farthest-moving atom goes ``step`` angstroms.
    """
    total = positions * 0
    for member, slope in enumerate(slopes):
        length = _by_system((slope ** 2).sum(-1) ** 0.5, system_idx, n_systems, 'max')[system_idx, None]
        shift = step * slope / _nonzero(length)
        change = member_forces(member, positions + shift) - member_forces(member, positions - shift)
        total = total + change * length / (2 * step)
    return total


# -- evaluators ------------------------------------------------------------------------------------------------

def _state_view(spread, energies, forces, states):
    """The member energies ``[members, systems]`` and forces that a spread compares."""
    if not spread.states:
        return energies, forces
    state_energies, state_forces = (values.to(forces) for values in states)
    if len(spread.states) == 1:
        state, = spread.states
        return state_energies[:, state], state_forces[:, state]
    lower, upper = spread.states
    return state_energies[:, upper] - state_energies[:, lower], state_forces[:, upper] - state_forces[:, lower]


def force_response(evaluator, state, slopes, geometry, system_idx):
    """sum_m slopes_m · dF_m/dx, from the evaluator's own ``force_response`` or from finite differences of its forces.

    ``state`` is None for the propagated state. ``geometry`` holds the arguments of ``evaluate``.
    """
    numbers, positions, cells, pbc, counts = geometry
    if isinstance(evaluator, SelectedStateEvaluator):
        state = evaluator.selected_state if state is None else state
        evaluator = evaluator.evaluator
    options = {} if state is None else {'state': state}
    exact = getattr(evaluator, 'force_response', None)
    if callable(exact):
        return exact(slopes, *geometry, **options).to(positions)
    single = getattr(evaluator, 'member_forces', None)

    def member_forces(member, moved):
        arguments = (numbers, moved, cells, pbc, counts)
        if callable(single):
            forces = single(member, *arguments, **options)
        elif state is None:
            forces = evaluator.evaluate(*arguments)[1][member]
        else:
            forces = evaluator.evaluate_states(*arguments)[1][member, state]
        return forces.to(positions)

    return finite_difference_response(member_forces, positions, slopes, system_idx, len(counts))


def signal_gradient(evaluator, name, numbers, positions, cells, pbc, counts, energies, forces, states=None):
    """The value of one signal for each system and its gradient ``[atoms, 3]``, in the signal's unit per angstrom.

    ``energies`` and ``forces`` are the member predictions of ``evaluator`` at this geometry, on the device and in the
    precision of ``positions``. ``states`` are the same with a state axis after the members, for a state-aware model.
    """
    import torch

    geometry = (numbers, positions, cells, pbc, counts)
    spread = ensemble_spread(name, getattr(evaluator, 'gap_pair', None)) if evaluator.n_models > 1 else None
    if spread is None:
        values, gradients = evaluator.evaluate_signal(name, *geometry)
    else:
        values, gradients = _spread_gradient(evaluator, spread, geometry, energies, forces, states)
    if not torch.is_tensor(values) or not torch.is_tensor(gradients):
        raise ValueError(f"evaluate_signal({name!r}) must return tensors for the values and gradients.")
    if values.shape != (len(counts),) or gradients.shape != (sum(counts), 3):
        raise ValueError(f"evaluate_signal({name!r}) returned shapes {tuple(values.shape)} and "
                         f"{tuple(gradients.shape)} for {len(counts)} systems with {sum(counts)} atoms. "
                         "Supply one value per system and one gradient vector per atom.")
    return values, gradients


def _spread_gradient(evaluator, spread, geometry, energies, forces, states):
    import torch

    _, positions, _, _, counts = geometry
    system_idx = torch.repeat_interleave(torch.arange(len(counts), device=positions.device),
                                         torch.as_tensor(counts, device=positions.device), output_size=len(positions))
    if spread.states == ADJACENT_GAPS:
        # The largest spread is the one acquisition reads. Each system follows its own pair.
        pairs = [energy_spread_gradient(*_state_view(Spread((lower, lower + 1)), energies, forces, states), system_idx)
                 for lower in range(states[0].shape[1] - 1)]
        values, gradients = (torch.stack(parts) for parts in zip(*pairs))
        values, largest = values.max(0)
        return values, gradients[largest[system_idx], torch.arange(len(system_idx), device=positions.device)]
    energies, forces = _state_view(spread, energies, forces, states)
    if spread.reduce is None:
        return energy_spread_gradient(energies, forces, system_idx)
    values, slopes = force_spread_slopes(forces, spread.reduce, system_idx, len(counts))
    return values, force_response(evaluator, spread.states[0] if spread.states else None, slopes, geometry,
                                   system_idx)

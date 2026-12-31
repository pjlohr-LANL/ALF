"""Keep excited-state training frames whose reference gaps lie in the requested ranges.

A gap range is a statement about the physics of interest, so it applies to validation and test frames as well, and
the outlier filters take their statistics from the frames it keeps. Labels outside it stay on disk.
"""

from itertools import combinations

import numpy as np

from alframework.ml_interfaces.hippynn.gap_sampling import reference_energy_scale
from alframework.tools.config import finite_float, integer
from alframework.tools.splits import frame_gaps


def _pairs(value, n_states, name):
    if value == 'all':
        return list(combinations(range(n_states), 2))
    if value == 'adjacent':
        return [(state, state + 1) for state in range(n_states - 1)]
    if not isinstance(value, (list, tuple)) or not value:
        raise ValueError(f"{name}.pairs must be 'all', 'adjacent' or a list of state pairs such as [[0, 1]]. "
                         f'Received {value!r}.')
    pairs = []
    for pair in value:
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise ValueError(f'{name}.pairs must list pairs of states such as [[0, 1]]. Received {pair!r}.')
        lower, upper = (integer(state, f'{name}.pairs', minimum=0, maximum=n_states - 1) for state in pair)
        if lower >= upper:
            raise ValueError(f'{name}.pairs must give the lower state first. Received {pair!r}.')
        pairs.append((lower, upper))
    return pairs


def filter_settings(rules, states, properties):
    """Return the lowest and highest gap allowed for each limited pair, in eV, and the scale that recovers eV.

    Rules for the same pair combine, so a frame must satisfy all of them.
    """
    if not isinstance(rules, list) or not rules:
        raise ValueError('gap_filter must be a nonempty list of rules with pairs, min_eV and max_eV. '
                         f'Received {rules!r}.')
    if len(states) < 2:
        raise ValueError(f'gap_filter needs at least two states. properties_list has {len(states)}.')
    limits = {}
    for i, rule in enumerate(rules):
        name = f'gap_filter[{i}]'
        if not isinstance(rule, dict):
            raise ValueError(f'{name} must be an object with pairs, min_eV and max_eV. Received {rule!r}.')
        unknown = set(rule) - {'pairs', 'min_eV', 'max_eV'}
        if unknown:
            raise ValueError(f'{name} takes pairs, min_eV and max_eV, not {sorted(unknown)}.')
        low, high = rule.get('min_eV'), rule.get('max_eV')
        if low is None and high is None:
            raise ValueError(f'{name} needs min_eV, max_eV or both.')
        low = 0. if low is None else finite_float(low, f'{name}.min_eV', minimum=0)
        high = np.inf if high is None else finite_float(high, f'{name}.max_eV', positive=True)
        for pair in _pairs(rule.get('pairs'), len(states), name):
            before = limits.get(pair, (0., np.inf))
            limits[pair] = max(low, before[0]), min(high, before[1])
            if limits[pair][0] >= limits[pair][1]:
                raise ValueError(f'{name} leaves no gap allowed between states {list(pair)}. Its lower limit '
                                 f'{limits[pair][0]} eV must be below its upper limit {limits[pair][1]} eV.')
    return limits, reference_energy_scale(states, properties, 'gap_filter')


def outside_limits(arrays, states, limits, scale):
    """Mark, for each limited pair, the frames whose reference gap is outside its range. Both ends are allowed."""
    energies = {state: np.asarray(arrays[states[state]['energy_db_name']]).reshape(-1)
                for state in sorted({state for pair in limits for state in pair})}
    outside = {}
    for pair, (low, high) in limits.items():
        gaps = frame_gaps(energies, [pair]) / scale
        outside[pair] = ~((gaps >= low) & (gaps <= high))
    return outside

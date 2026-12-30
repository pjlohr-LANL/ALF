"""Property names for excited states, shared by the samplers, QM interfaces and training.

State energies are ``E<n>`` and forces ``F<n>``, and gaps between two states ``dE<i><j>``, or ``dE<i>_<j>`` once a
state is above 9: one spelling for each gap, the one :func:`gap_key_for_pair` gives.
These functions check a ``properties_list`` against those names and describe each state and gap it holds.
"""

from __future__ import annotations

from itertools import combinations
import math
import re
from typing import Any

import numpy as np

from alframework.tools.config import integer


_ENERGY_KEY = re.compile(r"^E(\d+)$")
_FORCE_KEY = re.compile(r"^F(\d+)$")
_GAP_KEY = re.compile(r"^dE(?:(\d)(\d)|(\d+)_(\d+))$")


def derive_state_property_table(
    properties_list: dict[str, list[Any]],
    *,
    require_forces: bool = False,
) -> list[dict[str, Any]]:
    """Validate flattened ``E#``/``F#`` properties and describe each state.

    The key names the state; its first schema element is the shard's dataset name, which may differ, so a
    ground-state run can store ``E0``/``F0`` as ``energy``/``forces``.
    """

    if not isinstance(properties_list, dict) or not properties_list:
        raise ValueError("properties_list must be a non-empty dictionary.")

    energies: dict[int, dict[str, Any]] = {}
    forces: dict[int, dict[str, Any]] = {}
    for key, schema in properties_list.items():
        if not isinstance(schema, (list, tuple)) or not schema:
            raise ValueError(f"Property schema for {key!r} must be a non-empty list.")
        energy_match = _ENERGY_KEY.fullmatch(str(key))
        force_match = _FORCE_KEY.fullmatch(str(key))
        if energy_match:
            state = int(energy_match.group(1))
            energies[state] = {
                "state": state,
                "energy_key": str(key),
                "energy_db_name": str(schema[0]),
            }
        elif force_match:
            state = int(force_match.group(1))
            forces[state] = {
                "force_key": str(key),
                "force_db_name": str(schema[0]),
            }

    if not energies:
        raise ValueError(
            "properties_list must define state energies named E0, E1, ..."
        )
    states = sorted(energies)
    if states != list(range(states[-1] + 1)):
        raise ValueError(
            f"Excited-state energy keys must be contiguous from zero; found {states}."
        )

    orphan_forces = sorted(set(forces) - set(energies))
    if orphan_forces:
        raise ValueError(f"Force properties reference states without energies: {orphan_forces}.")
    scales = {_property_scale(properties_list, energies[state]["energy_key"]) for state in states}
    if len(scales) != 1:
        raise ValueError("State energies must use identical property scales.")
    rows: list[dict[str, Any]] = []
    for state in states:
        row = dict(energies[state])
        if state in forces:
            row.update(forces[state])
        elif require_forces:
            raise ValueError(f"Missing excited-state force property F{state}.")
        else:
            row.update({"force_key": None, "force_db_name": None})
        rows.append(row)
    return rows


def gap_edges_eV(edges, name):
    """Validate boundaries shared by predicted-gap acquisition and reference-gap training."""
    from alframework.tools.config import finite_float

    if not isinstance(edges, (list, tuple)) or not edges:
        raise ValueError(f"{name} must be a nonempty list of positive gap boundaries in eV, received {edges!r}.")
    edges = [finite_float(edge, name, positive=True, unit="in eV") for edge in edges]
    if any(a >= b for a, b in zip(edges, edges[1:])):
        raise ValueError(f"{name} must be strictly increasing, received {edges!r}.")
    return edges


def gap_key_for_pair(lower_state: int, upper_state: int) -> str:
    """Return ALF's flattened property key for one directed state gap."""

    lower = int(lower_state)
    upper = int(upper_state)
    if 0 <= lower <= 9 and 0 <= upper <= 9:
        return f"dE{lower}{upper}"
    return f"dE{lower}_{upper}"


def validate_ground_ntk_scores(options, *, prefix=""):
    """Check the shared ground-state NTK loader options without importing the worker's ML stack."""
    if "force_score" in options and options["force_score"] not in ("projected", "exact", "selected"):
        raise ValueError(f"{prefix}force_score must be 'projected', 'exact', or 'selected'. "
                         f"Received {options['force_score']!r}.")
    if "force_probes" in options:
        integer(options["force_probes"], prefix + "force_probes", minimum=1)
    if "energy_score" in options and type(options["energy_score"]) is not bool:
        raise ValueError(f"{prefix}energy_score must be true or false. Received {options['energy_score']!r}.")


def ntk_state_scales(properties_list, states, *, prefix=""):
    """Return the conversion factors for NTK energies and their negative gradients in state order."""
    scales = []
    for row in states:
        energy_key, force_key = row["energy_key"], row["force_key"]
        energy, force = (_property_scale(properties_list, key) for key in (energy_key, force_key))
        if energy <= 0 or not math.isclose(energy, force):
            raise ValueError(f"{prefix}properties_list must give {energy_key} and {force_key} the same positive "
                             f"scale because NTK forces are energy derivatives. Received {energy!r} and {force!r}.")
        scales.append(energy)
    return scales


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
            float((state == upper) - (state == lower)) for state in states)
    return signals


def parse_gap_key(property_key: str) -> tuple[int, int] | None:
    """Parse ``dE01`` or the unambiguous multi-digit form ``dE0_10``; ``None`` for a key that isn't a gap.

    A gap spelled other than as :func:`gap_key_for_pair` spells it, such as ``dE1_2``, raises ``ValueError``: nothing
    computes it, so every label would lack it.
    """

    match = _GAP_KEY.fullmatch(str(property_key))
    if match is None:
        return None
    if match.group(1) is not None:
        lower, upper = int(match.group(1)), int(match.group(2))
    else:
        lower, upper = int(match.group(3)), int(match.group(4))
    if lower == upper:
        raise ValueError(
            f"Gap property {property_key!r} cannot reference one state twice."
        )
    if str(property_key) != gap_key_for_pair(lower, upper):
        raise ValueError(
            f"Gap property {property_key!r}: write {gap_key_for_pair(lower, upper)!r}; the underscore form is for "
            "states above 9."
        )
    return lower, upper


def _property_scale(
    properties_list: dict[str, list[Any]], property_key: str
) -> float:
    schema = properties_list[property_key]
    scale = float(schema[2]) if len(schema) > 2 else 1.0
    if not math.isfinite(scale):
        raise ValueError(
            f"Property scale for {property_key!r} must be finite."
        )
    return scale


def _gap_state_index(value: Any, *, context: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{context} must be a nonnegative integer.")
    try:
        state = int(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(
            f"{context} must be a nonnegative integer; received {value!r}."
        ) from exc
    if isinstance(value, float) and not value.is_integer():
        raise ValueError(
            f"{context} must be a nonnegative integer; received {value!r}."
        )
    return state


def derive_gap_property_table(
    properties_list: dict[str, list[Any]],
    *,
    gap_config: dict[str, Any] | None = None,
    require_properties: bool = False,
) -> list[dict[str, Any]]:
    """Validate configured ``dE#`` targets and describe their state pairs.

    Explicit ``gap_config.pairs`` selects a subset. When pairs are omitted,
    every gap property present in ``properties_list`` is returned.
    """

    state_table = derive_state_property_table(properties_list)
    available_states = {int(row["state"]) for row in state_table}
    config = dict(gap_config or {})
    configured_pairs = config.get("pairs")
    if configured_pairs is None:
        pair_items: list[tuple[int, int]] = []
        for property_key in properties_list:
            pair = parse_gap_key(str(property_key))
            if pair is not None:
                pair_items.append(pair)
    else:
        if not isinstance(configured_pairs, (list, tuple)):
            raise TypeError("gap target pairs must be a list of state pairs.")
        pair_items = []
        for index, pair in enumerate(configured_pairs):
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                raise ValueError(
                    "Each gap target pair must contain exactly two states; "
                    f"entry {index} is {pair!r}."
                )
            pair_items.append(
                (
                    _gap_state_index(
                        pair[0], context=f"gap target pair {index}[0]"
                    ),
                    _gap_state_index(
                        pair[1], context=f"gap target pair {index}[1]"
                    ),
                )
            )

    rows: list[dict[str, Any]] = []
    seen: set[tuple[int, int]] = set()
    for lower, upper in pair_items:
        lower, upper = int(lower), int(upper)
        if lower < 0 or upper < 0:
            raise ValueError(
                f"Gap target states must be nonnegative; received {(lower, upper)}."
            )
        if lower >= upper:
            raise ValueError(
                "Gap targets must be ordered from lower to higher state; "
                f"received {(lower, upper)}."
            )
        pair = (lower, upper)
        if pair in seen:
            raise ValueError(f"Duplicate gap target pair {pair}.")
        seen.add(pair)
        if lower not in available_states or upper not in available_states:
            raise ValueError(
                f"Gap target {pair} references states outside "
                f"{sorted(available_states)}."
            )

        gap_key = gap_key_for_pair(lower, upper)
        if gap_key not in properties_list:
            if require_properties:
                raise ValueError(
                    f"Gap target {pair} requires {gap_key!r} in properties_list."
                )
            continue
        gap_schema = properties_list[gap_key]
        if not isinstance(gap_schema, (list, tuple)) or len(gap_schema) < 2:
            raise ValueError(
                f"Gap property schema for {gap_key!r} must include database "
                "name and property kind."
            )
        if str(gap_schema[1]).strip().lower() != "system":
            raise ValueError(
                f"Gap property {gap_key!r} must be a system property."
            )
        gap_db_name = str(gap_schema[0])
        if not gap_db_name:
            raise ValueError(
                f"Gap property {gap_key!r} requires a nonempty database name."
            )

        lower_key = f"E{lower}"
        upper_key = f"E{upper}"
        lower_scale = _property_scale(properties_list, lower_key)
        upper_scale = _property_scale(properties_list, upper_key)
        gap_scale = _property_scale(properties_list, gap_key)
        if not (
            math.isclose(lower_scale, upper_scale, rel_tol=0.0, abs_tol=0.0)
            and math.isclose(lower_scale, gap_scale, rel_tol=0.0, abs_tol=0.0)
        ):
            raise ValueError(
                f"Gap property {gap_key!r} and state energies {lower_key!r}/"
                f"{upper_key!r} must use identical property scales."
            )
        rows.append(
            {
                "lower_state": lower,
                "upper_state": upper,
                "lower_energy_key": lower_key,
                "upper_energy_key": upper_key,
                "gap_key": gap_key,
                "gap_db_name": gap_db_name,
                "scale": gap_scale,
            }
        )
    return rows

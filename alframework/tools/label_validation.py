"""Validate builder output and QM labels before accepting structures."""
import math
import re

import numpy as np
from ase import Atoms

from alframework.tools.molecules import MoleculesObject

# Energies are scalars and forces (atoms, 3), including the per-state names of excited-state labeling and the
# gaps between states (dE01, or dE0_10 once a state is above 9).
ENERGY_NAME = re.compile(r'(?:energy|free_energy|E\d+|dE\d+|dE\d+_\d+)')
FORCE_NAME = re.compile(r'(?:forces|F\d+)')
# Stress is ASE's: a periodic cell's (1/V) dE/dε in Voigt order xx, yy, zz, yz, xz, xy, as ASE calculators give it.
STRESS_NAME = re.compile(r'stress')
SCOPES = ('system', 'atomic', 'pair_atomic', 'atomic_matrix')
# Hessian labels: the full Hessian, [N, 3, N, 3] (scope atomic_matrix), or its products H·v_j along k probes v_j,
# 'hvp' [N, k, 3] with the probes 'hvp_probes' [N, k, 3] (scope atomic). One form per run.
HESSIAN_KEY, HVP_KEY, HVP_PROBES_KEY = 'hessian', 'hvp', 'hvp_probes'


def _property_scope(key, schema):
    """The scope of one ``properties_list`` entry, after checking the entry; raises ``ValueError``."""
    if not isinstance(schema, (list, tuple)) or len(schema) < 3:
        raise ValueError(f'properties_list[{key!r}] must be [dataset name, scope, multiplier]; received {schema!r}.')
    name, scope, multiplier = schema[:3]
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f'properties_list[{key!r}] needs a nonempty dataset name.')
    if not isinstance(scope, str) or scope.lower() not in SCOPES:
        raise ValueError(f'properties_list[{key!r}] has scope {scope!r}; it must be one of {SCOPES}.')
    if isinstance(multiplier, bool) or not isinstance(multiplier, (int, float)) or not math.isfinite(multiplier):
        raise ValueError(f'properties_list[{key!r}] needs a finite number as its multiplier; received {multiplier!r}.')
    scope = scope.lower()
    if ENERGY_NAME.fullmatch(key) and scope != 'system':
        raise ValueError(f'properties_list[{key!r}] is an energy, so its scope is system, not {scope}.')
    if FORCE_NAME.fullmatch(key) and scope != 'atomic':
        raise ValueError(f'properties_list[{key!r}] holds forces, so its scope is atomic, not {scope}: shards sort '
                         'atoms by atomic number, and only atomic properties are sorted with them.')
    required = {HESSIAN_KEY: 'atomic_matrix', HVP_KEY: 'atomic', HVP_PROBES_KEY: 'atomic'}.get(key)
    if required is not None and scope != required:
        raise ValueError(f'properties_list[{key!r}] is a Hessian label, so its scope is {required}, not {scope}.')
    if STRESS_NAME.fullmatch(key) and scope != 'system':
        raise ValueError(f'properties_list[{key!r}] holds a stress, one per periodic cell, so its scope is system, '
                         f'not {scope}.')
    return scope


def hessian_force_key(properties):
    """Return the single ground-state force label whose derivatives define the Hessian."""
    keys = [key for key in properties if FORCE_NAME.fullmatch(key)]
    if len(keys) != 1 or keys[0] not in ('forces', 'F0'):
        raise ValueError(f'Hessian labels require one force entry in properties_list for the ground state '
                         f'(forces or F0). Received {keys!r}.')
    return keys[0]


def check_hessian_properties(properties):
    """Raise ``ValueError`` unless the Hessian labels in ``properties_list`` are one form, whole, and in the force
    units: ``hessian``, or ``hvp`` with ``hvp_probes``, whose multipliers are the force multiplier and 1."""
    projected = {HVP_KEY, HVP_PROBES_KEY} & set(properties)
    if projected and len(projected) == 1:
        raise ValueError(f'properties_list needs both {HVP_KEY!r} and {HVP_PROBES_KEY!r}: a projected Hessian label '
                         'is the products with the probes it used.')
    if projected and HESSIAN_KEY in properties:
        raise ValueError(f'properties_list stores the Hessian in one form: {HESSIAN_KEY!r}, or {HVP_KEY!r} with '
                         f'{HVP_PROBES_KEY!r}, not both.')
    hessian = [key for key in (HESSIAN_KEY, HVP_KEY) if key in properties]
    if not hessian:
        return
    force = float(properties[hessian_force_key(properties)][2])
    for key in hessian:
        if float(properties[key][2]) != force:
            raise ValueError(f'properties_list[{key!r}] must use the forces multiplier, {force}: a Hessian is a '
                             'force per length, in the same units.')
    if projected and float(properties[HVP_PROBES_KEY][2]) != 1.0:
        raise ValueError(f'properties_list[{HVP_PROBES_KEY!r}] stores the probes as drawn; its multiplier is 1.')


def check_properties_list(properties):
    """Raise ``ValueError`` unless ``properties_list`` can be stored: each entry ``[dataset name, scope,
    multiplier]``, energies, gaps and stress of scope system, forces atomic, and gaps spelled as ALF computes them.
    Checked when ALF starts, so a typo stops the run rather than rejecting every label."""
    from alframework.tools.excited_state_schema import parse_gap_key
    if not isinstance(properties, dict) or not properties:
        raise ValueError('properties_list must be a nonempty dictionary.')
    reserved = {name.lower(): name for name in reserved_datasets()}
    destinations = {}
    for key, schema in properties.items():
        _property_scope(key, schema)
        parse_gap_key(key)
        name = schema[0]
        if name.lower() in reserved:
            raise ValueError(f'properties_list[{key!r}] stores its values as {name!r}, a dataset ALF writes itself '
                             f'({reserved[name.lower()]!r}); choose another dataset name.')
        if name in destinations:
            raise ValueError(f'properties_list[{destinations[name]!r}] and properties_list[{key!r}] both store '
                             f'their values as {name!r}; give each its own dataset name.')
        destinations[name] = key

    check_hessian_properties(properties)


def require_stored_stress(properties, dataset, setting):
    """Raise ``ValueError`` unless ``properties_list`` stores the ``stress`` result as ``dataset``, which the setting
    named ``setting`` asks a trainer to read."""
    if not any(schema[0] == dataset and STRESS_NAME.fullmatch(key) for key, schema in (properties or {}).items()):
        raise ValueError(f'{setting} is {dataset!r}, but properties_list stores no stress under that name; add '
                         f'"stress": ["{dataset}", "system", 1.0] to properties_list, or set {setting} to the dataset '
                         'that holds the stress.')


def reserved_datasets():
    """The datasets a label shard's writer fills itself, which a ``properties_list`` entry can't name."""
    from alframework.tools.atom_order import TOPOLOGY_ATOM_IDS
    from alframework.tools.data_shards import PAIR_INDEX_DATASET, STRUCTURE_STATE_DATASETS
    from alframework.tools.molecules import MOLECULE_ID
    return ('species', 'coordinates', 'cell', '_id', MOLECULE_ID, TOPOLOGY_ATOM_IDS, PAIR_INDEX_DATASET,
            *STRUCTURE_STATE_DATASETS)


def validate_geometry(atoms):
    """Raise ``ValueError`` unless ``atoms`` has atoms, finite positions and cell, and real elements."""
    if not isinstance(atoms, Atoms) or not len(atoms):
        raise ValueError('Label geometry must contain atoms.')
    if not np.isfinite(atoms.positions).all() or not np.isfinite(atoms.cell.array).all():
        raise ValueError('Nonfinite coordinates or cell.')
    if np.any(atoms.numbers <= 0):
        raise ValueError('Label geometry contains invalid atomic numbers.')
    if atoms.pbc.all() and abs(atoms.cell.volume) == 0:
        raise ValueError('Periodic label geometry needs a nonsingular cell.')


def validate_values(results):
    """Raise ``ValueError`` if any numeric result holds NaN or infinity."""
    for key, value in results.items():
        array = np.asarray(value)
        if array.dtype.kind in 'biufc' and not np.isfinite(array).all():
            raise ValueError(f'Nonfinite label property {key!r}.')


def validate_hessian_values(values, source):
    """Require finite real derivatives before projection or training, including after dtype conversion."""
    if values.dtype.kind not in 'iuf':
        raise ValueError(f'{source} must contain real numeric values. Received dtype {values.dtype}.')
    if not np.isfinite(values).all():
        raise ValueError(f'{source} contains nonfinite values in {values.dtype}. Check the derivative and its units.')


def validate_hessian_probes(values, source):
    """Check every direction in a [probes, atoms, 3] array or a batch of such arrays."""
    validate_hessian_values(values, source)
    if not values.any(axis=(-2, -1)).all():
        raise ValueError(f'{source} must contain a nonzero direction for each probe. Check the stored probe vectors.')


def validate_hessian_matrix(matrix, source):
    """Check symmetric Cartesian derivatives [3N, 3N], with a separate tolerance for each frame of a batch."""
    size = matrix.shape[-1]
    if not size:
        raise ValueError(f'{source} must contain a nonempty Cartesian Hessian.')
    matrices = matrix.reshape(-1, size, size)
    # Process small matrices together and large matrices a few rows at a time, with at most 8 MiB
    # of float64 differences at once.
    rows = max(1, 2**20 // size)
    batch = max(1, rows // size)
    for start in range(0, len(matrices), batch):
        block = matrices[start:start + batch]
        extrema = np.stack((block.min(axis=(-2, -1)), block.max(axis=(-2, -1))))
        validate_hessian_values(extrema, source)
        tolerance = 1e-8 + 1e-4 * np.abs(extrema.astype(float)).max(axis=0)
        for row in range(0, size, rows):
            difference = np.subtract(block[:, row:row + rows], block.swapaxes(-1, -2)[:, row:row + rows], dtype=float)
            if (np.abs(difference, out=difference).max(axis=(-2, -1)) > tolerance).any():
                raise ValueError(f'{source} must contain a symmetric Cartesian Hessian for each frame. '
                                 'Check the atom and coordinate order.')
            del difference


def validate_label(molecule, properties):
    """Raise ``ValueError`` unless a converged label can be stored: valid geometry, and every requested property
    present, numeric, of the right shape and finite after unit conversion. Values and units are not changed."""
    atoms, results = molecule.get_atoms(), molecule.get_results()
    validate_geometry(atoms)
    if atoms.pbc.any() and not atoms.pbc.all():
        raise ValueError('Partly periodic labels cannot be stored: a shard holds fully periodic or nonperiodic frames.')
    # Only the requested properties: a NaN in a result nobody stores doesn't make the label unusable.
    for key, schema in properties.items():
        scope, multiplier = _property_scope(key, schema), schema[2]
        if key not in results:
            raise ValueError(f'Missing required label property {key!r}.')
        array = np.asarray(results[key])
        if array.dtype.kind not in 'biufc':
            raise ValueError(f'Label property {key!r} must be numeric.')
        if ENERGY_NAME.fullmatch(key) and array.ndim != 0:
            raise ValueError(f'Energy property {key!r} must be a scalar; received shape {array.shape}.')
        if FORCE_NAME.fullmatch(key) and array.shape != (len(atoms), 3):
            raise ValueError(f'Force property {key!r} must have shape (atoms, 3).')
        if STRESS_NAME.fullmatch(key) and array.shape != (6,):
            raise ValueError(f'Stress property {key!r} must have shape (6,), in ASE\'s Voigt order xx, yy, zz, yz, '
                             f'xz, xy; received shape {array.shape}.')
        if STRESS_NAME.fullmatch(key) and not atoms.pbc.all():
            raise ValueError(f'Stress property {key!r} is defined for fully periodic cells, and this structure has '
                             f'pbc {atoms.pbc.tolist()}; label only periodic structures, or drop {key!r} from '
                             'properties_list.')
        if scope == 'atomic' and (array.ndim < 1 or array.shape[0] != len(atoms)):
            raise ValueError(f'Label property {key!r} has an invalid atom axis.')
        if scope == 'pair_atomic' and (array.ndim != 3 or array.shape[1:] != (len(atoms), 3)):
            raise ValueError(f'Label property {key!r} must have shape [pairs, {len(atoms)}, 3]; '
                             f'received {array.shape}.')
        if scope == 'atomic_matrix' and array.shape != (len(atoms), 3, len(atoms), 3):
            raise ValueError(f'Label property {key!r} must have shape (atoms, 3, atoms, 3).')
        if key in (HVP_KEY, HVP_PROBES_KEY) and (array.ndim != 3 or array.shape[2] != 3 or not array.shape[1]):
            raise ValueError(f'Label property {key!r} must have shape (atoms, probes, 3).')
        with np.errstate(over='ignore', invalid='ignore'):
            finite = np.isfinite(array * float(multiplier)).all()
        if not finite:
            raise ValueError(f'Label property {key!r} is nonfinite after unit conversion.')
    if HESSIAN_KEY in properties:
        validate_hessian_matrix(np.asarray(results[HESSIAN_KEY]).reshape(3 * len(atoms), -1), HESSIAN_KEY)
    if HVP_KEY in properties:
        products = np.asarray(results[HVP_KEY])
        probes = np.asarray(results[HVP_PROBES_KEY])
        if products.shape != probes.shape:
            raise ValueError(f'{HVP_KEY!r} and {HVP_PROBES_KEY!r} must have the same shape: one product per probe.')
        validate_hessian_values(products, HVP_KEY)
        validate_hessian_probes(probes.swapaxes(0, 1), HVP_PROBES_KEY)
    validated_pair_index(molecule, properties)


def validated_pair_index(molecule, properties):
    """The checked pair index of a label's ``pair_atomic`` properties, ``[pairs, 2]``, or ``None`` without them.

    The labeler records it as ``nac_pairs`` metadata: nonnegative integer state indices, each pair ordered low to
    high and listed once, one row per pair of every ``pair_atomic`` property. Screening and the shard writer share
    this check, so a label the writer would refuse is marked unconverged before it counts. Raises ``ValueError``.
    """
    from alframework.tools.data_shards import PAIR_INDEX_METADATA_KEY
    keys = [key for key, schema in properties.items() if str(schema[1]).lower() == 'pair_atomic']
    if not keys:
        return None
    pairs = molecule.get_metadata().get(PAIR_INDEX_METADATA_KEY)
    if pairs is None:
        raise ValueError(f'A pair_atomic property ({", ".join(keys)}) needs the labeler to record '
                         f'{PAIR_INDEX_METADATA_KEY!r} metadata giving its pair order.')
    raw = np.asarray(pairs)
    if raw.dtype.kind not in 'iu' or np.any(raw < 0):
        raise ValueError(f'{PAIR_INDEX_METADATA_KEY} must contain nonnegative integer state indices; received '
                         f'{raw.tolist()!r}.')
    pair_array = raw.astype(np.int64, copy=False)
    if pair_array.ndim != 2 or pair_array.shape[1] != 2:
        raise ValueError(f'{PAIR_INDEX_METADATA_KEY} must have shape [pairs, 2]; received {pair_array.shape}.')
    if np.any(pair_array[:, 0] >= pair_array[:, 1]) or len({tuple(row) for row in pair_array}) != len(pair_array):
        raise ValueError(f'{PAIR_INDEX_METADATA_KEY} must contain unique state pairs, each ordered low to high; '
                         f'received {pair_array.tolist()!r}.')
    results = molecule.get_results()
    for key in keys:
        if len(results[key]) != len(pair_array):
            raise ValueError(f'{PAIR_INDEX_METADATA_KEY} lists {len(pair_array)} pairs, but {key!r} has '
                             f'{len(results[key])}.')
    return pair_array


def screen_labels(molecules, properties):
    """Mark converged labels that can't be stored unconverged, with the reason in ``qm_error``.

    This runs before converged labels are counted, so an invalid label never satisfies a label threshold, and its
    batch siblings are kept.
    """
    for molecule in molecules:
        if molecule.check_convergence():
            try:
                validate_label(molecule, properties)
            except (TypeError, ValueError, OverflowError) as error:
                reject_label(molecule, str(error))
    return molecules


def reject_label(molecule, reason):
    """Mark one label unconverged, recording why."""
    molecule.set_converged_flag(False)
    molecule.update_metadata({'qm_error': f'Invalid label: {reason}'})


def system_checker(system, kill_on_fail=True, print_error=True):
    """Check the geometry and numeric properties of a system.

    Args:
        system (MoleculesObject/list/tuple): A MoleculesObject or three-element sequence whose first element
                       is a moleculeid string or a metadata dict containing a string 'moleculeid'.
                       The second element is an ASE Atoms object. The third element is a dict that stores the
                       desired properties from the QM calculation (e.g. forces and energies).
        kill_on_fail (bool): Raise ``RuntimeError`` when validation fails.
        print_error (bool): If True prints the error message if something goes wrong.

    Returns:
        (bool): True if 'system' meets all requirements and False otherwise.

    """
    try:
        if isinstance(system, MoleculesObject):
            moleculeid = system.get_moleculeid()
            atoms = system.get_atoms()
            results = system.get_results()
        else:
            assert isinstance(system, (list, tuple))
            assert len(system) == 3
            moleculeid = system[0]['moleculeid'] if isinstance(system[0], dict) else system[0]
            atoms = system[1]
            results = system[2]
        assert isinstance(moleculeid, str)
        assert isinstance(atoms, Atoms)
        assert isinstance(results, dict)

        validate_geometry(atoms)
        validate_values(results)

        return True

    except Exception as e:
        if print_error:
            print(e)
        if kill_on_fail:
            raise RuntimeError('Atomic system failed to meet requirements.')

        return False

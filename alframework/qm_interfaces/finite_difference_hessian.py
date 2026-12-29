"""Hessian labels by central differences of forces, from any labeler that gives forces.

Use this when the QM code of choice has no Hessians of its own. Set it as the ``QM_task`` and name the labeler
that gives the forces::

    {"QM_task": "alframework.qm_interfaces.finite_difference_hessian.finite_difference_hessian_task",
     "QM_config": {"inner_task": "alframework.qm_interfaces.ase.generic.ase_calculator_task",
                   "finite_difference": {"step": 0.005},
                   "hessian_probes": {"count": 8, "seed": 0},
                   ...the inner labeler's own settings...}}

``properties_list`` chooses the form (see :mod:`alframework.qm_interfaces.hessian_labels`):

- ``hvp`` with ``hvp_probes``: products along the k probes of ``hessian_probes``,
  H v ≈ (F(x - εv) - F(x + εv)) / 2ε, at 2k extra force calculations per structure.
- ``hessian``: every column the same way along the 3N Cartesian directions, symmetrized, at 6N extra force
  calculations.

``step`` is ε in Å. The probes are unnormalized Gaussians, so a probe moves each coordinate by about ε. Central
differences are exact for a quadratic energy; their error otherwise grows as ε², and the SCF tolerance limits how
small ε can usefully be. Every displaced calculation runs with the inner labeler's own settings, devices, and
batching: a labeler that takes ``molecule_objects`` gets the center and the 2k or 6N displacements in one call.

The structure's own energy and forces are those of the undisplaced calculation. A failed displaced calculation
fails the label, naming the displacement in ``qm_failed_stage``.

Converged calculations can still describe different electronic states. Check the reported charge and multiplicity.
On one smooth energy surface, F(x + εv) + F(x - εv) - 2 F(x) is of order ε² (:func:`check_one_surface`).
The energy change should equal the negative work of the forces (:func:`check_energy_changes`). These checks
can detect jumps even when the reported state is unchanged.
"""

from copy import deepcopy
import inspect

import numpy as np

from alframework.qm_interfaces.hessian_labels import (HESSIAN_PROPERTIES, SETTING as PROBES, clear_derivatives,
                                                      hessian_form, label_settings, labels_from_hessian,
                                                      probe_settings, probes, source_settings, stored_products,
                                                      without_hessian)
from alframework.tools.config import finite_float, load_module_from_string
from alframework.tools.data_shards import STATE_METADATA
from alframework.tools.label_sources import LABEL_SOURCE, LEGACY_LABEL_PROVENANCE, label_source
from alframework.tools.label_validation import hessian_force_key, validate_label
from alframework.tools.molecules import MoleculesObject
from alframework.tools.tasks import alf_task

#: The block that holds the displacement step.
SETTING = 'finite_difference'
#: Largest |F(x + εv) + F(x - εv) - 2 F(x)| on an atom, as a fraction of the frame's largest
#: |F(x - εv) - F(x + εv)| and per Å of step. Anharmonicity makes this fraction grow in proportion to the step.
BEND_PER_STEP = 25.0
#: The same quantity in eV/Å below which it is force noise, as for an atom that feels no force.
BEND_FLOOR = 0.01
#: Absolute tolerance in eV for the energy change predicted from the forces.
WORK_FLOOR = 0.02
#: Relative tolerance as a fraction of the harmonic energy of the displacement.
WORK_FRACTION = 0.1
#: Prefer the free energy for smeared occupations. Its negative gradient gives the forces.
ENERGY_KEYS = ('free_energy', 'energy', 'E0')
#: Only the wrapper reads these keys.
OWN_KEYS = ('inner_task', SETTING, PROBES)


def _inner(QM_config):
    path = (QM_config or {}).get('inner_task')
    if not isinstance(path, str) or not path:
        raise ValueError('finite_difference_hessian_task needs QM_config.inner_task, the labeler that gives forces.')
    task = load_module_from_string(path)
    function = getattr(task, 'func', task)
    if task is finite_difference_hessian_task:
        raise ValueError('inner_task cannot be finite_difference_hessian_task itself.')
    parameters = inspect.signature(function).parameters
    if len({'molecule_objects', 'molecule_object'} & parameters.keys()) != 1:
        raise ValueError(f'inner_task {path} must accept either molecule_object or molecule_objects.')
    return path, task, function


def _step(QM_config):
    block = (QM_config or {}).get(SETTING)
    if not isinstance(block, dict) or set(block) != {'step'}:
        raise ValueError(f"finite_difference_hessian_task needs QM_config.{SETTING} = {{'step': ε}}, ε in Å.")
    return finite_float(block['step'], f'QM_config.{SETTING}.step', positive=True, unit='in Å')


def _label_form(properties):
    form = hessian_form(properties)
    if form is None:
        raise ValueError('finite_difference_hessian_task labels Hessians, but properties_list stores none. Add '
                         "'hessian', or 'hvp' with 'hvp_probes'.")
    return form


def inner_config(QM_config):
    """The inner labeler's own QM configuration."""
    return {key: value for key, value in (QM_config or {}).items() if key not in OWN_KEYS}


def validate_finite_difference_config(QM_config, master_config=None):
    """Check the settings, then the inner labeler's, on the properties it computes."""
    from alframework.tools.capabilities import validate_task_config

    _step(QM_config)
    path, task, function = _inner(QM_config)
    try:
        inspect.signature(function).bind(**_arguments(function, [], QM_config, {}, dict(
            QM_scratch_dir=None, sampler_config=None, gpus_per_node=None, master_directory=None)))
    except TypeError as exc:
        raise ValueError(f'Cannot call inner_task {path}: {exc}') from exc
    properties = (master_config or {}).get('properties_list')
    if properties is not None:
        _label_form(properties)
        hessian_force_key(properties)
        probe_settings(QM_config, properties)
    inner_master = dict(master_config or {})
    if properties is not None:
        inner_master['properties_list'] = without_hessian(properties)
    validate_task_config(task, inner_config(QM_config), inner_master)


def finite_difference_label_settings(QM_config, master_config=None):
    """The settings that change a label's meaning: the step, the probes, and the inner labeler's own."""
    from alframework.tools.capabilities import task_label_settings

    path, task, _ = _inner(QM_config)
    inner_master = dict(master_config or {})
    if 'properties_list' in inner_master:
        inner_master['properties_list'] = without_hessian(inner_master['properties_list'])
    settings, explicit = task_label_settings(task, inner_config(QM_config), inner_master)
    probes, _ = label_settings(QM_config)
    own = {'finite_difference_step': _step(QM_config), 'finite_difference_inner_task': path, **probes}
    return {**settings, **own}, set(explicit) | set(own)


def displacements(n_atoms, form, step, directions=None):
    """``(name, displacement [atoms, 3])`` pairs: ± ε along each probe, or along each Cartesian coordinate."""
    if form == 'projected':
        axes = [(f'probe-{j}', direction) for j, direction in enumerate(directions)]
    else:
        axes = []
        for atom in range(n_atoms):
            for coordinate in range(3):
                unit = np.zeros((n_atoms, 3))
                unit[atom, coordinate] = 1.0
                axes.append((f'atom-{atom}-{"xyz"[coordinate]}', unit))
    return [(f'{name}{sign}', sign_value * step * direction)
            for name, direction in axes for sign, sign_value in (('+', 1.0), ('-', -1.0))]


def check_one_surface(forces, step):
    """Raise ``ValueError`` if a displaced pair and the center can't lie on one smooth energy surface.

    ``forces`` maps ``center`` and the names of :func:`displacements` to forces ``[atoms, 3]`` in eV/Å. The largest
    difference over the whole frame sets the scale, because a single move can change the forces very little.
    """
    names = [name[:-1] for name in forces if name.endswith('+')]
    change = max(np.linalg.norm(forces[f'{name}-'] - forces[f'{name}+'], axis=1).max() for name in names)
    limit = max(BEND_FLOOR, BEND_PER_STEP * step * change)
    bends = {name: np.linalg.norm(forces[f'{name}+'] + forces[f'{name}-'] - 2 * forces['center'], axis=1).max()
             for name in names}
    worst = max(bends, key=bends.get)
    if bends[worst] > limit:
        raise ValueError(f'The forces at {worst}+, {worst}- and the center are not on one smooth energy surface: '
                         f'|F+ + F- - 2 F0| reaches {bends[worst]:.3g} eV/Å on an atom, and the limit at a step of '
                         f'{step:g} Å is {limit:.3g} eV/Å. One of the calculations may have converged to a different '
                         'electronic state. Check their SCF solutions, or use a smaller finite-difference step if '
                         'they agree.')


def check_energy_changes(energies, forces, moves, *, rounding=None):
    """Check each energy change against the negative work of the forces.

    ``energies`` in eV and ``forces`` in eV/Å have the names of ``moves``, which gives each displacement d in Å and
    ``None`` for the center. The parabola through the forces at -d, 0 and d gives E(d) - E(0) =
    -d · (5 F(d) + 8 F(0) - F(-d)) / 12, up to fourth order in d. Optional ``rounding`` gives the
    rounding uncertainty of each energy in eV.
    """
    center = forces['center']
    worst = None
    for name, displacement in moves:
        if displacement is None:
            continue
        opposite = forces[name[:-1] + ('-' if name.endswith('+') else '+')]
        change = energies[name] - energies['center']
        predicted = -np.sum(displacement * (5 * forces[name] + 8 * center - opposite)) / 12
        # F(-d) - F(d) ≈ 2 H d. Use |dᵀ H d| / 2 so the linear term cancels away from equilibrium.
        cost = abs(np.sum(displacement * (opposite - forces[name]))) / 4
        limit = max(WORK_FLOOR, WORK_FRACTION * cost)
        if rounding is not None:
            limit += rounding['center'] + rounding[name]
        excess = abs(change - predicted) / limit
        if not excess <= 1 and (worst is None or not excess <= worst[0]):
            worst = excess, name, change, predicted, limit
    if worst is not None:
        _, name, change, predicted, limit = worst
        raise ValueError(f'The energy at {name} differs from the center by {change:.3g} eV. The forces predict '
                         f'{predicted:.3g} eV, with a tolerance of {limit:.2g} eV. Check that the SCF solutions follow '
                         "one electronic state and the labeler's forces are the negative gradient of its energy.")


def _energies(by_id, moves, properties, center):
    """Return the energies paired with the forces and any single-precision rounding allowances, in eV."""
    stored = [key for key in ENERGY_KEYS if key in properties]
    if not stored:
        return None, None
    results = {name: by_id[identifier].get_results() for identifier, (name, _) in moves.items()}
    key = next((key for key in ENERGY_KEYS if all(key in values for values in results.values())), None)
    if key is None:
        raise ValueError(f'Expected a common ground-state energy for every displacement. Check {stored!r} in '
                         'properties_list and the force labeler outputs.')
    scale = properties[stored[0]][2]
    totals = {name: values[key] for name, values in results.items()}
    raw = {name: float(np.squeeze(value)) for name, value in totals.items()}
    # Teachers can promote their totals to Python floats. When no precision is declared, grant float32
    # tolerance only to float32 data or Python floats that all round-trip exactly, before unit conversion.
    source = label_source(center)
    dtype = source.get('dtype') if isinstance(source, dict) else None
    rounding = None
    if all(abs(value) < float(np.finfo(np.float32).max) for value in raw.values()):
        if dtype is None and all(np.asarray(value).dtype == np.float32 or
                                 (type(value) is float and float(np.float32(value)) == value)
                                 for value in totals.values()):
            dtype = 'float32'
        if dtype == 'float32':
            rounding = {name: abs(scale) * float(np.spacing(np.float32(abs(value)))) / 2
                        for name, value in raw.items()}
    return {name: value * scale for name, value in raw.items()}, rounding


def _check_state(center, displaced, name):
    """Geometry equality in ASE ignores electronic state. Compare the labeler's metadata before atoms.info."""
    for key in STATE_METADATA:
        expected = center.get_metadata().get(key, center.get_atoms().info.get(key))
        actual = displaced.get_metadata().get(key, displaced.get_atoms().info.get(key))
        if actual != expected:
            raise ValueError(f'The {name} calculation reports {key} = {actual!r}, but the center reports '
                             f'{expected!r}. Use the same charge and multiplicity for every displacement.')


def _arguments(function, molecules, QM_config, properties_list, task_inputs):
    parameters = inspect.signature(function).parameters
    kwargs = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in parameters.values())
    inputs = {key: value for key, value in task_inputs.items() if key in parameters}
    if 'QM_config' in parameters or kwargs:
        inputs['QM_config'] = inner_config(QM_config)
    if 'properties_list' in parameters or kwargs:
        inputs['properties_list'] = properties_list
    if 'molecule_objects' in parameters:
        inputs['molecule_objects'] = molecules
    else:
        inputs['molecule_object'] = None
    return inputs


def _call(function, molecules, QM_config, properties_list, task_inputs):
    from parsl.app.errors import RemoteExceptionWrapper

    def evaluate(**inputs):
        output = function(**inputs)
        if isinstance(output, RemoteExceptionWrapper):
            output.reraise()
        return output

    inputs = _arguments(function, molecules, QM_config, properties_list, task_inputs)
    if 'molecule_objects' in inputs:
        count = len(molecules)
        results = list(evaluate(**inputs))
        if len(results) != count:
            raise ValueError(f'inner_task returned {len(results)} results for {count} structures.')
        return results
    return [evaluate(**dict(inputs, molecule_object=molecule)) for molecule in molecules]


def label_with_finite_differences(molecule_object, QM_config, properties_list, **task_inputs):
    """Label one structure and its Hessian by central differences; see the module description."""
    if not isinstance(molecule_object, MoleculesObject):
        raise TypeError('molecule_object must be a MoleculesObject.')
    molecule_object.set_converged_flag(False)
    stage = 'configuration'
    try:
        step = _step(QM_config)
        path, _, function = _inner(QM_config)
        form = _label_form(properties_list)
        inner_properties = without_hessian(properties_list)
        force_key = hessian_force_key(inner_properties)
        atoms = molecule_object.get_atoms()
        frame_id = molecule_object.get_moleculeid()
        settings = probe_settings(QM_config, properties_list)
        directions = probes(settings, len(atoms), frame_id) if form == 'projected' else None
        # Each displacement needs its own scratch directory, and a batch may return results out of order.
        moves = {frame_id: ('center', None)}
        for name, displacement in displacements(len(atoms), form, step, directions):
            moves[f'{frame_id}__{name}'] = (name, displacement)
        # Carry the frame's state but never attribute new labels to an earlier calculation.
        metadata = {key: value for key, value in molecule_object.get_metadata().items()
                    if key not in (LABEL_SOURCE, LEGACY_LABEL_PROVENANCE)}
        structures = []
        for identifier, (_, displacement) in moves.items():
            moved = atoms.copy()
            if displacement is not None:
                moved.positions = moved.positions + displacement
            structure = MoleculesObject(moved, identifier)
            structure.update_metadata(deepcopy(metadata))
            structures.append(structure)
        stage = 'labeling'
        labeled = _call(function, structures, QM_config, inner_properties, task_inputs)
        by_id = {result.get_moleculeid(): result for result in labeled}
        # Reconstruct one geometry at a time. The labeler may have modified the input objects in place.
        expected = atoms.copy()
        forces = {}
        for identifier, (name, displacement) in moves.items():
            stage = name
            if identifier not in by_id:
                raise ValueError(f'QM_config.inner_task {path!r} omitted ID {identifier!r}. Return one label '
                                 'per input with its original ID.')
            result = by_id[identifier]
            if not result.check_convergence():
                details = {key: result.metadata[key] for key in ('qm_error', 'qm_error_type', 'labeling_error')
                           if key in result.metadata}
                details.setdefault('qm_error', f'The {name} calculation failed.')
                details.setdefault('qm_error_type', 'RuntimeError')
                molecule_object.update_metadata({**details, 'qm_failed_stage': name})
                return molecule_object
            if displacement is not None:
                expected.positions = atoms.positions + displacement
                _check_state(by_id[frame_id], result, name)
            if result.get_atoms() != expected:
                raise ValueError(f'QM_config.inner_task {path!r} changed the geometry of {identifier!r}. '
                                 'Return each label at its input geometry and in its original atom order.')
            force = np.asarray(result.get_results()[force_key])
            if force.dtype.kind not in 'iuf' or force.shape != (len(atoms), 3) or not np.isfinite(force).all():
                raise ValueError(f'Expected finite real forces of shape ({len(atoms)}, 3) for {name}.')
            forces[name] = force.astype(float, copy=False)
        stage = 'differences'
        # The limits are in eV and Å, and a labeler may return other units, or gradients, that the multipliers convert.
        unit = inner_properties[force_key][2]
        stored_forces = {name: force * unit for name, force in forces.items()}
        check_one_surface(stored_forces, step)
        center = by_id[frame_id]
        energies, rounding = _energies(by_id, moves, inner_properties, center)
        if energies is not None:
            check_energy_changes(energies, stored_forces, moves.values(), rounding=rounding)
        if form == 'projected':
            products = np.stack([(forces[f'probe-{j}-'] - forces[f'probe-{j}+']) / (2 * step)
                                 for j in range(len(directions))])
            hessian_labels = stored_products(products, directions)
        else:
            columns = [(forces[f'atom-{a}-{"xyz"[c]}-'] - forces[f'atom-{a}-{"xyz"[c]}+']) / (2 * step)
                       for a in range(len(atoms)) for c in range(3)]
            matrix = np.stack([column.reshape(-1) for column in columns], axis=1)  # [3N, 3N], column per move
            # The truncation errors of two displaced columns can differ before symmetrization.
            hessian_labels = labels_from_hessian(matrix, properties_list, QM_config, frame_id, check_symmetry=False)
        results = {**{key: center.get_results()[key] for key in inner_properties}, **hessian_labels}
        stage = 'validation'
        final = MoleculesObject(atoms.copy(), frame_id)
        final.store_results(results)
        validate_label(final, properties_list)
    except Exception as error:
        molecule_object.update_metadata({'qm_error': f'{type(error).__name__}: {error}',
                                         'qm_error_type': type(error).__name__, 'qm_failed_stage': stage})
        return molecule_object
    clear_derivatives(molecule_object)
    molecule_object.store_results(results)
    molecule_object.update_metadata(deepcopy(center.metadata))
    source = label_source(center)
    molecule_object.metadata[LABEL_SOURCE] = {
        'labeler': 'finite_difference_hessian_task', 'inner_task': path, 'step': step,
        **source_settings(form, settings, method='finite_difference'),
        **({'inner_label_source': source} if source is not None else {})}
    molecule_object.set_converged_flag(True)
    for key in ('qm_error', 'qm_error_type', 'qm_failed_stage'):
        molecule_object.metadata.pop(key, None)
    return molecule_object


@alf_task('QM', validate_config=validate_finite_difference_config, label_settings=finite_difference_label_settings)
def finite_difference_hessian_task(molecule_object, QM_config, properties_list, QM_scratch_dir=None,
                                   sampler_config=None, gpus_per_node=None, master_directory=None):
    """Label one structure, and its Hessian by central differences of the inner labeler's forces."""
    return label_with_finite_differences(molecule_object, QM_config, properties_list, QM_scratch_dir=QM_scratch_dir,
                                         sampler_config=sampler_config, gpus_per_node=gpus_per_node,
                                         master_directory=master_directory)


__all__ = ['finite_difference_hessian_task', 'label_with_finite_differences', 'HESSIAN_PROPERTIES']

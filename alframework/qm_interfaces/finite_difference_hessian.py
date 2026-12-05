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
batching: a labeler that takes ``molecule_objects`` gets the 2k or 6N structures at once.

The structure's own energy and forces are those of the undisplaced calculation. A failed displaced calculation
fails the label, naming the displacement in ``qm_failed_stage``.
"""

from copy import deepcopy
import inspect

import numpy as np

from alframework.qm_interfaces.hessian_labels import (HESSIAN_PROPERTIES, SETTING as PROBES, hessian_form,
                                                      labels_from_hessian, probe_settings, probes,
                                                      stored_products, without_hessian)
from alframework.tools.label_sources import LABEL_SOURCE
from alframework.tools.label_validation import force_property_keys, validate_label
from alframework.tools.molecules import MoleculesObject
from alframework.tools.tasks import alf_task

SETTING = 'finite_difference'
OWN_KEYS = ('inner_task', SETTING, PROBES)


def _inner(QM_config):
    from alframework.tools.config import load_module_from_string

    path = (QM_config or {}).get('inner_task')
    if not isinstance(path, str) or not path:
        raise ValueError('finite_difference_hessian_task needs QM_config.inner_task, the labeler that gives forces.')
    task = load_module_from_string(path)
    return path, task, getattr(task, 'func', task)


def _step(QM_config):
    block = (QM_config or {}).get(SETTING)
    if not isinstance(block, dict) or set(block) != {'step'}:
        raise ValueError(f"finite_difference_hessian_task needs QM_config.{SETTING} = {{'step': ε}}, ε in Å.")
    step = block['step']
    if isinstance(step, bool) or not isinstance(step, (int, float)) or not np.isfinite(step) or step <= 0:
        raise ValueError(f'QM_config.{SETTING}.step must be a positive length in Å.')
    return float(step)


def inner_config(QM_config):
    """The inner labeler's own QM configuration."""
    return {key: value for key, value in (QM_config or {}).items() if key not in OWN_KEYS}


def validate_finite_difference_config(QM_config, master_config=None):
    """Check the settings, then the inner labeler's, on the properties it computes."""
    from alframework.tools.capabilities import validate_task_config

    _step(QM_config)
    _, task, _ = _inner(QM_config)
    properties = (master_config or {}).get('properties_list')
    if properties is not None:
        if hessian_form(properties) is None:
            raise ValueError('finite_difference_hessian_task labels Hessians, but properties_list stores none: add '
                             "'hessian', or 'hvp' with 'hvp_probes'.")
        if len(force_property_keys(properties)) != 1:
            raise ValueError('Finite-difference Hessians come from one force entry in properties_list, such as '
                             'forces or F0.')
        probe_settings(QM_config, properties)
    inner_master = dict(master_config or {})
    if properties is not None:
        inner_master['properties_list'] = without_hessian(properties)
    validate_task_config(task, inner_config(QM_config), inner_master)


def finite_difference_label_settings(QM_config):
    """The settings that change a label's meaning: the step, the probes, and the inner labeler's own."""
    from alframework.tools.capabilities import task_label_settings

    _, task, _ = _inner(QM_config)
    settings, explicit = task_label_settings(task, inner_config(QM_config))
    own = {'finite_difference_step': _step(QM_config)}
    if isinstance((QM_config or {}).get(PROBES), dict):
        block = QM_config[PROBES]
        own[PROBES] = {'count': block.get('count'), 'seed': block.get('seed', 0)}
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


def _call(function, molecules, QM_config, properties_list, task_inputs):
    parameters = inspect.signature(function).parameters
    inputs = {key: value for key, value in task_inputs.items() if key in parameters and value is not None}
    inputs.update(QM_config=inner_config(QM_config), properties_list=properties_list)
    if 'molecule_objects' in parameters:
        return list(function(molecule_objects=molecules, **inputs))
    return [function(molecule_object=molecule, **inputs) for molecule in molecules]


def label_with_finite_differences(molecule_object, QM_config, properties_list, **task_inputs):
    """Label one structure and its Hessian by central differences; see the module description."""
    if not isinstance(molecule_object, MoleculesObject):
        raise TypeError('molecule_object must be a MoleculesObject.')
    molecule_object.set_converged_flag(False)
    stage = 'configuration'
    try:
        step = _step(QM_config)
        path, _, function = _inner(QM_config)
        form = hessian_form(properties_list)
        inner_properties = without_hessian(properties_list)
        [force_key] = force_property_keys(inner_properties)
        atoms = molecule_object.get_atoms()
        settings = probe_settings(QM_config, properties_list)
        directions = probes(settings, len(atoms), molecule_object.get_moleculeid()) if form == 'projected' else None
        moves = displacements(len(atoms), form, step, directions)
        structures = []
        for name, displacement in [('center', None), *moves]:
            moved = atoms.copy()
            if displacement is not None:
                moved.positions = moved.positions + displacement
            structure = MoleculesObject(moved, molecule_object.get_moleculeid())
            structure.metadata = deepcopy(molecule_object.metadata)
            structures.append((name, structure))
        stage = 'labeling'
        labeled = _call(function, [structure for _, structure in structures], QM_config, inner_properties,
                        task_inputs)
        forces = {}
        for (name, _), result in zip(structures, labeled):
            if not result.check_convergence():
                stage = name
                molecule_object.update_metadata({key: result.metadata[key] for key in
                                                 ('qm_error', 'qm_error_type', 'labeling_error') if key in
                                                 result.metadata})
                raise RuntimeError(f'The {name} calculation failed.')
            forces[name] = np.asarray(result.get_results()[force_key], dtype=float)
        stage = 'differences'
        center = labeled[0]
        if form == 'projected':
            products = np.stack([(forces[f'probe-{j}-'] - forces[f'probe-{j}+']) / (2 * step)
                                 for j in range(len(directions))])
            hessian_labels = stored_products(products, directions)
        else:
            columns = [(forces[f'atom-{a}-{"xyz"[c]}-'] - forces[f'atom-{a}-{"xyz"[c]}+']) / (2 * step)
                       for a in range(len(atoms)) for c in range(3)]
            matrix = np.stack([column.reshape(-1) for column in columns], axis=1)  # [3N, 3N], column per move
            hessian_labels = labels_from_hessian(matrix, properties_list, QM_config, molecule_object.get_moleculeid())
        results = {**{key: center.get_results()[key] for key in inner_properties}, **hessian_labels}
        stage = 'validation'
        final = MoleculesObject(atoms.copy(), molecule_object.get_moleculeid())
        final.store_results(results)
        validate_label(final, properties_list)
    except Exception as error:
        molecule_object.update_metadata({'qm_error': f'{type(error).__name__}: {error}',
                                         'qm_error_type': type(error).__name__, 'qm_failed_stage': stage})
        return molecule_object
    molecule_object.store_results(results)
    molecule_object.update_metadata(deepcopy(center.metadata))
    molecule_object.metadata[LABEL_SOURCE] = {
        'labeler': 'finite_difference_hessian_task', 'inner_task': path, 'form': form, 'step': step,
        **({'probes': settings} if settings else {}),
        **({'inner_label_source': center.metadata[LABEL_SOURCE]} if LABEL_SOURCE in center.metadata else {})}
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

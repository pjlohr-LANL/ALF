"""Relax molecules on their own with the current models and report which species each becomes.

This is the sampler's part of checking new species with QM (:mod:`alframework.tools.species_checks`). It runs on the
sampler's executor with the ensemble the sampler configuration loads. The forces are the members' mean, without any
bias the sampler adds to its dynamics. The ensemble's curvature at the relaxed geometry then helps the QM part choose
its steps.
"""
import numpy as np

from alframework.ml_interfaces.ensemble_inference import structure_evaluator
from alframework.tools.gpu import sampling_device, use_device
from alframework.tools.qm_descent import positive_curvature
from alframework.tools.species import molecules
from alframework.tools.task_failure_cleanup import releases_memory_on_failure
from alframework.tools.task_timeline import timed

#: A relaxation that needs more optimizer steps than this hasn't converged.
MAX_STEPS = 500
#: Displacement for the curvature, in Å.
DISPLACEMENT = 0.01
#: Larger species get no curvature. It takes two evaluations per coordinate and a matrix that grows with the square.
MAX_CURVATURE_ATOMS = 200


@timed('sampler')
@releases_memory_on_failure
def relax_species(molecule_objects, sampler_config, model_path, current_model_id, bonding, force_tolerance,
                  labeled=(), gpus_per_node=None):
    """Relax each structure until the largest force on an atom is below ``force_tolerance``, in eV/Å, and estimate the
    ensemble's curvature there.

    Args:
        molecule_objects (list): MoleculesObject instances to relax, in place.
        sampler_config (dict): ``ase_calculator`` or ``batched_calculator`` with its options, and ``device``.
        model_path (str): Model path pattern from the master configuration.
        current_model_id (int): Model generation to relax with.
        bonding (dict): ``bond_scales`` and ``unbonded_elements`` for :func:`alframework.tools.species.molecules`.
        force_tolerance (float): Largest force left on an atom, in eV/Å.
        labeled (list): IDs of structures whose geometry came from QM forces. These stay where they are.
        gpus_per_node (int): GPU assignment cap when worker visibility is unmasked.

    Returns:
        (list): ``(structure, report)`` for each input. The report has ``converged``, the ``species`` in the relaxed
        structure and, if that is one converged molecule of up to ``MAX_CURVATURE_ATOMS`` atoms, the ``curvature``
        (:func:`alframework.tools.qm_descent.positive_curvature`). Or it has the ``error`` that stopped this structure.
    """
    from alframework.samplers.batched_mlmd import check_evaluator_state, worker_ensemble
    from alframework.tools.sampler_coordinator import apply_driver_threads

    apply_driver_threads(sampler_config)
    device = use_device(sampling_device(sampler_config, gpus_per_node))
    models = worker_ensemble(sampler_config, model_path.format(current_model_id) + '/', device)
    evaluator = structure_evaluator(models)
    relaxed = []
    for molecule in molecule_objects:
        try:
            check_evaluator_state(molecule, models)
            report = {'converged': True, 'species': [name for name, _ in molecules(molecule.get_atoms(), **bonding)]}
            if molecule.get_moleculeid() not in labeled:
                report = _relax(molecule, evaluator, bonding, force_tolerance)
            if report['converged'] and len(report['species']) == 1 and len(molecule.get_atoms()) <= MAX_CURVATURE_ATOMS:
                report['curvature'] = _curvature(molecule.get_atoms(), evaluator)
        except Exception as exc:
            report = {'error': f'{type(exc).__name__}: {exc}'}
        relaxed.append((molecule, report))
    return relaxed


def _relax(molecule, evaluator, bonding, force_tolerance):
    from ase.optimize import BFGS

    from alframework.samplers.engines.ase import _StateMeanCalculator

    atoms = molecule.get_atoms().copy()
    atoms.calc = _StateMeanCalculator(evaluator)
    # BFGS steps downhill even where the energy curves downward, as it can in a molecule cut from a hot frame. ASE's
    # LBFGS can climb to a maximum from there.
    converged = BFGS(atoms, logfile=None).run(fmax=force_tolerance, steps=MAX_STEPS)
    atoms.calc = None
    molecule.update_atoms(atoms)
    return {'converged': bool(converged), 'species': [name for name, _ in molecules(atoms, **bonding)]}


def _curvature(atoms, evaluator):
    """A curvature guess from central differences of the ensemble's mean forces, in single precision."""
    from alframework.samplers.engines.ase import _StateMeanCalculator

    atoms = atoms.copy()
    atoms.calc = _StateMeanCalculator(evaluator)
    hessian = np.empty((3 * len(atoms), 3 * len(atoms)))
    for row, (atom, axis) in zip(hessian, np.ndindex(len(atoms), 3)):
        place = atoms.positions[atom, axis]
        forces = []
        for side in (1, -1):
            atoms.positions[atom, axis] = place + side * DISPLACEMENT
            forces.append(atoms.get_forces())
        atoms.positions[atom, axis] = place
        row[:] = (forces[1] - forces[0]).ravel() / (2 * DISPLACEMENT)
    return positive_curvature(hessian).astype(np.float32)

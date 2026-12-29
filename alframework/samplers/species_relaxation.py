"""Relax molecules on their own with the current models and report which species each becomes.

This is the sampler's part of checking new species with QM (:mod:`alframework.tools.species_checks`). It runs on the
sampler's executor with the ensemble the sampler configuration loads. The forces are the members' mean, without any
bias the sampler adds to its dynamics.
"""
from alframework.ml_interfaces.ensemble_inference import structure_evaluator
from alframework.tools.gpu import sampling_device, use_device
from alframework.tools.species import molecules
from alframework.tools.task_failure_cleanup import releases_memory_on_failure
from alframework.tools.task_timeline import timed

#: A relaxation that needs more optimizer steps than this hasn't converged.
MAX_STEPS = 500


@timed('sampler')
@releases_memory_on_failure
def relax_species(molecule_objects, sampler_config, model_path, current_model_id, bonding, force_tolerance,
                  gpus_per_node=None):
    """Relax each structure until the largest force on an atom is below ``force_tolerance``, in eV/Å.

    Args:
        molecule_objects (list): MoleculesObject instances to relax, in place.
        sampler_config (dict): ``ase_calculator`` or ``batched_calculator`` with its options, and ``device``.
        model_path (str): Model path pattern from the master configuration.
        current_model_id (int): Model generation to relax with.
        bonding (dict): ``bond_scales`` and ``unbonded_elements`` for :func:`alframework.tools.species.molecules`.
        force_tolerance (float): Largest force left on an atom, in eV/Å.
        gpus_per_node (int): GPU assignment cap when worker visibility is unmasked.

    Returns:
        (list): ``(structure, report)`` for each input. The report has ``converged`` and the ``species`` in the relaxed
        structure, or the ``error`` that stopped this structure.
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
            report = _relax(molecule, evaluator, bonding, force_tolerance)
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

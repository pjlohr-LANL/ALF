"""Nudged elastic bands (NEB) for several reactions in one task.

This is the batched counterpart of :func:`alframework.samplers.reactive_sampler.reactive_sampling`. Both take structures
from :func:`alframework.builders.reactive_builder.load_reactive_task`, whose metadata holds a reaction's reactant,
transition state and product. In :func:`batched_reactive_task`, TorchSim optimizes every path of the task together on
one device, with the mean forces of a ``batched_calculator`` ensemble.

Each of up to ``max_iter`` rounds takes up to ``neb_steps`` optimizer steps and then scores every image, both ends
included, with the ``acquisition`` settings of the MLMD sampler. A path stops at the first round with an eligible image
and returns the one that ranks highest. A path can also stop without a candidate if it converges, reaches the
round limit or fails the distance check for every image in a round.

TorchSim is imported on the worker. The functions this module needs are newer than TorchSim's latest release, so
:func:`check_torchsim` looks for them and names the commit to install.
"""

import ast
import importlib.util
import time
from pathlib import Path

import numpy as np

from alframework.ml_interfaces.ensemble_inference import (add_observed_uncertainty, atomic_uncertainty_batch,
                                                          batched_uncertainty_observations, ensemble_statistics,
                                                          merge_uncertainty_observations)
from alframework.samplers.acquisition import (acquisition_settings, assess_frame, custom_terms, frame_id,
                                              require_members)
from alframework.samplers.batched_mlmd import (PEAK_SIGNALS, _validate_batched_calculator, check_evaluator_state,
                                               worker_ensemble)
from alframework.samplers.reactive_sampler import _unlabeled_copy
from alframework.tools.config import finite_float, integer
from alframework.tools.geometry import minimum_distance
from alframework.tools.gpu import sampling_device, use_device
from alframework.tools.molecules import MoleculesObject
from alframework.tools.sampler_coordinator import driver_settings, enabled_screens, state_settings
from alframework.tools.tasks import alf_task

#: The TorchSim commit ALF's ``neb`` extra installs. It can continue a path and start one with IDPP.
TORCHSIM_COMMIT = '63b82a1cf16080f94b7b4fe0f833ec5e1de57e53'
#: How a path starts: straight lines between its ends, or those relaxed on the image dependent pair potential.
INTERPOLATIONS = ('idpp', 'linear')
#: A path has converged once every atom's NEB force is below this, in eV/Å, as in the ASE reactive sampler.
FORCE_TOLERANCE = 0.04


def check_torchsim(required=True):
    """Raise unless the installed TorchSim's ``run_neb`` takes paths, which it can then continue.

    The development code keeps the last release's version number, so this reads the function's arguments. It reads them
    from the source, because the coordinator also calls this and shouldn't import PyTorch. Without ``required``,
    a missing package is no error, since the sampler workers can have their own environment.
    """
    # pip leaves an installed release in place, because the commit has the same version number.
    install = ('Install the tested revision with: python -m pip install --force-reinstall --no-deps '
               f'"torch-sim-atomistic @ git+https://github.com/TorchSim/torch-sim@{TORCHSIM_COMMIT}"')
    spec = importlib.util.find_spec('torch_sim')
    if spec is None or spec.origin is None:
        if required:
            raise ImportError('batched_reactive_task needs TorchSim in the sampler worker environment. Install ALF\'s '
                              '"neb" extra.')
        return
    source = Path(spec.origin).parent / 'workflows' / 'neb.py'
    tree = ast.parse(source.read_text()) if source.exists() else ast.Module(body=[], type_ignores=[])
    arguments = [node.args.args for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'run_neb']
    if not arguments or arguments[0][0].arg != 'bands':
        raise ImportError(f'The TorchSim at {source.parents[1]} can\'t continue NEB paths, which batched_reactive_task '
                          f'needs. {install}')


def path_settings(config):
    """Return the validated path settings of a sampler configuration."""
    if config.get('batched_calculator') is None:
        raise ValueError('batched_reactive_task requires batched_calculator, a loader such as '
                         'alframework.ml_interfaces.hippynn.load_hippynn_batched_ensemble.')
    engine = driver_settings(config)['engine']
    if engine != 'torchsim':
        raise ValueError(f"batched_reactive_task runs with driver.engine 'torchsim'. Received {engine!r}.")
    if 'dimer' in str(config.get('reactive_sampling_method', '')).lower():
        raise ValueError(f"reactive_sampling_method {config['reactive_sampling_method']!r} asks for a dimer search, "
                         'which batched_reactive_task does not run. Remove it, or use '
                         'alframework.samplers.reactive_sampler.reactive_sampling.')
    if config.get('Fmmult', 3) != 3:
        raise ValueError(f"batched_reactive_task compares the largest force spread with 3 times Fscut. Remove Fmmult "
                         f"({config['Fmmult']!r}), or choose the terms in acquisition.eligibility.")
    if state_settings(config) is not None:
        raise ValueError('batched_reactive_task samples ground-state reactions. Remove the excited-state settings.')
    unread = [key for key in ('MLMD_calculator_options', 'sampling_windows') if config.get(key)]
    unused = enabled_screens(config) + unread
    if unused:
        raise ValueError(f'batched_reactive_task does not apply {", ".join(unused)}. Remove the setting, or sample '
                         'with alframework.samplers.batched_mlmd.mlmd_trajectories_task.')
    acquisition = acquisition_settings(config)
    mode = acquisition['selection']['mode']
    if mode != 'first_trigger' or 'force_atoms' in acquisition:
        received = f"selection.mode {mode!r}" if mode != 'first_trigger' else 'force_atoms'
        raise ValueError(f"batched_reactive_task returns one image per path, with acquisition.selection.mode "
                         f"'first_trigger' and without acquisition.force_atoms. Received {received}.")
    through_ts = config.get('neb_through_ts', False)
    if not isinstance(through_ts, bool):
        raise ValueError(f'neb_through_ts must be true or false. Received {through_ts!r}.')
    interpolation = config.get('neb_interpolation', 'idpp')
    if interpolation not in INTERPOLATIONS:
        raise ValueError(f'neb_interpolation must be one of {INTERPOLATIONS}. Received {interpolation!r}.')
    # Through the transition state, it is one of the images, with at least one on each side.
    settings = {key: integer(config.get(key), key, minimum=minimum)
                for key, minimum in (('N_neb', 3 if through_ts else 1), ('neb_steps', 1), ('max_iter', 1))}
    distcut = config.get('distcut')
    if distcut is not None:
        distcut = finite_float(distcut, 'distcut', positive=True, unit='in angstroms')
    return dict(settings, through_ts=through_ts, interpolation=interpolation, distcut=distcut, acquisition=acquisition)


def _validate(config, master_config=None):
    path_settings(config)
    _validate_batched_calculator(config, master_config)
    check_torchsim(required=False)


@alf_task('sampler', validate_config=_validate)
def batched_reactive_task(molecule_objects, sampler_config, model_path, current_model_id, gpus_per_node=None):
    """Optimize reaction paths together and select at most one image per path for labeling.

    Args:
        molecule_objects (list): Structures from ``load_reactive_task``.
        sampler_config (dict): ``batched_calculator``, ``driver``, ``batching``, ``N_neb``, ``neb_steps``,
            ``max_iter``, the ``acquisition`` settings with their cutoffs, and the optional ``neb_interpolation``,
            ``neb_through_ts``, ``distcut`` and ``device``.
        model_path (str): Model path pattern from the master configuration.
        current_model_id (int): Model generation to sample with.
        gpus_per_node (int): GPU assignment cap when worker visibility is unmasked.

    Returns:
        (list): One MoleculesObject per input. ``atoms`` is the image to label, or ``None``.
    """
    settings = path_settings(sampler_config)
    check_torchsim()
    device = sampling_device(sampler_config, gpus_per_node)
    use_device(device)
    models = worker_ensemble(sampler_config, model_path.format(current_model_id) + '/', device)
    return sample_paths(list(molecule_objects), models, sampler_config, settings, device)


def sample_paths(molecules, evaluator, sampler_config, settings, device):
    """Run :func:`batched_reactive_task` with a loaded ensemble."""
    from alframework.ml_interfaces.torchsim_ensemble import ensemble_mean_model
    from torch_sim.workflows.neb import run_neb

    require_members(evaluator, sampler_config)
    needed = {'reactant', 'product'} | ({'ts'} if settings['through_ts'] else set())
    for molecule in molecules:
        missing = needed - molecule.get_metadata().keys()
        if missing:
            raise ValueError(f'{molecule.get_moleculeid()} has no {sorted(missing)} in its metadata. Build structures '
                             'with alframework.builders.reactive_builder.load_reactive_task.')
        check_evaluator_state(molecule, evaluator)
        _check_info_state(molecule, evaluator)
    started = time.time()
    model = ensemble_mean_model(evaluator, device)
    n_images = settings['N_neb'] + 2
    records = [dict(rounds=0, outcome=None, converged=False, peaks={}, image=None) for _ in molecules]

    def finish(index, outcome):
        records[index].update(outcome=outcome, finished_at=time.time())

    def fail(index, exc):
        # Keep the message only. The exception's traceback would hold on to the batch's tensors.
        records[index]['error'] = f'{type(exc).__name__}: {exc}'
        finish(index, 'failed')

    def run(call, indices):
        """Apply ``call`` to the paths together, or to each alone when that fails, so one can't stop the others."""
        try:
            return call(indices) if indices else {}
        except Exception as exc:
            if len(indices) == 1:
                fail(indices[0], exc)
                return {}
        return {index: value for alone in indices for index, value in run(call, [alone]).items()}

    def interpolate(indices):
        return _initial_paths([molecules[index] for index in indices], indices, settings, model)

    def optimize(indices):
        paths = _joined([bands[index] for index in indices], n_images)
        paths = run_neb(paths, model, max_steps=settings['neb_steps'], force_tol=FORCE_TOLERANCE)
        # The state holds the NEB forces, which are zero at the ends.
        forces = paths.forces.norm(dim=1).split(paths.n_atoms_per_system.view(-1, n_images).sum(1).tolist())
        converged = [bool(force.max() < FORCE_TOLERANCE) for force in forces]
        return dict(zip(indices, zip(_separated(paths, n_images), converged, strict=True), strict=True))

    def score(indices):
        rows = _score(evaluator, _joined([bands[index] for index in indices], n_images))
        return {index: rows[row * n_images:(row + 1) * n_images] for row, index in enumerate(indices)}

    for index, molecule in enumerate(molecules):
        # Some neighbor searches crash on such an end, and others ignore its atoms until the path is scored.
        broken = sorted(key for key in needed if not np.isfinite(molecule.get_metadata()[key].positions).all())
        if broken:
            fail(index, ValueError(f"The atom positions of the reaction's {' and '.join(broken)} are not finite."))
    bands = run(interpolate, [index for index, record in enumerate(records) if record['outcome'] is None])
    for _ in range(settings['max_iter']):
        optimized = run(optimize, list(bands))
        bands = {index: band for index, (band, _) in optimized.items()}
        for index, rows in run(score, list(bands)).items():
            record = records[index]
            record['rounds'] += 1
            record['converged'] = optimized[index][1]
            try:
                outcome = _choose_image(record, molecules[index], rows, sampler_config, settings)
            except Exception as exc:
                fail(index, exc)
                continue
            if outcome is not None or record['converged']:
                finish(index, outcome or 'completed')
        bands = {index: band for index, band in bands.items() if records[index]['outcome'] is None}
        if not bands:
            break
    for index in bands:
        finish(index, 'completed')
    if all(record['outcome'] == 'failed' for record in records):
        # Something other than one bad reaction, such as an element the model doesn't know. Fail the task, so that ALF
        # reports it.
        raise RuntimeError(f"Every path of this task failed. {molecules[0].get_moleculeid()}: {records[0]['error']}")
    for molecule, record in zip(molecules, records, strict=True):
        _update_molecule(molecule, record, started, settings)
    return molecules


def _check_info_state(molecule, evaluator):
    """Compare the charge and multiplicity in the reactant's ``info``, where reaction files put them."""
    reactant = molecule.get_metadata()['reactant']
    stated = MoleculesObject(reactant, molecule.get_moleculeid())
    stated.update_metadata({key: reactant.info[key] for key in ('charge', 'mult') if key in reactant.info})
    check_evaluator_state(stated, evaluator)


def _ends(molecules, key, model):
    """One end of every path as a TorchSim state. It reads the geometry and constraints alone."""
    from ase import Atoms
    from torch_sim.state import initialize_state

    structures = [molecule.get_metadata()[key] for molecule in molecules]
    return initialize_state([Atoms(numbers=atoms.numbers, positions=atoms.positions, cell=atoms.cell, pbc=atoms.pbc,
                                   constraint=atoms.constraints) for atoms in structures], model.device, model.dtype)


def _initial_paths(molecules, indices, settings, model):
    """Interpolate every path, through the transition state if asked. Return one state per path, by index."""
    from torch_sim.workflows.neb import interpolate_path

    def between(start, end, n):
        return _separated(interpolate_path(start, end, n, interpolation=settings['interpolation']), n + 2)

    reactants, products = _ends(molecules, 'reactant', model), _ends(molecules, 'product', model)
    if not settings['through_ts']:
        return dict(zip(indices, between(reactants, products, settings['N_neb']), strict=True))
    from torch_sim.state import concatenate_states

    before = (settings['N_neb'] - 1) // 2
    first = between(reactants, _ends(molecules, 'ts', model), before)
    # The second half starts at the transition state as the first half placed it: its closest periodic image.
    second = between(concatenate_states([half[-1:] for half in first]), products, settings['N_neb'] - 1 - before)
    return {index: concatenate_states([start, end[1:]])
            for index, start, end in zip(indices, first, second, strict=True)}


def _separated(paths, n_images):
    """One plain state per path, without the optimizer's variables."""
    from torch_sim.state import SimState

    paths = SimState.from_state(paths, group_idx=None)
    return [paths[start:start + n_images] for start in range(0, paths.n_systems, n_images)]


def _joined(bands, n_images):
    """One state of every path, whose images share a group."""
    import torch
    from torch_sim.state import concatenate_states

    paths = concatenate_states(bands)
    paths.group_idx = torch.arange(len(bands), device=paths.device).repeat_interleave(n_images)
    return paths


def _score(evaluator, state):
    """Return each structure's ``(signals, atomic uncertainty, positions)`` from the unbiased member predictions."""
    from alframework.ml_interfaces.torchsim_ensemble import evaluate_state

    energies, forces = evaluate_state(evaluator, state)
    counts = state.n_atoms_per_system.tolist()
    prediction = dict(energies=energies.cpu().numpy(),
                      forces=[part.cpu().numpy() for part in forces.split(counts, dim=1)],
                      uncertainty=getattr(evaluator, 'last_uncertainty', None),
                      atomic_uncertainty=atomic_uncertainty_batch(getattr(evaluator, 'last_atomic_uncertainty', None),
                                                                  counts))
    cells, pbc = state.cell.transpose(-1, -2), state.pbc[0]
    if callable(getattr(evaluator, 'observe_uncertainty_batch', None)):
        observed = batched_uncertainty_observations(evaluator, state.atomic_numbers, state.positions, cells, pbc,
                                                    counts, energies, forces)
        merge_uncertainty_observations(prediction, observed, counts)
    else:
        add_observed_uncertainty(prediction, evaluator, (
            (numbers, positions, cell, pbc) for numbers, positions, cell in
            zip(state.atomic_numbers.split(counts), state.positions.split(counts), cells, strict=True)))
    atomic = prediction['atomic_uncertainty'] or [None] * len(counts)
    positions = [part.cpu().numpy() for part in state.positions.split(counts)]
    return list(zip(ensemble_statistics(prediction), atomic, positions, strict=True))


def _choose_image(record, molecule, rows, sampler_config, settings):
    """Assess one round's images, ordered from the reactant, and record the eligible one that ranks highest.

    Returns the path's outcome, or ``None`` when it has no image to label yet.
    """
    metadata, distcut = molecule.get_metadata(), settings['distcut']
    # The time and distance rules of MD trajectories don't apply, except for a distcut the run sets.
    config = dict(sampler_config, min_time=0, distcut=distcut or 0)
    own = {term['uncertainty'] for term in custom_terms(sampler_config).values()}
    record['energies'] = [signals['energy'] for signals, _, _ in rows]
    contacts, best = 0, None
    for image, (signals, atomic, positions) in enumerate(rows):
        # Images take everything but their positions from the reactant, as in the ASE reactive sampler.
        atoms = metadata['product' if image == len(rows) - 1 else 'reactant'].copy()
        atoms.set_positions(positions, apply_constraint=False)
        distance = minimum_distance(atoms)
        decision = assess_frame(signals, distance, 0., config, settings['acquisition'], step=record['rounds'],
                                trajectory_id=f'{molecule.get_moleculeid()}:image-{image}')
        for key in own.union(PEAK_SIGNALS) & signals.keys():
            record['peaks'][key] = max(signals[key], record['peaks'].get(key, signals[key]))
        contacts += decision['outcome'] == 'rejected'
        if decision['outcome'] == 'eligible' and (
                best is None or decision['ranking_score'] > best['decision']['ranking_score']):
            best = dict(image=image, atoms=atoms, signals=signals, decision=decision, atomic=atomic, distance=distance)
    record['image'] = best
    return 'eligible' if best else 'rejected' if contacts == len(rows) else None


def _update_molecule(molecule, record, started, settings):
    """Record what happened to a path, under the MLMD sampler's names where they mean the same."""
    best, outcome = record['image'] or {}, record['outcome']
    signals, decision = best.get('signals') or {}, best.get('decision') or {}
    metadata = {
        **{key: signals.get(key) for key in ('Es', 'Fs', 'Fsmax', 'Fsrms')}, **signals,
        **{f'peak_{key}': record['peaks'].get(key) for key in PEAK_SIGNALS},
        **{key: decision.get(key) for key in ('Ecrit', 'Fcrit', 'Fmcrit', 'distcrit')},
        **{key: decision[key] for key in ('ranking_score', 'acquisition_trigger_flags', 'acquisition_cutoffs',
                                          'acquisition_score_terms') if key in decision},
        'distcrit': decision.get('distcrit', outcome == 'rejected'), 'distmin': best.get('distance'),
        'trajectory_outcome': outcome, 'acquisition_strategy': settings['acquisition']['strategy'],
        'realtime_simulation': record['finished_at'] - started, 'step': record['rounds'],
        'frame_id': frame_id(molecule.get_moleculeid(), record['rounds']),
        # Counted from the reactant, which is image 0.
        'neb_image': best.get('image'), 'neb_rounds': record['rounds'], 'neb_converged': record['converged'],
        'neb_energies_eV': record.get('energies')}
    own = {name: peak for name, peak in record['peaks'].items() if name not in PEAK_SIGNALS}
    if own:
        metadata['max_uncertainty'] = own
    if best.get('atomic'):
        metadata['atomic_uncertainty'] = {name: values.copy() for name, values in best['atomic'].items()}
    if 'error' in record:
        metadata['sampling_error'] = record['error']
    atoms = None
    if best:
        atoms = _unlabeled_copy(best['atoms'])
        metadata.update(chemical_symbols=atoms.get_chemical_symbols(), positions=atoms.get_positions(),
                        cell=atoms.get_cell())
    molecule.update_metadata(metadata)
    molecule.update_atoms(atoms)

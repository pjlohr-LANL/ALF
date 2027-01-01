"""Checking new species with QM (``species_tracking.confirm``): which species are chosen, what the model relaxes, how
the QM forces settle a check, and what a restart keeps.

The model is ``fakes.PairSpringCalculator``, which holds every pair of atoms 1.2 angstroms apart. That keeps the bonds
of N2 and water and breaks H2. QM results are fixed, or come from springs of another length where a test follows them.
One test runs the checks through the real coordinator loop.
"""
import json

import numpy as np
import pytest
from ase import Atoms
from ase.build import molecule
from ase.io import read, write
from parsl import python_app

from alframework.qm_interfaces.ase.kpoints import spacing_kpoints
from alframework.samplers.batched_mlmd import mlmd_trajectories_task
from alframework.samplers.mlmd_sampling import simple_mlmd_sampling_task
from alframework.samplers.species_relaxation import relax_species
from alframework.tools.labeling_coordinator import LabelingCoordinator
from alframework.tools.label_parts import HDF5HeldLabels
from alframework.tools.restarts import HeldLabels
from alframework.tools.molecules import MoleculesObject
from alframework.tools.sampler_coordinator import SamplerCoordinator
from alframework.tools.species import BOND_SCALES, molecules
from alframework.tools.species_checks import confirm_settings
from tests.helpers.driver import MODEL_PATTERN, fixed_label, loaded_parsl, run_alf_driver, stored_ids
from tests.helpers.fakes import PairSpringCalculator
from tests.helpers.labels import PROPERTIES

#: Geometries for isolated and mixed frames.
CO, ETHANOL, H2, N2, O2, OH, WATER = (molecule(name) for name in ('CO', 'CH3CH2OH', 'H2', 'N2', 'O2', 'OH', 'H2O'))
#: CPU sampler using the pair springs.
SAMPLER = {'Escut': 1.0, 'Fscut': 1.0, 'device': 'cpu', 'ase_calculator': 'tests.helpers.fakes.load_spring_ensemble'}
#: Default bond detection for the isolated molecule.
BONDING = {'bond_scales': list(BOND_SCALES), 'unbonded_elements': []}
#: Equilibrium bond length in Å.
SPRING = 1.2


def name_of(atoms):
    [(name, _)] = molecules(atoms)
    return name


def box(*parts, length=None, pbc=True):
    """The parts in one frame, 6 angstroms apart, in a cubic cell when ``length`` is given."""
    atoms = Atoms(cell=length and [length] * 3, pbc=length is not None and pbc)
    for number, part in enumerate(parts):
        part = part.copy()
        part.positions += [6.0 * number, 0.0, 0.0] - part.positions.mean(axis=0)
        atoms += part
    return atoms


@pytest.fixture
def executor(tmp_path_factory):
    with loaded_parsl(tmp_path_factory.mktemp('parsl'), 'alf_sampler_executor') as dfk:
        yield dfk


class Run:
    """A sampler coordinator that has recorded ``frames``, and the QM results a test gives it."""

    def __init__(self, directory, dfk, frames=(), sampler=SAMPLER, properties=PROPERTIES, master=None,
                 held=None, **confirm):
        self.directory, self.dfk, self.sampler = directory, dfk, sampler
        self.coordinator = SamplerCoordinator(
            mlmd_trajectories_task, 'sampler', sampler,
            {'species_tracking': {'directory': str(directory), 'confirm': confirm}, 'properties_list': properties,
             **(master or {})})
        self.held = held if held is not None else HeldLabels(directory / 'held', properties=properties)
        self.coordinator.species_checks.resume(self.held)
        self.record(frames)

    def record(self, frames):
        self.coordinator.harvest([MoleculesObject(frame, f'mol-0000-{number:010d}')
                                  for number, frame in enumerate(frames)])

    def _pass(self, model):
        return self.coordinator.species_to_label([{'sampler_config': self.sampler}, {
            'model_path': 'model-{:04d}', 'gpus_per_node': 0, 'current_model_id': model}])

    def relaxed(self, model):
        """What goes to QM with ``model``, once its relaxations have finished."""
        structures = self._pass(model)
        for task in list(self.dfk.tasks.values()):
            task['app_fu'].exception()
        return structures + self._pass(model)

    def label(self, structures, force=0.0, energy=-1.0):
        """Return the structures from QM with ``force`` along z on their first atom."""
        for structure in structures:
            forces = np.zeros((len(structure.get_atoms()), 3))
            forces[0, 2] = force
            structure.store_results({'energy': energy, 'forces': forces})
            structure.set_converged_flag(True)
        self.store(structures)

    def fail(self, structure):
        """Return the structure from QM without convergence."""
        structure.set_converged_flag(False)
        structure.update_metadata({'qm_error': 'SCF did not converge'})
        self.store([structure])

    def follow(self, model, surface, most=30):
        """Label what the checks ask for with ``surface``, an ASE calculator, until they ask for nothing more. Returns
        the labeled structures in order."""
        labeled = []
        while structures := self.relaxed(model):
            for structure in structures:
                surface.calculate(structure.get_atoms())
                structure.store_results(dict(surface.results))
                structure.set_converged_flag(True)
            self.store(structures)
            labeled += structures
            assert len(labeled) <= most
        return labeled

    def store(self, structures):
        with self.coordinator.check_species_labels(structures):
            self.held.hold(structures)

    @property
    def checks(self):
        return json.loads((self.directory / 'species_checks.json').read_text())

    def outcomes(self, atoms):
        return [(check['model'], check['outcome']) for check in self.checks.get(name_of(atoms), [])]

    def confirmed(self):
        path = self.directory / 'confirmed_species.xyz'
        return read(path, ':') if path.exists() else []


def formulas(structures):
    return [structure.get_atoms().get_chemical_formula() for structure in structures]


@pytest.mark.integration
@pytest.mark.science
def test_a_species_is_confirmed_when_qm_forces_are_small_at_the_geometry_the_model_relaxed(tmp_path, executor):
    # QM reports hartree and hartree/angstrom here, which properties_list converts.
    properties = {'energy': ['energy', 'system', 27.0], 'forces': ['forces', 'atomic', 27.0]}
    run = Run(tmp_path, executor, [box(N2, H2, Atoms('O')), box(N2, WATER)], properties=properties, max_qm_per_check=1)
    structures = run.relaxed(1)
    assert sorted(formulas(structures)) == ['H2O', 'N2']  # H2 broke up, and O has no bonds.
    nitrogen, water = sorted(structures, key=len)
    assert nitrogen.get_moleculeid() == f'mol-0001-species-{name_of(N2)}'
    assert nitrogen.get_metadata()['charge'] == 0 and nitrogen.get_metadata()['mult'] == 1
    for structure in structures:
        distances = structure.get_atoms().get_all_distances()
        assert distances[np.triu_indices(len(distances), 1)] == pytest.approx(SPRING, abs=0.02)
        assert not structure.get_atoms().pbc.any() and structure.get_atoms().calc is None

    run.label([water], force=-0.1 / 27 * 1.01)
    run.label([nitrogen], force=-0.1 / 27 * 0.99, energy=-4.0)
    (hydrogen,), (broken,) = {name for name, _ in molecules(Atoms('H'))}, run.checks[name_of(H2)]
    assert broken == {'model': 1, 'outcome': 'changed', 'charge': 0, 'mult': 1,
                      'max_force_eV_A': 0.1, 'qm_calls': 0, 'became': [hydrogen] * 2}
    assert run.outcomes(WATER) == [(1, 'large_force')] and run.outcomes(N2) == [(1, 'confirmed')]
    [saved] = run.confirmed()
    assert saved.info['species'] == name_of(N2) and saved.info['molecule_id'] == nitrogen.get_moleculeid()
    assert (saved.info['charge'], saved.info['mult']) == (0, 1)
    assert saved.info['qm_energy_eV'] == pytest.approx(-108.0)
    assert saved.info['qm_max_force_eV_A'] == pytest.approx(0.099)
    assert saved.get_distance(0, 1) == pytest.approx(SPRING, abs=0.02)


@pytest.mark.integration
def test_a_species_is_checked_once_per_model_until_it_is_confirmed_or_out_of_checks(tmp_path, executor):
    run = Run(tmp_path, executor, [box(N2, CO)], max_checks_per_species=2, max_qm_per_check=1)
    run.label(run.relaxed(0), force=1.0)
    assert run.relaxed(0) == []
    carbon_monoxide, nitrogen = sorted(run.relaxed(1), key=lambda structure: formulas([structure]))
    run.label([nitrogen], force=0.0)
    run.label([carbon_monoxide], force=1.0)
    assert run.relaxed(2) == []
    assert run.outcomes(N2) == [(0, 'large_force'), (1, 'confirmed')]
    assert run.outcomes(CO) == [(0, 'large_force'), (1, 'large_force')]


@pytest.mark.integration
@pytest.mark.science
def test_a_check_follows_the_qm_forces_from_the_models_geometry_to_the_qm_geometry(tmp_path, executor):
    # QM's bonds are shorter than the model's. Where the model ends, its forces are far above the limit.
    run = Run(tmp_path, executor, [box(N2, OH)], max_force_eV_A=0.05)
    labeled = run.follow(0, PairSpringCalculator(25.0, 1.05))
    assert len(labeled) < 20 and run.held.converged() == len(labeled)  # Every label is there to train on.
    for species, mult in ((N2, 1), (OH, 2)):
        steps = [structure for structure in labeled if structure.get_moleculeid().endswith(name_of(species))]
        first, *others = [structure.get_moleculeid() for structure in steps]
        assert first == f'mol-0000-species-{name_of(species)}'
        assert others == [f'mol-0000-step-{step}-species-{name_of(species)}' for step in range(2, len(steps) + 1)]
        energies = [structure.get_results()['energy'] for structure in steps]
        assert len(steps) > 2 and np.all(np.diff(energies) < 0)
        assert steps[0].get_atoms().get_distance(0, 1) == pytest.approx(SPRING, abs=0.02)
        [check] = run.checks[name_of(species)]
        assert (check['outcome'], check['qm_calls'], check['mult']) == ('confirmed', len(steps), mult)
        assert 'forces' not in check
    for saved in run.confirmed():
        assert saved.get_distance(0, 1) == pytest.approx(1.05, abs=0.001)
        assert saved.info['qm_max_force_eV_A'] <= 0.05


@pytest.mark.integration
@pytest.mark.science
def test_a_species_that_qm_takes_apart_is_changed_and_later_models_start_over(tmp_path, executor):
    run = Run(tmp_path, executor, [box(N2)])
    labeled = run.follow(0, PairSpringCalculator(5.0, 2.5))
    [check] = run.checks[name_of(N2)]
    assert check['outcome'] == 'changed' and check['qm_calls'] == len(labeled) > 1
    assert check['became'] != [name_of(N2)] and 'geometry' not in check and not run.confirmed()
    [again] = run.relaxed(1)
    assert again.get_atoms().get_distance(0, 1) == pytest.approx(SPRING, abs=0.02)


@pytest.mark.integration
@pytest.mark.science
def test_the_next_model_goes_on_from_the_geometry_where_a_check_reached_its_limit(tmp_path, executor):
    run = Run(tmp_path, executor, [box(N2)], max_qm_per_check=2)
    surface, lengths = PairSpringCalculator(10.0, 1.6), []
    for model in range(3):
        lengths += [structure.get_atoms().get_distance(0, 1) for structure in run.follow(model, surface)]
    # No geometry is labeled twice, and no model takes the molecule back to its own geometry.
    assert lengths[0] == pytest.approx(SPRING, abs=0.02) and np.all(np.diff(lengths) > 0.01)
    *limited, last = run.checks[name_of(N2)]
    assert [(check['outcome'], check['qm_calls']) for check in limited] == [('large_force', 2)] * len(limited)
    assert limited and last['outcome'] == 'confirmed' and lengths[-1] == pytest.approx(1.6, abs=0.01)
    assert not any('geometry' in check for check in limited)  # Only the last one can be continued.


@pytest.mark.integration
@pytest.mark.science
@pytest.mark.parametrize('stop', ['waiting for QM', 'holding the label'])
def test_a_restart_goes_on_with_an_unfinished_check_as_the_same_check(tmp_path, executor, stop):
    # QM's bond is so much longer that both steps toward it reach the largest step.
    surface, limits = PairSpringCalculator(10.0, 1.6), dict(max_checks_per_species=1)
    run = Run(tmp_path, executor, [box(N2)], **limits)
    lengths = []
    for _ in range(2):
        [structure] = run.relaxed(0)
        surface.calculate(structure.get_atoms())
        structure.store_results(dict(surface.results))
        structure.set_converged_flag(True)
        lengths.append(structure.get_atoms().get_distance(0, 1))
        if stop == 'holding the label' and len(lengths) == 2:
            with pytest.raises(KeyboardInterrupt):
                with run.coordinator.check_species_labels([structure]):
                    raise KeyboardInterrupt
        else:
            run.store([structure])
    run.coordinator.write_species(final=True)
    assert run.outcomes(N2) == [(0, 'pending' if stop == 'holding the label' else 'running')]
    restarted = Run(tmp_path, executor, **limits)
    later = restarted.follow(0, surface)
    lengths += [structure.get_atoms().get_distance(0, 1) for structure in later]
    assert lengths == pytest.approx([1.2, 1.4, 1.6], abs=0.01)
    assert [structure.get_moleculeid() for structure in later] == [f'mol-0000-step-3-species-{name_of(N2)}']
    [check] = restarted.checks[name_of(N2)]
    assert (check['outcome'], check['qm_calls']) == ('confirmed', 3)


@pytest.mark.integration
def test_a_restart_repeats_a_small_force_label_that_was_never_held(tmp_path, executor):
    run = Run(tmp_path, executor, [box(N2)])
    [lost] = run.relaxed(0)
    with pytest.raises(KeyboardInterrupt):
        with run.coordinator.check_species_labels([fixed_label(lost)]):
            raise KeyboardInterrupt
    run.coordinator.write_species(final=True)
    restarted = Run(tmp_path, executor)
    assert restarted.confirmed() == []
    [again] = restarted.relaxed(1)
    assert again.get_atoms().positions.tolist() == lost.get_atoms().positions.tolist()
    restarted.label([again])
    assert restarted.outcomes(N2) == [(1, 'confirmed')]


@pytest.mark.integration
@pytest.mark.parametrize('listed', [False, True])
def test_a_singlet_that_does_not_converge_goes_on_as_a_triplet_unless_its_state_is_listed(tmp_path, executor, listed):
    run = Run(tmp_path, executor, [box(N2)], states={'N2': {'mult': 1}} if listed else {})
    [singlet] = run.relaxed(0)
    run.fail(singlet)
    if listed:
        assert run.relaxed(0) == [] and run.outcomes(N2) == [(0, 'failed')]
        return
    [triplet] = run.relaxed(0)
    assert triplet.get_metadata()['mult'] == triplet.get_atoms().info['mult'] == 3
    assert triplet.get_atoms().positions.tolist() == singlet.get_atoms().positions.tolist()
    run.label([triplet])
    [saved] = run.confirmed()
    [check] = run.checks[name_of(N2)]
    assert (check['outcome'], check['mult'], check['qm_calls'], saved.info['mult']) == ('confirmed', 3, 2, 3)
    run.coordinator.write_species(final=True)
    assert not Run(tmp_path, executor).relaxed(1)
    with pytest.raises(ValueError, match='requests .*previously checked with'):
        Run(tmp_path, executor, states={'N2': {'mult': 1}})

    # With no state left to try, the check has failed.
    run = Run(tmp_path / 'neither', executor, [box(N2)])
    for mult in (1, 3):
        [structure] = run.relaxed(0)
        assert structure.get_metadata()['mult'] == mult
        run.fail(structure)
    assert run.relaxed(0) == [] and run.checks[name_of(N2)][0]['error'] == 'SCF did not converge'

    # The triplet counts toward the same limit.
    run = Run(tmp_path / 'limit', executor, [box(N2)], max_qm_per_check=1)
    run.fail(*run.relaxed(0))
    assert run.relaxed(0) == [] and run.outcomes(N2) == [(0, 'failed')]


@pytest.mark.integration
def test_a_triplets_steps_do_not_depend_on_the_singlets_forces(tmp_path, executor):
    steps = []
    for force in (50.0, 100.0):  # Both give the longest step allowed, and so the same geometry.
        run = Run(tmp_path / str(force), executor, [box(N2)])
        run.label(run.relaxed(0), force)
        run.fail(*run.relaxed(0))
        [triplet] = run.relaxed(0)
        assert triplet.get_metadata()['mult'] == 3
        run.label([triplet], 0.15)
        [following] = run.relaxed(0)
        steps.append(following.get_atoms().positions - triplet.get_atoms().positions)
    assert np.abs(steps[0]).max() > 0.01 and steps[1] == pytest.approx(steps[0], abs=1e-6)


@pytest.mark.integration
def test_the_most_common_species_take_the_checks_of_each_model_first(tmp_path, executor):
    run = Run(tmp_path, executor, [box(WATER, ETHANOL, N2), box(ETHANOL, N2), box(N2)], max_checks_per_model=1)
    first = run.relaxed(0)
    assert formulas(first) == ['N2']
    run.label(first)
    # The limit still holds in a process that starts again with the same model.
    assert Run(tmp_path, executor, max_checks_per_model=1).relaxed(0) == []
    assert Run(tmp_path, executor, max_checks_per_model=2).relaxed(0) == []  # ethanol breaks up in this model
    assert run.outcomes(ETHANOL) == [(0, 'changed')]


@pytest.mark.integration
def test_a_restart_keeps_finished_checks_and_repeats_the_unfinished_ones(tmp_path, executor):
    run = Run(tmp_path, executor, [box(N2, WATER)])
    nitrogen, water = sorted(run.relaxed(0), key=len)
    run.label([nitrogen])
    run.coordinator.write_species(final=True)
    restarted = Run(tmp_path, executor)
    [again] = restarted.relaxed(0)
    assert again.get_moleculeid() == water.get_moleculeid()
    restarted.label([again])
    assert [atoms.info['species'] for atoms in restarted.confirmed()] == [name_of(N2), name_of(WATER)]

    (tmp_path / 'species_checks.json').write_text('{"H2O-1": [{"model": 0}]}')
    with pytest.raises(ValueError, match='cannot read .*species_checks.json .*Move species_checks.json and'):
        Run(tmp_path, executor)


@pytest.mark.integration
def test_a_pending_species_check_reserves_its_place_until_the_label_arrives(tmp_path, executor):
    run = Run(tmp_path, executor, [box(N2)], max_checks_per_species=1, max_qm_per_check=1)
    late = run.relaxed(0)
    assert len(late) == 1
    for model in (1, 2, 3):
        assert run.relaxed(model) == []
    run.label(late, force=1.0)
    assert run.outcomes(N2) == [(0, 'large_force')] and run.relaxed(4) == []
    run.label([MoleculesObject(N2.copy(), 'mol-0002-0000000005')])
    assert len(run.outcomes(N2)) == 1


@pytest.mark.integration
@pytest.mark.parametrize('batched', [False, True])
def test_a_failed_qm_task_or_an_omitted_result_releases_the_species_check(tmp_path, executor, batched):
    @python_app(executors=['alf_sampler_executor'])
    def single(molecule_object):
        raise RuntimeError('no QM result')

    @python_app(executors=['alf_sampler_executor'])
    def batch(molecule_objects):
        return [fixed_label(molecule_objects[1])]

    run = Run(tmp_path, executor, [box(N2, WATER) if batched else box(N2)])
    config = {'batching': {'mode': 'native', 'batch_size': 2}} if batched else {}
    labeling = LabelingCoordinator(batch if batched else single, 'qm', config)
    labeling.queue.on_harvested_inputs = run.coordinator.species_checks.harvested
    for structure in sorted(run.relaxed(0), key=len):
        labeling.submit(structure, [])
    labeling.submit_ready([], flush=True)
    for task in list(executor.tasks.values()):
        task['app_fu'].exception()
    labels, failed = labeling.queue.get_task_results()
    assert failed == int(not batched)
    run.store(labels)
    assert run.outcomes(N2) == [(0, 'failed')]
    if batched:
        assert run.outcomes(WATER) == [(0, 'confirmed')]
    assert formulas(run.relaxed(1)) == ['N2']


@pytest.mark.integration
@pytest.mark.parametrize('problem', ['missing', 'wrong', 'atoms'])
def test_a_wrong_or_missing_state_rejects_only_that_species_label(tmp_path, executor, problem):
    run = Run(tmp_path, executor, [box(O2, WATER)], states={'O2': {'mult': 3}})
    oxygen, water = sorted(run.relaxed(0), key=len)
    if problem == 'missing':
        oxygen = MoleculesObject(oxygen.get_atoms().copy(), oxygen.get_moleculeid())
    elif problem == 'wrong':
        oxygen.update_metadata({'mult': 1})
    else:
        oxygen.get_atoms().info['mult'] = 1
    run.label([oxygen, water])
    assert not oxygen.check_convergence() and 'qm_error' in oxygen.get_metadata()
    assert water.check_convergence() and run.outcomes(WATER) == [(0, 'confirmed')]
    [check] = run.checks[name_of(O2)]
    assert (check['outcome'], check['charge'], check['mult']) == ('failed', 0, 3)
    assert [atoms.info['species'] for atoms in run.confirmed()] == [name_of(WATER)]


@pytest.mark.integration
@pytest.mark.parametrize('changed', ['positions', 'numbers', 'cell', 'pbc'])
def test_confirmation_requires_the_submitted_geometry_even_for_an_in_place_labeler(tmp_path, executor, changed):
    run = Run(tmp_path, executor, [box(N2, WATER, length=20)])
    nitrogen, water = sorted(run.relaxed(0), key=len)
    atoms = nitrogen.get_atoms()
    if changed == 'positions':
        atoms.set_distance(0, 1, 8.0)
    elif changed == 'numbers':
        atoms.numbers[:] = 8
    elif changed == 'cell':
        atoms.cell[0, 0] += 1.0
    else:
        atoms.pbc = False
    run.label([nitrogen, water])
    assert not nitrogen.check_convergence() and 'geometry' in nitrogen.get_metadata()['qm_error']
    assert run.outcomes(N2) == [(0, 'failed')]
    assert water.check_convergence() and run.outcomes(WATER) == [(0, 'confirmed')]
    [saved] = run.confirmed()
    assert saved.info['species'] == name_of(WATER)


@pytest.mark.integration
def test_an_interrupted_xyz_export_keeps_both_confirmations_on_restart(tmp_path, executor, monkeypatch):
    from alframework.tools import files

    run = Run(tmp_path, executor, [box(N2, WATER)])
    nitrogen, water = sorted(run.relaxed(0), key=len)
    run.label([nitrogen])
    replace = files.os.replace

    def interrupt_export(src, dst):
        if dst == tmp_path / 'confirmed_species.xyz':
            raise OSError('interrupted export')
        return replace(src, dst)

    with monkeypatch.context() as patch:
        patch.setattr(files.os, 'replace', interrupt_export)
        run.label([water])
    assert len(run.confirmed()) == 1
    restarted = Run(tmp_path, executor)
    assert restarted.relaxed(0) == []
    assert [atoms.info['species'] for atoms in restarted.confirmed()] == [name_of(N2), name_of(WATER)]


@pytest.mark.integration
@pytest.mark.parametrize('bounded', [False, True], ids=['pickle', 'hdf5'])
@pytest.mark.parametrize('stop', ['before', 'during', 'after', None])
def test_only_accepted_labels_can_confirm_species_across_a_stop(tmp_path, executor, bounded, stop):
    def storage():
        if bounded:
            return HDF5HeldLabels(tmp_path / 'labels.h5', PROPERTIES, 1)
        return HeldLabels(tmp_path / 'held', properties=PROPERTIES)

    held = storage()
    # This shard already has nonperiodic N2. The new periodic N2 label will conflict, but water fits.
    held.hold([fixed_label(MoleculesObject(N2.copy(), 'earlier'))])
    run = Run(tmp_path / 'species', executor, [box(N2, WATER, length=20)], held=held)
    nitrogen, water = sorted(run.relaxed(0), key=len)
    labels = [fixed_label(water), fixed_label(nitrogen)]
    if stop is None:
        run.store(labels)
    else:
        with pytest.raises(KeyboardInterrupt):
            with run.coordinator.check_species_labels(labels):
                if stop != 'before':
                    held.hold(labels[:1] if stop == 'during' else labels)
                raise KeyboardInterrupt
        assert run.confirmed() == []
    restarted = Run(tmp_path / 'species', executor, held=storage())
    assert restarted.held.converged() == (1 if stop == 'before' else 2)
    if stop == 'before':
        assert restarted.confirmed() == [] and sorted(formulas(restarted.relaxed(0))) == ['H2O', 'N2']
    else:
        [saved] = restarted.confirmed()
        assert saved.info['molecule_id'] == water.get_moleculeid()
        assert restarted.outcomes(WATER) == [(0, 'confirmed')]
        if stop == 'during':
            assert formulas(restarted.relaxed(0)) == ['N2']
        else:
            assert restarted.outcomes(N2) == [(0, 'failed')] and not restarted.relaxed(0)


@pytest.mark.integration
def test_restarting_checks_with_a_new_state_cannot_reuse_a_held_label(tmp_path, executor):
    run = Run(tmp_path, executor, [box(O2)])
    [singlet] = run.relaxed(0)
    run.label([singlet], energy=-123)
    for name in ('species_checks.json', 'confirmed_species.xyz'):
        (tmp_path / name).rename(tmp_path / ('earlier-' + name))
    states = {'O2': {'mult': 3}}
    second = Run(tmp_path, executor, states=states)
    [triplet] = second.relaxed(0)
    with pytest.raises(KeyboardInterrupt):
        with second.coordinator.check_species_labels([fixed_label(triplet)]):
            raise KeyboardInterrupt
    restarted = Run(tmp_path, executor, states=states)
    assert restarted.confirmed() == []
    [again] = restarted.relaxed(0)
    assert again.get_metadata()['mult'] == 3 and again.get_moleculeid() != singlet.get_moleculeid()


@pytest.mark.integration
@pytest.mark.science
def test_small_qm_forces_are_compared_without_squaring_in_half_precision(tmp_path, executor):
    run = Run(tmp_path, executor, [box(N2)], max_force_eV_A=0.00005, max_qm_per_check=1)
    [label] = run.relaxed(0)
    fixed_label(label)
    forces = np.zeros((2, 3), dtype=np.float16)
    forces[0, 2] = 0.00015
    label.store_results({'forces': forces})
    run.store([label])
    [check] = run.checks[name_of(N2)]
    assert check['outcome'] == 'large_force'
    assert check['qm_max_force_eV_A'] == pytest.approx(0.00015, abs=1e-7)


@pytest.mark.integration
def test_a_missing_pending_geometry_is_reported_at_startup(tmp_path, executor):
    run = Run(tmp_path, executor, [box(N2)])
    [label] = run.relaxed(0)
    with pytest.raises(KeyboardInterrupt):
        with run.coordinator.check_species_labels([fixed_label(label)]):
            raise KeyboardInterrupt
    checks = run.checks
    del checks[name_of(N2)][0]['geometry']
    (tmp_path / 'species_checks.json').write_text(json.dumps(checks))
    with pytest.raises(ValueError, match='species_checks.json.*geometry'):
        Run(tmp_path, executor)


@pytest.mark.integration
def test_a_failed_result_write_is_retried_before_the_held_labels_are_replaced(tmp_path, executor, monkeypatch):
    from alframework.tools import species_checks

    run = Run(tmp_path, executor, [box(N2)])
    [label] = run.relaxed(0)
    write_record = species_checks.write_json_atomic

    def fail_final(path, values, **options):
        if values[name_of(N2)][0]['outcome'] == 'confirmed':
            raise OSError('cannot save confirmation')
        write_record(path, values, **options)

    with monkeypatch.context() as patch:
        patch.setattr(species_checks, 'write_json_atomic', fail_final)
        run.label([label])
        assert run.outcomes(N2) == [(0, 'pending')] and run.held.converged() == 1
        with pytest.raises(OSError, match='species_checks.json.*held labels'):
            run.coordinator.species_checks.before_store()
    run.coordinator.species_checks.before_store()
    run.held.commit(str(tmp_path / 'labels.h5'), PROPERTIES, {})
    restarted = Run(tmp_path, executor)
    assert restarted.outcomes(N2) == [(0, 'confirmed')] and not restarted.relaxed(0)


@pytest.mark.integration
def test_a_restart_requires_compatible_species_states_and_force_limits(tmp_path, executor):
    run = Run(tmp_path, executor, [box(O2)])
    run.label(run.relaxed(0), force=0.08)
    original = {path: path.read_bytes() for path in tmp_path.glob('*') if path.is_file()}
    assert not Run(tmp_path, executor, states={'OH': {'charge': -1}}).relaxed(1)
    with pytest.raises(ValueError, match='states.*O2'):
        Run(tmp_path, executor, states={'O2': {'mult': 3}})
    with pytest.raises(ValueError, match='max_force_eV_A.*0.01.*0.1'):
        Run(tmp_path, executor, max_force_eV_A=0.01)
    assert all(path.read_bytes() == data for path, data in original.items())
    checks = run.checks
    checks[name_of(O2)][0].pop('max_force_eV_A')
    (tmp_path / 'species_checks.json').write_text(json.dumps(checks))
    with pytest.raises(ValueError, match='max_force_eV_A.*Move species_checks.json'):
        Run(tmp_path, executor)


@pytest.mark.integration
def test_a_restart_refuses_a_geometry_saved_for_another_state(tmp_path, executor):
    run = Run(tmp_path, executor, [box(O2)], states={'O2': {'mult': 3}})
    run.label(run.relaxed(0))
    [oxygen] = run.confirmed()
    oxygen.info['mult'] = 1
    write(tmp_path / 'confirmed_species.xyz', oxygen)
    with pytest.raises(ValueError, match='confirmed_species.xyz.*O2.*mult'):
        Run(tmp_path, executor, states={'O2': {'mult': 3}})


@pytest.mark.integration
def test_species_without_cell_flags_wait_for_a_new_observation(tmp_path, executor, capsys):
    frame = box(N2, length=20.0)
    run = Run(tmp_path, executor, [frame])
    for path in tmp_path.glob('*.xyz'):
        example = read(path)
        del example.info['boxed'], example.info['periodic']
        write(path, example)
    run = Run(tmp_path, executor)
    assert not run.relaxed(0) and 'cell' in capsys.readouterr().out
    run.record([frame])
    run.coordinator.write_species(final=True)
    restarted = Run(tmp_path, executor)
    [nitrogen] = restarted.relaxed(1)
    assert nitrogen.get_atoms().pbc.all() and nitrogen.get_atoms().cell.rank == 3
    assert read(tmp_path / 'common_species.xyz').info['frames'] == 2


@pytest.mark.integration
def test_a_failed_qm_calculation_or_relaxation_ends_only_its_own_check(tmp_path, executor, monkeypatch, capsys):
    calculate = PairSpringCalculator.calculate

    def fails_on_water(self, atoms=None, *args, **options):
        if len(atoms) == 3:
            raise RuntimeError('no parameters for this molecule')
        return calculate(self, atoms, *args, **options)

    monkeypatch.setattr(PairSpringCalculator, 'calculate', fails_on_water)
    run = Run(tmp_path, executor, [box(N2, WATER)], states={'N2': {'mult': 1}})
    [nitrogen] = run.relaxed(0)
    nitrogen.set_converged_flag(False)
    nitrogen.update_metadata({'qm_error': 'SCF did not converge'})
    run.store([nitrogen])
    [qm], [relaxation] = run.checks[name_of(N2)], run.checks[name_of(WATER)]
    assert qm['outcome'] == relaxation['outcome'] == 'failed'
    assert qm['error'] == 'SCF did not converge' and 'no parameters for this molecule' in relaxation['error']

    # A task that is lost as a whole leaves no check behind, and the next model takes its species.
    monkeypatch.undo()
    monkeypatch.setattr('tests.helpers.fakes.load_spring_ensemble', lambda directory, device: 1 / 0)
    assert run.relaxed(1) == [] and run.relaxed(1) == []
    output = capsys.readouterr().out
    assert output.count('relaxing with model 0001 failed (ZeroDivisionError') == 1
    monkeypatch.undo()
    assert sorted(formulas(run.relaxed(2))) == ['H2O', 'N2'] and len(run.checks[name_of(N2)]) == 1


@pytest.mark.integration
def test_a_relaxation_that_runs_out_of_steps_gets_no_qm_calculation(tmp_path, executor, monkeypatch):
    monkeypatch.setattr('alframework.samplers.species_relaxation.MAX_STEPS', 1)
    run = Run(tmp_path, executor, [box(N2)])
    assert run.relaxed(0) == []
    assert run.outcomes(N2) == [(0, 'not_relaxed')]


@pytest.mark.integration
@pytest.mark.science
@pytest.mark.parametrize('pbc', [True, False], ids=['periodic', 'nonperiodic'])
def test_a_species_from_a_frame_with_a_cell_gets_its_own_box(tmp_path, executor, pbc):
    run = Run(tmp_path / 'neutral', executor, [box(N2, WATER, length=20.0, pbc=pbc)], vacuum_A=9.0)
    nitrogen, water = sorted(run.relaxed(0), key=len)
    extent = np.ptp(molecules(box(WATER))[0][1].positions, axis=0)
    atoms = water.get_atoms()
    assert atoms.pbc.tolist() == [pbc] * 3 and atoms.cell.lengths() == pytest.approx(extent + 9.0, abs=1e-5)
    # Plane-wave labelers see every box as periodic.
    assert spacing_kpoints(Atoms(atoms, pbc=True), 'spacing', 4.0, water.get_metadata()['vacuum_axes']) == [1, 1, 1]
    images = atoms.get_all_distances(mic=False)[0, 1:]
    assert images == pytest.approx(SPRING, abs=0.02)  # in one piece, inside its box
    run.label([nitrogen])
    [saved] = run.confirmed()
    assert saved.pbc.tolist() == [pbc] * 3
    assert saved.cell.lengths() == pytest.approx(nitrogen.get_atoms().cell.lengths())

    run = Run(tmp_path / 'charged', executor, [box(N2, length=20.0, pbc=pbc)], vacuum_A=9.0,
              states={name_of(N2): {'charge': 2}})
    [nitrogen] = run.relaxed(0)
    assert nitrogen.get_atoms().cell.lengths() == pytest.approx([9.0 + N2.get_distance(0, 1)] * 3, abs=1e-5)


@pytest.mark.integration
def test_listed_states_set_charge_and_multiplicity_by_formula_or_by_name(tmp_path, executor):
    # OH- takes the hydroxyl that is a radical otherwise. Formulas can be spelled in any order.
    states = {'O2': {'mult': 3}, 'OH': {'charge': -1}, 'N2': {'mult': 3}, name_of(N2): {'charge': 2, 'mult': 1}}
    # The labeler reads the state from the metadata, and some models read it from the structure.
    for source in (MoleculesObject.get_metadata, lambda structure: structure.get_atoms().info):
        run = Run(tmp_path, executor, [box(O2, OH, N2)], states=states)
        found = {structure.get_atoms().get_chemical_formula(): (source(structure)['charge'], source(structure)['mult'])
                 for structure in run.relaxed(0)}
        assert found == {'O2': (0, 3), 'HO': (-1, 1), 'N2': (2, 1)}


@pytest.mark.parametrize('block, message', [
    ([], 'species_tracking.confirm must be a dictionary'),
    ({'max_force': 0.1}, "Unknown species_tracking.confirm settings \\['max_force'\\]"),
    ({'max_force_eV_A': 0}, 'species_tracking.confirm.max_force_eV_A'),
    ({'vacuum_A': '15'}, 'species_tracking.confirm.vacuum_A'),
    ({'max_checks_per_model': 0}, 'species_tracking.confirm.max_checks_per_model'),
    ({'max_checks_per_species': 1.5}, 'species_tracking.confirm.max_checks_per_species'),
    ({'max_qm_per_check': 0}, 'species_tracking.confirm.max_qm_per_check'),
    ({'states': ['O2']}, 'species_tracking.confirm.states must map'),
    ({'states': {'O2': 3}}, "states\\['O2'\\] must give charge, mult or both"),
    ({'states': {'OH-': {'charge': -1}}}, "'OH-', which is neither a formula"),
    ({'states': {'OH': {'charge': -1}, 'HO': {'mult': 2}}}, "states.*'OH'.*'HO'"),
    ({'states': {'oxygen': {'mult': 3}}}, "'oxygen', which is neither a formula"),
    ({'states': {'O2': {'mult': 2}}}, "states\\['O2'\\]: Multiplicity 2 is impossible with 16 electrons"),
])
def test_a_wrong_confirm_setting_is_named_with_the_value_received(block, message):
    with pytest.raises(ValueError, match=message):
        confirm_settings(block)


@pytest.mark.parametrize('changes, message', [
    ({'sampler': {'Escut': 1.0, 'Fscut': 1.0}}, 'ase_calculator or batched_calculator'),
    ({'sampler': {**SAMPLER, 'model_mode': 'excited_state',
                  'state_selection': {'mode': 'fixed', 'state': 1}}}, "model_mode 'excited_state' with 'ground_state'"),
    ({'properties': {'energy': ['energy', 'system', 1.0]}}, 'compares QM forces, but properties_list has none'),
    ({'properties': {**PROPERTIES, 'forces': ['forces', 'atomic', 0.0]}}, "properties_list.*forces.*0.0"),
    ({'properties': {'E0': ['energy', 'system', 0], 'F0': ['forces', 'atomic', 1]}}, "properties_list.*E0.*0"),
    ({'master': {'label_units': {'forces': 'Ha/Bohr'}}}, 'species_tracking.confirm works in eV/Å'),
    ({'master': {'data_by_reference': {'labels': True}, 'label_storage_batch_size': 5}},
     'reads the QM forces, which data_by_reference labels keeps away'),
])
def test_confirm_refuses_a_workflow_it_cannot_check_species_in(tmp_path, changes, message):
    with pytest.raises(ValueError, match=message):
        Run(tmp_path, None, **changes)
    assert not list(tmp_path.iterdir())


@pytest.mark.science
def test_relaxation_uses_the_mean_of_the_members_without_the_samplers_bias(tmp_path):
    # Springs of different lengths and strengths balance at the average length weighted by strength.
    def load(directory, device):
        return [PairSpringCalculator(1.0, 1.1), PairSpringCalculator(3.0, 1.3)]

    config = {'ase_calculator': 'springs.of_two_lengths', 'device': 'cpu',
              'MLMD_calculator_options': {'udd_bias_weight': -50.0}}
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr('alframework.samplers.batched_mlmd.load_module_from_config', lambda *_: load)
        [(relaxed, report)] = relax_species([MoleculesObject(N2.copy(), 'n2')], config, 'model-{}', 0, BONDING, 1e-4)
    # The energy is the mean of k (d - d0)², so the bond has a curvature of 2 x 2 (1 + 3) / 2 when both atoms move. The
    # five motions that leave its length alone get the floor.
    assert np.linalg.eigvalsh(report.pop('curvature')) == pytest.approx([1.0] * 5 + [8.0], abs=1e-3)
    assert report == {'converged': True, 'species': [name_of(N2)]}
    assert relaxed.get_atoms().get_distance(0, 1) == pytest.approx((1.0 * 1.1 + 3.0 * 1.3) / 4.0, abs=1e-4)


@pytest.mark.science
def test_relaxation_goes_downhill_from_a_stretched_bond(monkeypatch):
    # Beyond 1.27 angstroms this bond's energy curves downward. An optimizer that ignores that takes the atoms apart.
    from ase.calculators.morse import MorsePotential

    bond = MorsePotential(epsilon=5.0, r0=1.1, rho0=4.0, rcut1=8.0, rcut2=9.0)
    monkeypatch.setattr('alframework.samplers.batched_mlmd.load_module_from_config',
                        lambda *_: lambda directory, device: [bond])
    stretched = MoleculesObject(Atoms('N2', [[0, 0, 0], [0, 0, 1.5]]), 'n2')
    config = {'ase_calculator': 'springs.morse', 'device': 'cpu'}
    start = stretched.get_atoms().copy()
    [(relaxed, report)] = relax_species([stretched], config, 'model-{}', 0, BONDING, 0.05)
    assert report['converged'] and report['species'] == [name_of(N2)]
    assert relaxed.get_atoms().get_distance(0, 1) == pytest.approx(1.1, abs=1e-3)
    # A geometry that QM has labeled stays in place and still gets the model's curvature, made positive.
    [(kept, report)] = relax_species([MoleculesObject(start, 'n2')], config, 'model-{}', 0, BONDING, 0.05, labeled=['n2'])
    assert kept.get_atoms().positions.tolist() == [[0, 0, 0], [0, 0, 1.5]]
    assert np.linalg.eigvalsh(report['curvature']).min() > 0


@pytest.mark.slow
def test_relaxation_gives_the_same_geometry_with_either_hippynn_loader(trained_ensemble):
    relaxed = []
    for key, loader in (('ase_calculator', 'HIPNN_ASE_load_ensemble'),
                        ('batched_calculator', 'load_hippynn_batched_ensemble')):
        config = {key: f'alframework.ml_interfaces.hippynn.{loader}', 'device': 'cpu'}
        [(molecule_object, report)] = relax_species([MoleculesObject(WATER.copy(), 'water')], config,
                                                    str(trained_ensemble), 0, BONDING, 0.05)
        assert report['converged']
        relaxed.append(molecule_object.get_atoms().get_all_distances())
    assert relaxed[0] == pytest.approx(relaxed[1], abs=1e-3)
    assert np.abs(relaxed[0] - WATER.get_all_distances()).max() > 0.01  # This crude model moves the atoms.


@pytest.mark.science
def test_relaxation_takes_a_batched_ensemble_and_refuses_a_state_it_does_not_model():
    pytest.importorskip('torch')
    from alframework.samplers.engines.packed import ASECalculatorBatch

    class Neutral(ASECalculatorBatch):
        charge, spin = 0, 1

    config = {'batched_calculator': 'springs.batched', 'device': 'cpu'}
    ion, neutral = (MoleculesObject(N2.copy(), name) for name in ('ion', 'neutral'))
    ion.update_metadata({'charge': 2, 'mult': 1})
    neutral.update_metadata({'charge': 0, 'mult': 1})
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr('alframework.samplers.batched_mlmd.load_module_from_config',
                      lambda *_: lambda directory, device: Neutral([PairSpringCalculator(2.0)]))
        (_, refused), (relaxed, report) = relax_species([ion, neutral], config, 'model-{}', 0, BONDING, 1e-4)
    assert 'the evaluator applies charge 0' in refused['error']
    assert report['converged'] and relaxed.get_atoms().get_distance(0, 1) == pytest.approx(SPRING, abs=1e-4)


def test_without_confirm_the_coordinator_checks_nothing(tmp_path):
    master = {'species_tracking': {'directory': str(tmp_path)}}
    coordinator = SamplerCoordinator(simple_mlmd_sampling_task, 'sampler', {'Escut': 1.0, 'Fscut': 1.0}, master)
    coordinator.harvest([MoleculesObject(N2.copy(), 'mol-0000-0000000000')])
    assert coordinator.species_to_label([{}]) == []
    labels = [fixed_label(MoleculesObject(N2.copy(), 'mol-0000-0000000000'))]
    with coordinator.check_species_labels(labels):
        assert labels[0].check_convergence()
    assert not (tmp_path / 'species_checks.json').exists()


@pytest.mark.science
@pytest.mark.integration
@pytest.mark.slow
@pytest.mark.parametrize('wrong_state', [False, True], ids=['large-force', 'wrong-spin'])
def test_a_species_that_forms_in_sampling_is_confirmed_and_its_label_trained_on(tmp_path, monkeypatch, wrong_state):
    @python_app(executors=['alf_builder_executor'])
    def builder(moleculeid):
        return MoleculesObject(WATER.copy(), moleculeid)

    @python_app(executors=['alf_sampler_executor'])
    def sampler(molecule_object, current_model_id):
        molecule_object.update_atoms(box(N2, WATER))
        return molecule_object

    @python_app(executors=['alf_QM_executor'])
    def qm(molecule_object):
        label = fixed_label(molecule_object)
        # A large force gives useful training data and another step. A label for another electronic state does neither.
        first = label.get_moleculeid().startswith('mol-0001-species-')
        if first and wrong_state:
            label.update_metadata({'mult': 3})
        label.store_results({'forces': np.full((len(label), 3), 0.3 if first and not wrong_state else 0.001)})
        return label

    @python_app(executors=['alf_ML_executor'])
    def ml(current_training_id):
        (tmp_path / MODEL_PATTERN.format(current_training_id)).mkdir(parents=True)
        return [True] * 4, current_training_id

    def stored():
        return [name for name in stored_ids(tmp_path / 'h5') if '-species-' in name]

    run_alf_driver(
        tmp_path, monkeypatch, builder=builder, sampler=sampler, qm=qm, ml=ml, bootstrap_set=2, parallel_samplers=2,
        target_queued_QM=4, sampler_config=SAMPLER, retraining={'after': 4}, gpus_per_node=0,
        species_tracking={'directory': 'species', 'confirm': {}},
        stop_when=lambda status: len(stored()) >= (1 if wrong_state else 2), killed=False)
    [saved] = read(tmp_path / 'species' / 'confirmed_species.xyz', ':')
    checks = json.loads((tmp_path / 'species' / 'species_checks.json').read_text())
    assert list(checks) == [name_of(N2)]  # The builder's water is no new species.
    *earlier, last = checks[name_of(N2)]
    assert [(check['model'], check['outcome']) for check in earlier] == ([(1, 'failed')] if wrong_state else [])
    assert last['outcome'] == 'confirmed'
    assert saved.get_distance(0, 1) == pytest.approx(SPRING, abs=0.1)
    if wrong_state:
        assert last['model'] > 1  # Model 2, unless it arrived before the first label did.
        assert stored() == [f"mol-{last['model']:04d}-species-{name_of(N2)}"]
    else:
        assert stored() == [f'mol-0001-{step}species-{name_of(N2)}' for step in ('', 'step-2-')]

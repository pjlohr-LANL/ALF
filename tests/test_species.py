"""The species record: how structures split into named molecules, and what the coordinator writes about them.

Names are checked against molecules whose connectivity is known. The record is checked with the metadata samplers
return. ``test_trajectory_summary.py`` runs it through the real coordinator loop.
"""
import json

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk, molecule
from ase.io import read, write
from parsl import python_app

from alframework.samplers.mlmd_sampling import simple_mlmd_sampling_task
from alframework.tools import species
from alframework.tools.molecules import MoleculesObject
from alframework.tools.sampler_coordinator import SamplerCoordinator
from alframework.tools.species import SpeciesRecord, molecules, species_settings
from tests.helpers.driver import loaded_parsl

ETHANOL, ETHER, WATER = molecule('CH3CH2OH'), molecule('CH3OCH3'), molecule('H2O')


def names(atoms, **bonding):
    return [name for name, _ in molecules(atoms, **bonding)]


def apart(*parts, cell=None):
    """The parts in one structure, 8 angstroms from each other."""
    atoms = Atoms(cell=cell, pbc=cell is not None)
    for number, part in enumerate(parts):
        part = part.copy()
        part.positions += [8.0 * number, 0.0, 0.0] - part.positions.mean(axis=0)
        atoms += part
    return atoms


def structure(atoms, moleculeid='mol-0002-0000000007', **metadata):
    result = MoleculesObject(atoms, moleculeid)
    result.update_metadata(metadata)
    return result


def finished(started, atoms, **metadata):
    """A trajectory that ended without a frame to label, as the samplers return it."""
    started.update_metadata({'chemical_symbols': atoms.get_chemical_symbols(), 'positions': atoms.get_positions(),
                             'cell': atoms.get_cell(), 'trajectory_outcome': 'completed', 'distcrit': False,
                             **metadata})
    started.update_atoms(None)
    return started


def record(directory, **settings):
    return SpeciesRecord(species_settings({'species_tracking': {'directory': str(directory), **settings}}))


def saved(directory):
    return json.loads((directory / 'species.json').read_text())


def common(directory):
    """The species in the short list, in order, with the number of frames it gives for each."""
    path = directory / 'common_species.xyz'
    return [(atoms.info['species'], atoms.info['frames']) for atoms in read(path, ':')] if path.exists() else []


def test_a_species_name_depends_on_connectivity_and_not_on_atom_order_or_orientation():
    turned = ETHANOL[np.random.default_rng(0).permutation(len(ETHANOL))]
    turned.rotate(50, (1, 2, 3))
    turned.positions += 3.0
    assert names(turned) == names(ETHANOL) != names(ETHER)
    assert names(ETHANOL)[0].startswith('C2H6O-') and names(ETHER)[0].startswith('C2H6O-')
    assert names(apart(ETHER, WATER, ETHANOL)) == names(ETHER) + names(WATER) + names(ETHANOL)


def test_species_names_tell_ring_systems_with_the_same_neighbors_apart():
    # The carbon skeletons of decalin and bicyclopentyl. Every atom has the same neighbors in both.
    decalin = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 0), (4, 6), (6, 7), (7, 8), (8, 9), (9, 5)]
    bicyclopentyl = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 0), (5, 6), (6, 7), (7, 8), (8, 9), (9, 5), (0, 5)]
    carbons = np.full(10, 6, dtype=np.int64).tobytes()
    first, second = (species._species_name(carbons, np.array(bonds, dtype=np.int64).T.tobytes())
                     for bonds in (decalin, bicyclopentyl))
    assert first != second


def test_a_molecule_across_a_periodic_boundary_keeps_its_name_and_comes_back_whole():
    box = apart(ETHANOL, WATER, cell=[16.0, 9.0, 9.0])  # ethanol is centered on a corner of the cell
    box.wrap()
    assert np.ptp(box.positions[:9], axis=0).max() > 7
    (name, whole), (water, _) = molecules(box)
    assert [name, water] == names(ETHANOL) + names(WATER)
    assert whole.get_all_distances() == pytest.approx(ETHANOL.get_all_distances())


def test_joining_molecules_across_boundaries_takes_one_search_however_many_there_are(monkeypatch):
    # One search per molecule reads the whole box each time, so the time grew with the square of the box size.
    from scipy.sparse import csgraph

    search, calls = csgraph.breadth_first_order, []
    monkeypatch.setattr(csgraph, 'breadth_first_order',
                        lambda *args, **options: calls.append(1) or search(*args, **options))
    box = apart(*[WATER, ETHANOL, ETHER] * 4, cell=[96.0, 9.0, 9.0])
    box.wrap()
    assert np.ptp(box.positions[:3], axis=0).max() > 7
    found = molecules(box)
    assert [name for name, _ in found] == (names(WATER) + names(ETHANOL) + names(ETHER)) * 4
    for (_, whole), original in zip(found, [WATER, ETHANOL, ETHER] * 4):
        assert whole.get_all_distances() == pytest.approx(original.get_all_distances())
    assert len(calls) == 1


@pytest.mark.parametrize('atoms', [
    bulk('Cu', cubic=True) * (3, 3, 3),
    Atoms('C2', [[0, 0, 0], [0, 0, 1.4]], cell=[9, 9, 2.8], pbc=True),
    Atoms('H2', [[0, 0, 0], [0, 0, 1.3 * 0.62]]),
], ids=['crystal', 'periodic-chain', 'unclear-bond'])
def test_crystals_periodic_chains_and_unclear_bonds_have_no_species_name(atoms):
    assert names(atoms) == [None]


def test_groups_above_the_size_limit_have_no_species_name(monkeypatch):
    monkeypatch.setattr(species, 'MAX_ATOMS', 8)
    assert names(apart(ETHANOL, WATER)) == [None] + names(WATER)


def test_unbonded_elements_leave_a_solvated_ion_and_its_solvent_as_separate_species():
    solvated = Atoms('Li', [[0.0, 0.0, 2.0]]) + WATER
    assert len(names(solvated)) == 1
    assert names(solvated, unbonded_elements=['Li']) == names(Atoms('Li')) + names(WATER)


def test_the_species_record_keeps_an_example_of_each_new_species(tmp_path, capsys):
    tracking = record(tmp_path)
    started = [structure(apart(ETHANOL, WATER), f'mol-0002-000000000{number}') for number in range(3)]
    for item in started:
        tracking.start(item)
    assert not list(tmp_path.iterdir())
    started[0].update_atoms(apart(ETHER, WATER, ETHER))  # a frame to label
    tracking.record([started[0], finished(started[1], apart(ETHER, WATER)),
                     finished(started[2], apart(ETHANOL, WATER))])

    (ethanol,), (ether,), (water,) = names(ETHANOL), names(ETHER), names(WATER)
    assert saved(tmp_path) == {
        'bond_scales': [1.25, 1.35], 'unbonded_elements': [], 'frames': 3, 'frames_with_unnamed': 0,
        'species': {ethanol: {'source': 'builder', 'frames': 1, 'last_molecule_id': 'mol-0002-0000000002'},
                    water: {'source': 'builder', 'frames': 3, 'last_molecule_id': 'mol-0002-0000000002'},
                    ether: {'source': 'sampled', 'frames': 2, 'first_molecule_id': 'mol-0002-0000000000',
                            'first_model': 2, 'started_from': sorted([ethanol, water]),
                            'last_molecule_id': 'mol-0002-0000000001'}}}
    assert list(saved(tmp_path)['species']) == [water, ether, ethanol], 'the most common species come first'
    example, = read(tmp_path / 'new_species.xyz', ':')
    assert example.info == {'species': ether, 'molecule_id': 'mol-0002-0000000000', 'periodic': False,
                            'boxed': False}
    assert example.get_all_distances() == pytest.approx(ETHER.get_all_distances(), abs=1e-6)
    assert capsys.readouterr().out.count(f'1 new species ({ether})') == 1


def test_species_tracking_keeps_counts_and_examples_before_and_after_bad_results(tmp_path, capsys):
    tracking = record(tmp_path)
    bad = structure(ETHANOL, species_tracking={'pbc': [False] * 3})
    finished(bad, ETHANOL, positions=[[0, 0, 0]])  # too few positions for the chemical symbols
    nonfinite = ETHANOL.copy()
    nonfinite.positions[0, 0] = np.nan
    tracking.record([structure(ETHER), bad, structure(ETHANOL, species_tracking=None), structure(nonfinite),
                     structure(WATER)])
    result = saved(tmp_path)
    assert result['frames'] == 2
    assert list(result['species']) == names(ETHER) + names(WATER)
    examples = read(tmp_path / 'new_species.xyz', ':')
    assert [example.info['species'] for example in examples] == names(ETHER) + names(WATER)
    assert capsys.readouterr().out.count('Could not update the species record') == 1


@pytest.mark.integration
@pytest.mark.parametrize('batched', [False, True])
def test_first_model_is_the_one_that_sampled_the_structure(tmp_path, batched):
    @python_app(executors=['species'])
    def single(molecule_object, current_model_id):
        assert current_model_id == 0
        molecule_object.update_atoms(ETHER)
        return molecule_object

    @python_app(executors=['species'])
    def batch(molecule_objects, current_model_id):
        assert current_model_id == 0
        for item in molecule_objects:
            item.update_atoms(ETHER)
        return molecule_objects

    config = {'Escut': 1.0, 'Fscut': 1.0}
    master = {'species_tracking': {'directory': str(tmp_path)}}
    with loaded_parsl(tmp_path / 'parsl', 'species') as dfk:
        sampling = SamplerCoordinator(batch if batched else single, 'sampler', config, master)
        sampling.submit(structure(ETHANOL), [{'current_model_id': 0}])
        sampling.submit_ready([{'current_model_id': 5}], flush=True)
        for task in list(dfk.tasks.values()):
            task['app_fu'].result()
        results, failed = sampling.queue.get_task_results()
        assert failed == 0 and len(sampling.harvest(results)) == 1
    entry = saved(tmp_path)['species'][names(ETHER)[0]]
    assert entry['first_molecule_id'] == 'mol-0002-0000000007'
    assert entry['first_model'] == 0


def test_known_files_and_both_ends_of_a_reaction_are_not_new_species(tmp_path):
    write(tmp_path / 'known-1.xyz', [ETHER, WATER])
    tracking = record(tmp_path / 'record', known=[str(tmp_path / 'known-*.xyz')])
    methane, methanol = molecule('CH4'), molecule('CH3OH')
    # The transition state is the structure that is sampled. Its species still counts as new.
    reaction = structure(methanol, reactant=ETHANOL, product=methane)
    tracking.start(reaction)
    tracking.record([reaction, *(structure(atoms) for atoms in (ETHER, WATER, ETHANOL, methane))])
    sources = {name: entry['source'] for name, entry in saved(tmp_path / 'record')['species'].items()}
    assert sources == {**dict.fromkeys(names(ETHER) + names(WATER), 'known'),
                       **dict.fromkeys(names(ETHANOL) + names(methane), 'builder'), names(methanol)[0]: 'sampled'}


@pytest.mark.parametrize('ending', [
    {'trajectory_outcome': 'failed'}, {'trajectory_outcome': 'rejected'}, {'distcrit': True}, 'compact',
    'close-contact'])
def test_trajectories_without_a_usable_frame_are_not_recorded(tmp_path, ending):
    tracking, started = record(tmp_path), structure(ETHANOL)
    tracking.start(started)
    if ending == 'close-contact':  # labeled with distcut_frames "label"
        started.update_metadata({'distcrit': True})
    else:
        finished(started, ETHER, **({} if ending == 'compact' else ending))
    if ending == 'compact':
        del started.get_metadata()['positions'], started.get_metadata()['chemical_symbols']
    tracking.record([started])
    assert not list(tmp_path.iterdir())


def test_a_restarted_run_continues_its_species_record(tmp_path):
    record(tmp_path).record([structure(ETHER)])
    record(tmp_path).record([structure(apart(ETHER, WATER)), structure(bulk('Cu'))])
    result = saved(tmp_path)
    assert (result['frames'], result['frames_with_unnamed']) == (3, 1)
    assert {name: entry['frames'] for name, entry in result['species'].items()} == {
        names(ETHER)[0]: 2, names(WATER)[0]: 1}
    examples = read(tmp_path / 'new_species.xyz', ':')
    assert [example.info['species'] for example in examples] == names(ETHER) + names(WATER)

    for changed in ({'bond_scales': [1.2, 1.3]}, {'unbonded_elements': ['Li']}):
        setting, = changed
        with pytest.raises(ValueError, match=rf'species_tracking\.{setting} is .* was recorded with'):
            record(tmp_path, **changed)
    (tmp_path / 'species.json').write_text('{"frames": 3')
    with pytest.raises(ValueError, match='species_tracking cannot read .*species.json'):
        record(tmp_path)


def test_the_short_list_has_the_new_species_in_a_large_enough_share_of_the_frames(tmp_path, monkeypatch):
    monkeypatch.setattr(species, 'WRITE_SPACING', 0)
    (ether,), (water,), (methane,) = names(ETHER), names(WATER), names(molecule('CH4'))
    tracking = record(tmp_path, common_fraction=0.5)
    tracking.start(structure(ETHANOL))
    listed = []
    for parts in ([ETHANOL, WATER], [ETHANOL, ETHER], [ETHANOL, ETHER], [ETHANOL], [ETHANOL, WATER], [ETHANOL, WATER]):
        tracking.record([structure(apart(*parts))])
        listed.append(common(tmp_path))
    # Ethanol is the builder's. Water falls below half of the frames, then comes back when it forms again.
    assert listed == [[(water, 1)], [(water, 1), (ether, 1)], [(ether, 2)], [(ether, 2)], [], [(water, 3)]]
    assert {name: entry['frames'] for name, entry in saved(tmp_path)['species'].items()} == {
        names(ETHANOL)[0]: 6, water: 3, ether: 2}
    example, = read(tmp_path / 'common_species.xyz', ':')
    assert example.info == {'species': water, 'molecule_id': 'mol-0002-0000000007', 'periodic': False,
                            'boxed': False, 'frames': 3}
    assert example.get_all_distances() == pytest.approx(WATER.get_all_distances(), abs=1e-6)

    # A restart keeps the list, and can use another fraction.
    restarted = record(tmp_path, common_fraction=0.4)
    restarted.record([structure(molecule('CH4'))])
    assert common(tmp_path) == [(water, 3)] and methane in saved(tmp_path)['species']
    (tmp_path / 'common_species.xyz').write_text('not a structure\n')
    with pytest.raises(ValueError, match='species_tracking cannot read .*common_species.xyz'):
        record(tmp_path)


def test_a_restart_rebuilds_the_short_list_from_saved_examples_before_sampling(tmp_path):
    tracking = record(tmp_path, common_fraction=0.5)
    tracking.record([structure(apart(WATER, ETHER)), structure(WATER), structure(ETHANOL)])
    (water,), (ether,) = names(WATER), names(ETHER)
    archive = (tmp_path / 'new_species.xyz').read_bytes()
    write(tmp_path / 'known.xyz', ETHANOL)
    restarted = record(tmp_path, common_fraction=0.25, known=[str(tmp_path / 'known.xyz')])
    assert common(tmp_path) == [(water, 2)]  # --check_config can open the record without changing it
    restarted.write()
    assert common(tmp_path) == [(water, 2), (ether, 1)]
    assert read(tmp_path / 'common_species.xyz', 1).get_all_distances() == pytest.approx(
        ETHER.get_all_distances(), abs=1e-6)
    assert saved(tmp_path)['frames'] == 3
    record(tmp_path, common_fraction=0.75).write()
    assert common(tmp_path) == []
    assert (tmp_path / 'new_species.xyz').read_bytes() == archive


def test_a_species_with_a_missing_example_keeps_its_count_and_rejoins_the_list_when_seen_again(tmp_path, capsys):
    record(tmp_path, common_fraction=0.75).record([structure(WATER), structure(ETHER)])
    (tmp_path / 'new_species.xyz').unlink()
    restarted = record(tmp_path, common_fraction=0.25)
    restarted.write()
    warning = capsys.readouterr().out
    assert 'Could not update the species record' in warning and 'new_species.xyz' in warning
    assert common(tmp_path) == []
    restarted.record([structure(ETHER)])
    restarted.write(final=True)
    assert common(tmp_path) == [(names(ETHER)[0], 2)]
    assert saved(tmp_path)['species'][names(WATER)[0]]['frames'] == 1


def test_the_short_list_stays_short_while_every_frame_forms_another_species(tmp_path, monkeypatch):
    frames = iter(range(1000))
    monkeypatch.setattr(species, 'molecules', lambda atoms, **bonding: [
        ('kept', WATER.copy()), (f'fragment-{next(frames)}', WATER.copy())])
    tracking, lengths = record(tmp_path), []
    for _ in range(4):
        tracking.record([structure(WATER) for _ in range(250)])
        tracking.write(final=True)
        lengths.append((len(saved(tmp_path)['species']), common(tmp_path)))
    assert lengths == [(251, [('kept', 250)]), (501, [('kept', 500)]), (751, [('kept', 750)]), (1001, [('kept', 1000)])]


def test_a_species_the_builder_makes_after_sampling_formed_it_is_no_longer_new(tmp_path, monkeypatch):
    monkeypatch.setattr(species, 'WRITE_SPACING', 0)
    monkeypatch.setattr(species, 'MAX_NEW_SPECIES', 1)
    tracking = record(tmp_path)
    tracking.record([structure(ETHER)])
    assert common(tmp_path) == [(names(ETHER)[0], 1)]
    tracking.start(structure(ETHER))
    tracking.record([structure(WATER)])  # it has made room for another new species
    assert saved(tmp_path)['species'][names(ETHER)[0]]['source'] == 'builder'
    assert common(tmp_path) == [(names(WATER)[0], 1)]


def test_species_writes_are_spaced_out_and_the_last_one_saves_everything(tmp_path, monkeypatch):
    monkeypatch.setattr(species, 'WRITE_SPACING', 1e9)
    tracking = record(tmp_path)
    tracking.record([structure(ETHER)])
    tracking.record([structure(apart(ETHER, WATER))])
    tracking.write()
    assert saved(tmp_path)['frames'] == 1 and len(read(tmp_path / 'new_species.xyz', ':')) == 1
    tracking.write(final=True)
    assert saved(tmp_path)['frames'] == 2
    examples = read(tmp_path / 'new_species.xyz', ':')
    assert [example.info['species'] for example in examples] == names(ETHER) + names(WATER)


def test_the_species_record_stops_adding_new_species_at_its_limit(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(species, 'MAX_NEW_SPECIES', 1)
    record(tmp_path).record([structure(ETHER)])
    tracking = record(tmp_path)  # the limit counts the species a restarted run already has
    tracking.start(structure(ETHANOL))
    for _ in range(2):
        tracking.record([structure(apart(ETHER, WATER, ETHANOL))])
    tracking.write(final=True)
    assert {name: (entry['source'], entry['frames']) for name, entry in saved(tmp_path)['species'].items()} == {
        names(ETHER)[0]: ('sampled', 3), names(ETHANOL)[0]: ('builder', 2)}
    assert capsys.readouterr().out.count('1 new species, the most it keeps') == 1


@pytest.mark.parametrize('block, message', [
    ('species', 'species_tracking must be a dictionary'),
    ({}, r'species_tracking\.directory must name a directory; received None'),
    ({'directory': 'species', 'knwon': []}, r"Unknown species_tracking settings \['knwon'\]"),
    ({'directory': 'species', 'known': 'r.xyz'}, r"species_tracking\.known must be a list of structure files.*'r.xyz'"),
    ({'directory': 'species', 'unbonded_elements': ['Lx']}, r"species_tracking\.unbonded_elements.*\['Lx'\]"),
    ({'directory': 'species', 'bond_scales': [1.25]}, r'species_tracking\.bond_scales must be two numbers'),
    ({'directory': 'species', 'bond_scales': [1.4, 1.3]}, r'species_tracking\.bond_scales must not decrease'),
    ({'directory': 'species', 'bond_scales': [0, 1.3]}, r'species_tracking\.bond_scales'),
    ({'directory': 'species', 'common_fraction': 0}, r'species_tracking\.common_fraction must be .*received 0'),
    ({'directory': 'species', 'common_fraction': 5}, r'species_tracking\.common_fraction must be .*received 5'),
    ({'directory': 'species', 'common_fraction': '1%'}, r"species_tracking\.common_fraction must be .*received '1%'"),
])
def test_a_wrong_species_tracking_setting_is_named(block, message):
    with pytest.raises(ValueError, match=message):
        species_settings({'species_tracking': block})


def test_a_known_file_that_is_missing_or_unreadable_stops_the_run_at_startup(tmp_path):
    with pytest.raises(ValueError, match=r'species_tracking\.known .*none.xyz.* matches no file'):
        record(tmp_path, known=[str(tmp_path / 'none.xyz')])
    (tmp_path / 'notes.xyz').write_text('not a structure\n')
    with pytest.raises(ValueError, match=r'species_tracking\.known names .*notes.xyz, which ASE cannot read'):
        record(tmp_path, known=[str(tmp_path / 'notes.xyz')])


def test_the_coordinator_returns_the_same_frames_when_the_species_record_cannot_be_written(tmp_path, capsys):
    (tmp_path / 'file').write_text('')
    results = [structure(ETHER), finished(structure(ETHER), WATER)]
    for tracking in ({}, {'species_tracking': {'directory': 'record'}}, {'species_tracking': {'directory': 'file'}}):
        master = {'master_directory': str(tmp_path), **tracking}
        sampling = SamplerCoordinator(simple_mlmd_sampling_task, 'mlmd', {}, master)
        assert sampling.harvest(results) == sampling.harvest(results) == results[:1]
    assert capsys.readouterr().out.count('Could not update the species record') == 1
    assert sorted(path.name for path in tmp_path.rglob('*')) == [
        'common_species.xyz', 'file', 'new_species.xyz', 'record', 'species.json']


def test_species_tracking_refuses_sampled_frames_the_coordinator_never_receives(tmp_path):
    from alframework.samplers.batched_mlmd import mlmd_trajectories_task

    master = {'maximum_stored_labels': 10, 'data_by_reference': {'directory': str(tmp_path), 'sampler_frames': True},
              'species_tracking': {'directory': str(tmp_path / 'species')}}
    with pytest.raises(ValueError, match='species_tracking reads the sampled structures, which data_by_reference'):
        SamplerCoordinator(mlmd_trajectories_task, 'batched', {'Escut': 1.0, 'Fscut': 1.0}, master, start_spool=False)

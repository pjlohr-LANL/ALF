"""Training subsets use only eligible rows, preserve elements and replay against the same label sources."""

import json

import h5py
import numpy as np
import pytest

from alframework.testing import ContractError, check_training_selector
from alframework.ml_interfaces.training_selection import TrainingFrame, select_rows, validate_training_selection


ENVIRONMENTS = dict(method='environments', features={'method': 'radial'}, tolerance=0.3, max_structures=2)


def _frames():
    return tuple(TrainingFrame('a' if i < 6 else 'b', '/g', i, (1, 8) if i % 2 else (8, 1, 1)) for i in range(8))


@pytest.mark.parametrize('value, reason', [
    (None, 'training_selection'),
    ({}, 'method'),
    (dict(method='shuffle'), 'method'),
    (dict(method='random'), 'max_structures'),
    (dict(method='random', max_atoms=1, max_structures=1), 'max_atoms'),
    (dict(method='random', max_atoms=0), 'max_atoms'),
    (dict(method='random', max_structures=True), 'max_structures'),
    (dict(method='random', max_structures=5, group_by='shard'), 'group_by'),
    (dict(method='stratified', max_atoms=2, group_by='wrong'), 'group_by'),
    (dict(method='stratified', max_atoms=2, share='even'), 'share'),
    (dict(method='random', max_atoms=2, share='equal'), 'share'),
    (dict(method='stratified', max_atoms=2, seed=-1), 'seed'),
    (dict(method='stratified', max_atoms=2, sed=3), 'sed'),
    (dict(method='numpy.asarray'), 'method'),
    (dict(method='numpy.pi'), 'method'),
    (dict(method='missing_package.selector'), 'method'),
    (dict(ENVIRONMENTS, tolerance=0), 'tolerance'),
    (dict(ENVIRONMENTS, tolerance=None), 'tolerance'),
    (dict(ENVIRONMENTS, features={'method': 'pair_distances'}), 'features.method'),
    (dict(ENVIRONMENTS, features={'method': 'radial', 'pooling': 'element_mean'}), 'pooling'),
    (dict(ENVIRONMENTS, share='equal'), 'group_by'),
    (dict(ENVIRONMENTS, metric='euclidean'), 'metric'),
    ({key: value for key, value in ENVIRONMENTS.items() if key != 'max_structures'}, 'max_structures'),
])
def test_training_selection_rejects_unusable_settings_before_training(value, reason):
    with pytest.raises(ValueError, match=reason):
        validate_training_selection({'training_selection': value})


def test_random_training_selection_is_seeded_and_preserves_input_order():
    assert validate_training_selection({}) is None
    selection = dict(method='random', max_structures=4, seed=18)
    rows = check_training_selector(selection, _frames(), split_seed=7)
    assert list(rows) == sorted(np.random.default_rng([18, 7]).permutation(8)[:4])
    assert list(check_training_selector(dict(selection, max_structures=20), _frames())) == list(range(8))


@pytest.mark.parametrize('group_by', ['composition', 'shard'])
def test_stratification_keeps_proportions_within_the_budget(group_by):
    frames = _frames()
    selection = dict(method='stratified', group_by=group_by, max_structures=4)
    rows = check_training_selector(selection, frames)
    assert len(rows) == 4
    if group_by == 'composition':
        assert sum(len(frames[i].numbers) == 3 for i in rows) == 2
    else:
        assert sum(frames[i].shard == 'a' for i in rows) == 3


def test_one_frame_groups_keep_their_combined_share():
    # Six of the 24 frames each have a composition of their own, so eight picks hold two of them on average.
    numbers = [(1, 8)] * 18 + [(1,) * n + (8,) for n in range(2, 8)]
    frames = tuple(TrainingFrame('a', '/g', i, z) for i, z in enumerate(numbers))
    selection = dict(method='stratified', max_structures=8)
    counts = [sum(check_training_selector(selection, frames, split_seed=seed) >= 18) for seed in range(200)]
    assert np.mean(counts) == pytest.approx(2, abs=0.2)


def test_grouping_by_elements_gives_equal_shares_and_passes_on_what_a_small_group_leaves():
    # Eighteen binary frames, five ternary ones with different compositions and one quaternary.
    numbers = [(3, 17)] * 18 + [(3,) * n + (11, 17) for n in range(1, 6)] + [(3, 11, 17, 19)]
    frames = tuple(TrainingFrame('a', '/g', i, z) for i, z in enumerate(numbers))
    selection = dict(method='stratified', group_by='elements', share='equal', max_structures=9)
    for seed in range(5):
        rows = check_training_selector(selection, frames, split_seed=seed)
        assert [sum(rows < 18), sum((rows >= 18) & (rows < 23)), sum(rows == 23)] == [4, 4, 1]


def test_the_atom_budget_skips_a_frame_too_large_for_the_space_remaining():
    frames = tuple(TrainingFrame('a', '/g', i, (1,) * size) for i, size in enumerate((3, 9, 2)))
    assert list(check_training_selector(dict(method='random', max_atoms=5), frames)) == [0, 2]


def test_small_budgets_retain_rare_elements_or_report_what_cannot_fit():
    frames = (*_frames(), TrainingFrame('b', '/g', 8, (1, 6, 8)))
    for budget in (dict(max_atoms=4), dict(max_structures=1)):
        assert list(check_training_selector(dict(method='random', **budget), frames)) == [8]
    with pytest.raises(ContractError, match='max_atoms'):
        check_training_selector(dict(method='random', max_atoms=2), frames)


def choose(frames, *, rng, settings):
    """Select by input position to check the public plug-in contract."""
    assert isinstance(rng, np.random.Generator)
    assert frames[0].numbers == (8, 1, 1)
    return settings['positions']


@pytest.mark.parametrize('positions', [[], [1, 1], [-1], [8], [True], [1.5], [[1]], [1, 2, 3]])
def test_a_custom_selector_cannot_escape_the_provided_split_or_budget(positions):
    selection = dict(method=f'{__name__}.choose', settings={'positions': positions}, max_structures=2)
    with pytest.raises(ContractError, match='training_selection'):
        check_training_selector(selection, _frames())


def test_a_new_round_can_recover_rows_skipped_by_the_previous_selector(tmp_path):
    shard = tmp_path / 'data.h5'
    with h5py.File(shard, 'w') as handle:
        handle['g/energy'] = np.arange(4)
    before = shard.read_bytes()
    frames = [dict(shard=str(shard), group='/g', row=i) for i in range(4)]
    for index, positions in enumerate(([0, 2], [1, 3])):
        policy = dict(method=f'{__name__}.choose', settings={'positions': positions})
        rows = select_rows(policy, frames, [[8, 1, 1]] * 4, tmp_path / str(index), split_seed=5)
        assert list(rows) == positions
        assert shard.read_bytes() == before


def test_a_custom_selector_cannot_remove_an_element_from_training():
    selection = dict(method=f'{__name__}.choose', settings={'positions': [2, 0]})
    assert list(check_training_selector(selection, _frames())) == [0, 2]
    with pytest.raises(ContractError, match='element'):
        check_training_selector(selection, (*_frames(), TrainingFrame('b', '/g', 8, (6,))))


def test_training_selection_replays_the_saved_rows_and_checks_split_settings_and_sources(tmp_path, monkeypatch):
    from alframework.tools.ensemble_training import archive_failed_member, member_directory
    from alframework.tools.label_hdf5 import LABEL_PARTS
    shard, part = tmp_path / 'labels.h5', tmp_path / 'part.h5'
    with h5py.File(shard, 'w') as handle:
        handle.attrs[LABEL_PARTS] = json.dumps([part.name])
    with h5py.File(part, 'w') as handle:
        handle['energy'] = np.arange(10)
    frames = [dict(shard=str(shard), group='/g', row=i) for i in (8, 1, 4, 5)]
    numbers = [[8, 1, 1, 0]] * 4
    policy = dict(method=f'{__name__}.choose', settings={'positions': [3, 0]})
    member_dir = member_directory(tmp_path, 0)
    rows = select_rows(policy, frames, numbers, member_dir, split_seed=23)
    assert list(rows) == [0, 3]
    manifest_path = tmp_path / 'model-00' / 'training_selection.json'
    manifest = json.loads(manifest_path.read_text())
    assert manifest['selected_atoms'] == 6
    assert manifest['eligible_count'] == 4 and manifest['selected_count'] == 2
    assert manifest['files'][0]['groups'] == [{'path': '/g', 'rows': [8, 5]}]
    assert manifest['selection'] == dict(policy, seed=0)
    monkeypatch.setattr(__name__ + '.choose', lambda frames, *, rng, settings: pytest.fail('selector ran twice'))
    archive_failed_member(tmp_path, 0, 1)
    assert list(select_rows(policy, frames, numbers, member_dir, split_seed=23)) == [0, 3]
    assert json.loads(manifest_path.read_text()) == manifest
    for config, source in [(dict(policy, seed=1), frames), (policy, frames[::-1])]:
        with pytest.raises(ValueError, match='training_selection.json'):
            select_rows(config, source, numbers, member_dir, split_seed=23)
    with h5py.File(part, 'a') as handle:
        handle['energy'][0] = 77
    with pytest.raises(ValueError, match='training_selection.json'):
        select_rows(policy, frames, numbers, member_dir, split_seed=23)


@pytest.mark.integration
@pytest.mark.parametrize('key, block', [
    ('training_selection', {'method': 'random', 'max_structures': 2}),
    ('minibatch_sampling', {'method': 'gap_stratified', 'pair': [0, 1], 'gap_edges_eV': [0.2], 'gap_weights': [3, 1]}),
    ('gap_filter', [{'pairs': 'all', 'max_eV': 6}]),
])
@pytest.mark.parametrize('in_master, reason', [(True, 'ML configuration'), (False, 'declare')])
def test_preflight_refuses_ignored_training_settings(tmp_path, monkeypatch, in_master, reason, key, block):
    from tests.helpers.driver import LOOP, restart_tasks, run_alf_driver

    config = {key: block}
    options = config if in_master else {'ml_config': config}
    with pytest.raises(ValueError, match=f'{key}.*{reason}'):
        run_alf_driver(tmp_path, monkeypatch, **restart_tasks(tmp_path, []), **LOOP, **options)
    assert not list((tmp_path / 'h5').glob('*.h5'))


@pytest.mark.parametrize('overrides, key', [
    ({'features': None}, 'features'), ({'start': 'first'}, 'start'), ({'metric': None}, 'metric'),
    ({'metric': 'numpy.pi'}, 'metric'), ({'metric': 'math.sin'}, 'metric'), ({'metric': 'bad'}, 'metric'),
    ({'group_by': 'composition'}, 'group_by'), ({'max_atoms': 8}, 'max_atoms'),
])
def test_fps_rejects_invalid_options_before_training(overrides, key):
    block = dict(method='fps', features={'method': 'pair_distances'}, max_structures=3)
    with pytest.raises(ValueError, match=f'training_selection.*{key}'):
        validate_training_selection({'training_selection': {**block, **overrides}})


def _dimers():
    from ase import Atoms

    return [Atoms('H2', positions=[[0, 0, 0], [r, 0, 0]]) for r in [1, 3, 5, 6, 9]]


def test_training_fps_returns_the_draw_in_split_order_and_seeds_only_random_starts():
    frames = tuple(TrainingFrame('a', '/g', i, (1, 1)) for i in range(5))
    block = dict(method='fps', features={'method': 'pair_distances'}, max_structures=2)
    assert list(check_training_selector(block, frames, structures=iter(_dimers()))) == [0, 2]
    block.update(start='random', max_structures=1, seed=17)
    for split in (1, 2, 3):
        expected = np.random.default_rng([17, split]).integers(5)
        assert list(check_training_selector(block, frames, structures=_dimers(), split_seed=split)) == [expected]


def geometry(atoms, *, species, settings):
    assert not atoms.info and atoms.calc is None and set(atoms.arrays) == {'positions', 'numbers'}
    return atoms.positions[0]


def test_fps_repairs_element_coverage_by_measuring_from_reserved_structures():
    from ase import Atoms

    # The centroid and the two extremes all lack O. From the reserved OH, 0 and 10 are farthest.
    structures = [Atoms(formula, positions=[[x, 0, 0]] * 2) for x, formula in
                  [(0, 'H2'), (3, 'H2'), (4, 'H2'), (5, 'OH'), (10, 'H2')]]
    frames = tuple(TrainingFrame('a', 'g', i, tuple(a.numbers)) for i, a in enumerate(structures))
    for atoms in structures:
        atoms.info['energy'] = 4
        atoms.set_array('forces', np.ones((2, 3)))
    block = dict(method='fps', features={'method': f'{__name__}.geometry'}, max_atoms=6)
    assert list(check_training_selector(block, frames, structures=structures)) == [0, 3, 4]
    assert structures[0].info and 'forces' in structures[0].arrays
    with pytest.raises(ContractError, match='max_atoms'):
        check_training_selector(dict(block, max_atoms=1), frames, structures=structures)


@pytest.mark.parametrize('structures', [None, [], _dimers()[:-1], _dimers() * 2, [object()]])
def test_fps_needs_exactly_one_matching_geometry_per_row(structures):
    frames = tuple(TrainingFrame('a', '/g', i, (1, 1)) for i in range(5))
    block = dict(method='fps', features={'method': 'radial'}, max_structures=2)
    with pytest.raises(ContractError, match='structures'):
        check_training_selector(block, frames, structures=structures)
    with pytest.raises(ContractError, match='numbers'):
        check_training_selector(block, _frames(), structures=_dimers())


def test_fps_replay_uses_normalized_settings_and_needs_no_geometries(tmp_path):
    shard = tmp_path / 'train.h5'
    with h5py.File(shard, 'w') as handle:
        handle['g/energy'] = np.arange(5)
    frames = [dict(shard=str(shard), group='/g', row=i) for i in range(5)]
    policy = dict(method='fps', features={'method': 'pair_distances'}, max_atoms=4)
    args = (frames, [[1, 1, 0]] * 5, tmp_path)
    assert list(select_rows(policy, *args, split_seed=2, structures=_dimers())) == [0, 2]
    replay = dict(policy, metric='euclidean', start='centroid')
    assert list(select_rows(replay, *args, split_seed=2)) == [0, 2]
    for changes in [dict(metric='cosine'), dict(features={'method': 'radial'}), dict(start='random')]:
        with pytest.raises(ValueError, match='settings'):
            select_rows(dict(policy, **changes), *args, split_seed=2)


def test_fps_checks_geometry_and_metric_compatibility_before_a_budget_is_binding():
    from ase import Atoms

    block = dict(method='fps', features={'method': 'radial'}, metric='cosine', max_structures=2)
    frames = (TrainingFrame('a', 'g', 0, (1,)),)
    with pytest.raises(ContractError, match='cosine.*nonzero'):
        check_training_selector(block, frames, structures=[Atoms('H')])


def x_positions(atoms, *, species, settings):
    """One number per atom, so that a structure's coordinates spell out its local environments."""
    return atoms.positions[:, :1] * settings.get('scale', 1)


def _spelled(*structures):
    """Structures of (element, environment) atoms, with their training frames."""
    from ase import Atoms

    structures = [Atoms([z for z, _ in atoms], positions=[[x, 0, 0] for _, x in atoms]) for atoms in structures]
    return structures, tuple(TrainingFrame('a', '/g', i, tuple(int(z) for z in a.numbers))
                             for i, a in enumerate(structures))


def _spelled_policy(**settings):
    return dict(dict(method='environments', features={'method': f'{__name__}.x_positions'}, tolerance=0.5), **settings)


def test_environment_selection_keeps_frames_that_together_hold_every_environment():
    # Frame 5 alone holds H at 9, and frame 2 alone holds O at 3. O at 0 is distinct from H at 0.
    structures, frames = _spelled([(1, 0), (8, 0)], [(1, 0), (8, 0.2)], [(1, 0), (8, 3)], [(1, 0.1), (8, 0)],
                                  [(1, 0), (8, 0.1)], [(1, 9), (8, 0)])
    # Any third frame completes the draw, so it changes with the seed.
    draws = {tuple(check_training_selector(_spelled_policy(max_structures=3), frames, structures=iter(structures),
                                           split_seed=seed)) for seed in range(20)}
    assert len(draws) > 2 and all(len(rows) == 3 and {2, 5} < set(rows) for rows in draws)


def test_environment_selection_spends_an_atom_budget_where_it_adds_the_most_per_atom():
    big = [(1, x) for x in range(6)]
    structures, frames = _spelled(big, [(1, 0), (1, 1), (1, 2)], [(1, 3), (1, 4), (1, 5)], [(1, 0)] * 6)
    assert list(check_training_selector(_spelled_policy(max_structures=1), frames, structures=structures)) == [0]
    structures, frames = _spelled(big + [(1, 0)] * 6, *([(z.number, z.x) for z in atoms] for atoms in structures[1:]))
    assert list(check_training_selector(_spelled_policy(max_atoms=6), frames, structures=structures)) == [1, 2]


def test_environment_selection_covers_each_set_of_elements_within_its_share():
    binary = [[(3, 0), (17, 0)]] * 8 + [[(3, 5), (17, 0)]]
    ternary = [[(3, 0), (11, 0), (17, 0)]] * 3 + [[(3, 7), (11, 0), (17, 0)], [(3, 0), (11, 8), (17, 0)]]
    structures, frames = _spelled(*binary, *ternary)
    policy = _spelled_policy(max_structures=6, group_by='elements', share='equal')
    for seed in range(5):
        rows = check_training_selector(policy, frames, structures=structures, split_seed=seed)
        assert {8, 12, 13} < set(rows) and sum(row < 9 for row in rows) == 3 == sum(row >= 9 for row in rows)


@pytest.mark.science
def test_environment_selection_keeps_the_only_cell_with_an_antisite_pair():
    from ase.build import bulk

    rng = np.random.default_rng(3)
    structures = []
    for i in range(30):
        atoms = bulk('NaCl', 'rocksalt', a=5.64, cubic=True).repeat(2)
        atoms.set_cell(atoms.cell * rng.uniform(0.97, 1.03), scale_atoms=True)
        atoms.positions += rng.normal(scale=0.08, size=atoms.positions.shape)
        structures.append(atoms)
    anion = next(j for j in np.argsort(-structures[17].get_distances(0, range(64), mic=True))
                 if structures[17].numbers[j] == 17)
    structures[17].numbers[[0, anion]] = 17, 11
    frames = tuple(TrainingFrame('a', '/g', i, tuple(int(z) for z in a.numbers)) for i, a in enumerate(structures))
    for seed in range(5):
        assert 17 in check_training_selector(ENVIRONMENTS, frames, structures=structures, split_seed=seed)


def test_environment_coverage_is_recorded_once_and_replayed_without_geometries(tmp_path, capsys):
    shard = tmp_path / 'train.h5'
    with h5py.File(shard, 'w') as handle:
        handle['g/energy'] = np.arange(4)
    structures, frames = _spelled([(3, 0), (17, 0)], [(3, 5), (17, 0)], [(3, 5), (11, 0), (17, 9)],
                                  [(3, 0), (11, 0), (17, 9)])
    records = [dict(shard=str(shard), group='/g', row=i) for i in range(4)]
    args = (_spelled_policy(max_structures=2), records, [frame.numbers for frame in frames], tmp_path)
    rows = select_rows(*args, split_seed=2, structures=structures)
    assert len(rows) == 2 and min(rows) < 2 <= max(rows)
    record = json.loads((tmp_path / 'training_selection.json').read_text())['environments']
    # Li at 0 and at 5, Cl at 0 and at 9, and Na. The mixture alone holds Na and Cl at 9.
    assert (record['found'], record['selected']) == (5, 5)
    assert record['element_sets'] == [
        dict(elements=['Li', 'Cl'], frames=2, selected_frames=1, found=3, selected=2, found_only_here=1),
        dict(elements=['Li', 'Na', 'Cl'], frames=2, selected_frames=1, found=4, selected=3, found_only_here=2)]
    assert 'kept 5 of 5 local environments in 2 of 4' in capsys.readouterr().out
    assert list(select_rows(*args, split_seed=2)) == list(rows) and not capsys.readouterr().out
    with pytest.raises(ValueError, match='settings'):
        select_rows(dict(args[0], tolerance=0.4), *args[1:], split_seed=2)


def test_environment_selection_checks_the_descriptor_before_a_budget_is_binding():
    structures, frames = _spelled([(1, 0)], [(1, 5)])
    policy = _spelled_policy(max_structures=2)
    assert list(check_training_selector(policy, frames, structures=iter(structures))) == [0, 1]
    policy['features']['settings'] = {'scale': float('inf')}
    with pytest.raises(ContractError, match='NaN or infinity'):
        check_training_selector(policy, frames, structures=[structures[1], structures[1]])
    with pytest.raises(ContractError, match='structures'):
        check_training_selector(policy, frames)

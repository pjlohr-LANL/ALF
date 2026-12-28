"""Training subsets use only eligible rows, preserve elements and replay against the same label sources."""

import json

import h5py
import numpy as np
import pytest

from alframework.testing import ContractError, check_training_selector
from alframework.ml_interfaces.training_selection import TrainingFrame, select_rows, validate_training_selection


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
@pytest.mark.parametrize('in_master, reason', [(True, 'ML configuration'), (False, 'declare')])
def test_preflight_refuses_an_ignored_training_selection(tmp_path, monkeypatch, in_master, reason):
    from tests.helpers.driver import LOOP, restart_tasks, run_alf_driver

    config = {'training_selection': {'method': 'random', 'max_structures': 2}}
    options = config if in_master else {'ml_config': config}
    with pytest.raises(ValueError, match=f'training_selection.*{reason}'):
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

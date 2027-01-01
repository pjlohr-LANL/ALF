"""Atoms group by element and distance, and the first structures in a cover hold every group."""

import numpy as np
import pytest

from alframework.tools import environment_cover
from alframework.tools.environment_cover import cover_order, environment_groups


@pytest.mark.parametrize('block', [1, 7, 10_000])
def test_atoms_share_a_group_only_within_twice_the_tolerance_and_never_across_elements(monkeypatch, block):
    monkeypatch.setattr(environment_cover, 'BLOCK_ATOMS', block)
    monkeypatch.setattr(environment_cover, 'BLOCK_DISTANCES', 5)
    rng = np.random.default_rng(4)
    channels, vectors = rng.integers(0, 2, 120), rng.uniform(0, 3, (120, 2))
    # One atom per structure exposes the group of each atom.
    groups, count = environment_groups(((channels[[i]], vectors[[i]]) for i in range(120)), 0.5)
    labels = np.concatenate(groups)
    assert len(groups) == len(labels) == 120 and set(labels) == set(range(count)) and 2 < count < 120
    for label in range(count):
        members = labels == label
        assert len(set(channels[members])) == 1
        assert np.linalg.norm(vectors[members][:, None] - vectors[members], axis=-1).max() <= 1.0
    # A shift apart by more than the tolerance is a new environment in any order.
    for x in (0.49, 0.51):
        pair = [(np.array([0]), np.array([[value]])) for value in (0.0, x)]
        assert environment_groups(iter(pair), 0.5)[1] == environment_groups(reversed(pair), 0.5)[1] == 1 + (x > 0.5)


@pytest.mark.science
@pytest.mark.parametrize('scale, offset', [(1, 0), (1, 1e5), (1, 1e8), (1e25, 0), (4e-23, 0)])
def test_groups_do_not_depend_on_what_single_precision_can_resolve(monkeypatch, scale, offset):
    monkeypatch.setattr(environment_cover, 'BLOCK_ATOMS', 1)  # The second structure is compared with stored centers.
    monkeypatch.setattr(environment_cover, 'BLOCK_DISTANCES', 36)
    # With the largest offset, even double precision loses the separation when subtracting squared norms.
    vectors = (np.arange(12.)[:, None] + offset) * scale
    first = (np.zeros(12, dtype=int), vectors)
    second = (np.zeros(12, dtype=int), vectors + 0.2 * scale)
    groups, count = environment_groups(iter([first, second]), 0.4 * scale)
    assert len(groups) == 2 and count == 12
    for group in groups:
        np.testing.assert_array_equal(group, np.arange(12))


@pytest.mark.science
def test_repeated_environments_with_large_offsets_keep_their_centers_and_resolve_ties_in_order(monkeypatch):
    monkeypatch.setattr(environment_cover, 'BLOCK_ATOMS', 1)
    # The first two frames create centers. The third is equidistant and must join the first center.
    frames = [(np.array([0]), np.array([[1e8 + x]])) for x in (0, 1, 0.5, 1, 0)]
    groups, count = environment_groups(iter(frames), 0.5)
    assert count == 2 and len(groups) == len(frames)
    np.testing.assert_array_equal(groups, [[0], [1], [0], [1], [0]])


@pytest.mark.science
@pytest.mark.parametrize('tolerance', [2.1e19, 2.3e19])
def test_environment_groups_keep_the_nearest_center_when_only_its_score_overflows(monkeypatch, tolerance):
    monkeypatch.setattr(environment_cover, 'BLOCK_ATOMS', 1)
    # The last atom is 2e19 from the first center and 2.25e19 from the second.
    # Only the first center's squared norm overflows in single precision.
    frames = [(np.array([0]), np.array([[x]])) for x in (3e19, -1.25e19, 1e19)]
    groups, count = environment_groups(frames, tolerance)
    assert count == 2 and len(groups) == len(frames)
    np.testing.assert_array_equal(groups, [[0], [1], [0]])


def test_a_tolerance_that_separates_every_atom_stops_with_the_setting_to_change(monkeypatch):
    monkeypatch.setattr(environment_cover, 'MAX_GROUPS', 5)
    monkeypatch.setattr(environment_cover, 'BLOCK_ATOMS', 2)
    atoms = ((np.array([i % 2]), np.array([[float(i)]])) for i in range(20))
    with pytest.raises(ValueError, match='training_selection.tolerance 0.1 .* 5 local environments.*Increase'):
        environment_groups(atoms, 0.1)


def test_a_cover_starts_with_the_most_new_groups_per_cost_and_then_keeps_the_order_given():
    groups = [np.array(g) for g in ([0], [0, 1, 2], [2, 3], [0, 1, 2], [3, 4], [1])]
    # Structure 1 ties with 3 and comes first. Structure 4 then adds two groups, which leaves nothing for the rest.
    assert cover_order([5, 1, 3, 0, 2, 4], groups, [1] * 6) == [1, 4, 5, 3, 0, 2]
    assert cover_order([5, 3, 1, 0, 2, 4], groups, [1] * 6) == [3, 4, 5, 1, 0, 2]
    # At this cost, structure 1 adds less per atom than the small ones.
    assert cover_order(range(6), groups, [1, 9, 1, 9, 1, 1]) == [2, 0, 4, 5, 1, 3]

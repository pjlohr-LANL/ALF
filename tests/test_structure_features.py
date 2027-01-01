"""Structural features preserve geometric symmetries and comparable channels across training rows."""

import numpy as np
import pytest
from ase import Atoms
from ase.neighborlist import neighbor_list

from alframework.tools.farthest_point import farthest_point_order
from alframework.tools.structure_features import atom_vectors, feature_matrix, validate_features


@pytest.mark.science
def test_pair_distances_sort_each_element_pair_independently_of_atom_order_and_orientation():
    original = Atoms('OHH', positions=[[0, 0, 0], [0, 4, 0], [3, 0, 0]])
    moved = original[[2, 0, 1]]
    moved.rotate(40, 'y')
    moved.translate([2, -3, 4])
    features = validate_features({'method': 'pair_distances'})
    result = feature_matrix(iter([original, moved]), features, species=(1, 8))
    np.testing.assert_allclose(result, [[5, 3, 4], [5, 3, 4]])


@pytest.mark.parametrize('other, reason', [
    (Atoms('H'), 'at least two'),
    (Atoms('OH', cell=[6, 6, 6], pbc=[False, True, False]), 'nonperiodic'),
    (Atoms('H2'), 'composition'),
])
def test_pair_distances_refuse_incompatible_geometries(other, reason):
    with pytest.raises(ValueError, match=reason):
        feature_matrix([Atoms('OH'), other], validate_features({'method': 'pair_distances'}), species=(1, 8))


@pytest.mark.science
def test_radial_means_count_periodic_images_and_average_over_centers_of_each_element():
    # One of two H centers has an O neighbor. The isolated O sees its two nearest periodic images.
    molecule = Atoms('OHH', positions=[[0, 0, 0], [1, 0, 0], [5, 0, 0]])
    chain = Atoms('O', cell=[2, 5, 5], pbc=[True, False, False])
    features = validate_features({'method': 'radial', 'cutoff': 4, 'radial_bins': 3})
    result = feature_matrix([molecule, chain], features, species=(1, 8))
    neighbor = (0.5 + np.sqrt(2) / 4) * np.exp([-1 / 8, -1 / 8, -9 / 8])
    images = np.array([np.exp(-0.5), 1, np.exp(-0.5)])
    zero = np.zeros(3)
    np.testing.assert_allclose(result, [np.r_[zero, neighbor / 2, neighbor, zero],
                                        np.r_[zero, zero, zero, images]])


@pytest.mark.science
def test_radial_features_are_invariant_under_periodic_wrapping_and_atom_permutation():
    frame = Atoms('HO', positions=[[0, 0, 0], [0.8, 1.2, 0]], cell=[[6, 0, 0], [1, 7, 0], [0, 0, 8]], pbc=True)
    moved = frame[[1, 0]]
    moved.positions[0] += frame.cell[1]
    features = validate_features({'method': 'radial'})
    assert features == dict(method='radial', cutoff=5., radial_bins=12, pooling='element_mean')
    result = feature_matrix([frame, moved], features, species=(1, 8))
    assert result.shape == (2, 48) and result[0].max() > 0
    np.testing.assert_allclose(result[1], result[0], atol=1e-12)


@pytest.mark.science
@pytest.mark.parametrize('cell', [[[4, 0, 0], [3, 3.5, 0], [-2, 3, 5]], [[4, 0, 0], [4, 0, 0], [0, 0, 0]]],
                         ids=['skewed', 'singular'])
def test_nonperiodic_radial_features_and_fps_ties_ignore_the_cell(cell):
    free = Atoms('HO', positions=[[1, 2, 3], [1.2, 3.4, 4.2]])
    boxed = free.copy()
    boxed.set_cell(cell)
    reference = Atoms('HO', positions=[[0, 0, 0], [2.5, 1.5, 0.7]])
    vectors = feature_matrix([free, boxed, reference], validate_features({'method': 'radial'}), species=(1, 8))
    assert not np.array_equal(vectors[0], vectors[2])
    np.testing.assert_array_equal(vectors[0], vectors[1])
    np.testing.assert_array_equal(farthest_point_order(vectors, 3, initial=[2]), [2, 0, 1])


@pytest.mark.science
@pytest.mark.parametrize('translated', [(3.5, 4.5), (11.5, 0.5)])
def test_periodic_radial_features_preserve_fps_ties_under_translation(translated):
    # The first two pairs have exactly the same separation, even across the cell boundary.
    frames = [Atoms('HH', positions=[[x, 0, 0], [y, 0, 0]], cell=[12, 12, 12], pbc=True)
              for x, y in [(0, 1), translated, (0, 2.5)]]
    vectors = feature_matrix(frames, validate_features({'method': 'radial'}), species=(1,))
    np.testing.assert_array_equal(farthest_point_order(vectors, 2), [0, 2])
    np.testing.assert_array_equal(vectors[0], vectors[1])


@pytest.mark.science
@pytest.mark.parametrize('pbc', [(True, True, True), (True, False, True), (False, True, False), (False, False, False)])
@pytest.mark.parametrize('cell', [np.diag([2.5, 9, 14]), [[4, 0, 0], [3, 3.5, 0], [-2, 3, 5]]], ids=['thin', 'skewed'])
def test_radial_vectors_count_every_neighbor_that_ase_finds(cell, pbc):
    # Both cells are thinner than the cutoff, so atoms neighbor their own images. Some atoms start outside the cell.
    rng = np.random.default_rng(5)
    atoms = Atoms('OHOHH', positions=rng.uniform(-3, 5, (5, 3)), cell=cell, pbc=pbc)
    features = validate_features({'method': 'radial', 'cutoff': 5, 'radial_bins': 3}, per_atom=True)
    (channels, vectors), = atom_vectors([atoms], features, species=(1, 8))
    expected = np.zeros((5, 2, 3))
    for i, j, distance in zip(*neighbor_list('ijd', atoms, 5.0)):
        weights = np.exp(-0.5 * ((distance - np.array([0, 2.5, 5])) / 2.5) ** 2)
        expected[i, channels[j]] += weights * (1 + np.cos(np.pi * distance / 5)) / 2
    assert expected.any()
    np.testing.assert_allclose(vectors, expected.reshape(5, 6), atol=1e-12)


def describe(atoms, *, species, settings):
    assert species == (1, 8)
    return settings.get('output', atoms.positions[:, :2] * settings.get('scale', 1))


CUSTOM = f'{__name__}.describe'


def test_custom_features_accept_structure_vectors_or_pool_per_atom_rows_by_element():
    frames = [Atoms('OHH', positions=[[1, 2, 7], [3, 4, 7], [7, 8, 7]]), Atoms('H', positions=[[1, 3, 0]])]
    options = validate_features(dict(method=CUSTOM, settings={'output': [3, 1]}))
    np.testing.assert_array_equal(feature_matrix(frames, options, species=(1, 8)), [[3, 1], [3, 1]])
    options = validate_features(dict(method=CUSTOM, pooling='element_mean', settings={'scale': 2}))
    np.testing.assert_array_equal(feature_matrix(frames, options, species=(1, 8)), [[10, 12, 2, 4], [2, 6, 0, 0]])


def atom_numbers(atoms, *, species, settings):
    return atoms.numbers


def test_custom_structure_vectors_must_have_the_same_width_across_compositions():
    features = validate_features(dict(method=f'{__name__}.atom_numbers'))
    with pytest.raises(ValueError, match='frame 1.*width 1.*width 2'):
        feature_matrix([Atoms('OH'), Atoms('H')], features, species=(1, 8))


@pytest.mark.parametrize('block, key', [
    (None, 'features'), ({}, 'method'), (dict(method='numpy.pi'), 'method'),
    (dict(method='numpy.mean'), 'method'), (dict(method='pair_distances', cutoff=3), 'cutoff'),
    (dict(method='radial', cutoff=0), 'cutoff'), (dict(method='radial', cutoff=np.inf), 'cutoff'),
    (dict(method='radial', radial_bins=1), 'radial_bins'), (dict(method='radial', radial_bins=True), 'radial_bins'),
    (dict(method='radial', pooling='none'), 'pooling'), (dict(method=CUSTOM, pooling='sum'), 'pooling'),
    (dict(method=CUSTOM, settings=[]), 'settings'),
])
def test_features_reject_unsupported_settings_before_training(block, key):
    with pytest.raises(ValueError, match=f'training_selection.*{key}'):
        validate_features(block)


@pytest.mark.parametrize('pooling, output', [
    ('none', []), ('none', 1), ('none', [np.nan]), ('none', [1j]), ('none', [[1, 2]]),
    ('element_mean', [[1], [np.inf]]), ('element_mean', [[1, 2]]), ('element_mean', [1, 2]),
    ('element_mean', [[1], [2, 3]]),
])
def test_features_reject_nonfinite_or_misshapen_custom_outputs(pooling, output):
    features = validate_features(dict(method=CUSTOM, pooling=pooling, settings={'output': output}))
    with pytest.raises(ValueError, match='training_selection.features'):
        feature_matrix([Atoms('OH')], features, species=(1, 8))


@pytest.mark.parametrize('structure, reason', [
    (Atoms(), 'contain atoms'), (Atoms('O', positions=[[0, np.nan, 1]]), 'coordinates'),
    (Atoms('H', pbc=[True, False, False]), 'cell'), (Atoms('He'), 'atomic numbers'),
])
def test_feature_errors_locate_the_malformed_structure(structure, reason):
    with pytest.raises(ValueError, match=f'training_selection.features.*frame 1.*{reason}'):
        feature_matrix([Atoms('H'), structure], validate_features({'method': 'radial'}), species=(1, 8))


@pytest.mark.science
@pytest.mark.parametrize('cutoff', [5.0, 6.0])
def test_one_neighbor_changes_a_radial_vector_by_an_amount_set_by_its_distance_and_the_cutoff(cutoff):
    features = validate_features({'method': 'radial', 'cutoff': cutoff}, per_atom=True)
    for distance in (2.0, cutoff / 2, 4.0):
        structures = [Atoms('OH', positions=[[0, 0, 0], [distance, 0, 0]])]
        (channels, vectors), = atom_vectors(structures, features, species=(1, 8))
        assert channels.tolist() == [1, 0] and vectors.shape == (2, 24)
        # The user guide gives this size, so that users can choose a tolerance.
        expected = 0.67 * (1 + np.cos(np.pi * distance / cutoff))
        np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), expected, rtol=0.01)


BUFFER = np.zeros((2, 1))


def reused_buffer(atoms, *, species, settings):
    BUFFER[:] = atoms.positions[:, :1]
    return BUFFER


def test_atom_vectors_keep_each_structures_values_when_a_custom_function_reuses_its_array():
    features = validate_features({'method': f'{__name__}.reused_buffer'}, per_atom=True)
    structures = [Atoms('H2', positions=[[x, 0, 0], [x + 1, 0, 0]]) for x in (0, 5)]
    held = list(atom_vectors(structures, features, species=(1,)))
    assert [vectors.ravel().tolist() for _, vectors in held] == [[0, 1], [5, 6]]

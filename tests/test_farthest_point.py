"""Farthest-point sampling measures separation from the nearest selected row under the chosen distance."""

import numpy as np
import pytest

from alframework.tools.farthest_point import farthest_point_order


@pytest.mark.science
def test_fps_updates_the_nearest_distance_and_breaks_ties_in_row_order():
    # After choosing 6, 13 and 0, row 1 is closer to 0 than row 10 is to 13.
    features = np.array([[0], [1], [6], [10], [13]])
    np.testing.assert_array_equal(farthest_point_order(features, 5), [2, 4, 0, 3, 1])
    np.testing.assert_array_equal(farthest_point_order(np.zeros((5, 2)), 3), [0, 1, 2])


@pytest.mark.science
def test_cosine_distinguishes_directions_and_handles_a_zero_centroid():
    vectors = [[1, 0], [20, 0], [0, 1]]
    np.testing.assert_array_equal(farthest_point_order(vectors, 2), [0, 1])
    np.testing.assert_array_equal(farthest_point_order(vectors, 2, metric='cosine'), [0, 2])
    opposed = [[1, 0], [0, -1], [-1, 0], [0, 1]]
    np.testing.assert_array_equal(farthest_point_order(opposed, 3, metric='cosine'), [0, 2, 1])
    with pytest.raises(ValueError, match='cosine.*nonzero'):
        farthest_point_order([[1], [0]], 2, metric='cosine')


@pytest.mark.science
def test_fps_order_does_not_change_when_every_feature_shares_a_large_offset():
    # Squares near 1e16 carry rounding errors as large as these distances, and the integer grid has many ties.
    features = np.random.default_rng(2).integers(0, 10, (64, 3)).astype(float)
    order = farthest_point_order(features, 64)
    assert sorted(order) == list(range(64))
    np.testing.assert_array_equal(farthest_point_order(features + 1e8, 64), order)


def vertical(features, reference):
    assert not features.flags.writeable and not reference.flags.writeable
    return abs(features[:, 1] - reference[1])


def test_a_custom_metric_controls_both_the_start_and_the_traversal():
    vectors = [[1, 3], [30, 1], [3, 6]]
    np.testing.assert_array_equal(farthest_point_order(vectors, 2, metric=f'{__name__}.vertical'), [0, 2])
    np.testing.assert_array_equal(farthest_point_order(vectors, 2), [2, 1])


@pytest.mark.parametrize('output', [None, 1, [1], [[1], [2]], [-1, 2], [np.nan, 1], [np.inf, 0],
                                    ['1', '2'], [1j, 2], [True, False]])
def test_custom_distance_must_return_one_finite_nonnegative_real_per_row(output, monkeypatch):
    monkeypatch.setattr(__name__ + '.vertical', lambda features, reference: output)
    with pytest.raises(ValueError, match='metric'):
        farthest_point_order([[1], [2]], 1, metric=f'{__name__}.vertical')


def test_distance_queries_work_in_blocks(monkeypatch):
    shapes = []

    def distance(features, reference):
        shapes.append(features.shape)
        return abs(features[:, 0] - reference[0])

    monkeypatch.setattr(__name__ + '.vertical', distance)
    size = 20001
    selected = farthest_point_order(np.arange(size)[:, None], 2, metric=f'{__name__}.vertical')
    assert list(selected) == [10000, 0]
    assert max(rows for rows, cols in shapes) < size and all(cols == 1 for rows, cols in shapes)


def test_over_budget_rows_never_become_distance_references():
    # 100 cannot fit. If it counted as selected, FPS would prefer 35 over 99.
    features = [[0], [35], [99], [100]]
    result = farthest_point_order(features, 4, costs=[1, 2, 2, 4], budget=3, initial=[0])
    assert list(result) == [0, 2]


def test_centroid_start_preserves_the_molecular_seed_order_at_roundoff():
    # These squared distances differ by one ulp, but their square roots round to the same float.
    np.testing.assert_array_equal(farthest_point_order([[0, 0.1], [0.1, 1.2]], 2), [1, 0])

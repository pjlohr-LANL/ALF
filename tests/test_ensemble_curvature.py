"""Ensemble curvature checks against analytic energies with known, nonuniform second derivatives."""

import math

import pytest

from alframework.ml_interfaces import ensemble_curvature as curvature


@pytest.mark.science
def test_ensemble_curvature_uses_shared_isotropic_directions_without_changing_the_rng():
    torch = pytest.importorskip("torch")
    x = torch.zeros((2, 3), dtype=torch.float64, requires_grad=True)
    state = torch.get_rng_state()

    def identical():
        for offset in (0., 7.):
            yield x.square().sum() + offset

    zero, = curvature.ensemble_curvature(identical, x, [2], 4, 3)
    assert zero["uncertainty"] == {"ensemble_hessian": 0., "ensemble_hvp_rms": 0.}

    def opposite():
        # The members agree on energy and forces at the origin. Each component has curvature ±2 eV/Å².
        yield x.square().sum()
        yield -x.square().sum()

    observed, = curvature.ensemble_curvature(opposite, x, [2], 4, 3)
    assert torch.equal(state, torch.get_rng_state())
    # Four of the six directions. Each has mean square 1 per component, so an isotropic Hessian gives an exact score.
    assert observed["uncertainty"]["ensemble_hvp_rms"] == pytest.approx(2)
    assert observed["uncertainty"]["ensemble_hessian"] == pytest.approx(2 / math.sqrt(6))


@pytest.mark.science
def test_ensemble_probes_cover_each_structure_once_and_ignore_constant_and_linear_terms():
    torch = pytest.importorskip("torch")
    x = torch.zeros((8, 3), dtype=torch.float64, requires_grad=True)

    def energies():
        yield torch.zeros(2)
        yield torch.stack((x[0].sum(), x[1:].sum()))
        # Off-diagonal terms occur twice in each matrix. Sum of squares is 22 and 32, respectively.
        yield torch.stack((x[0, 0].square() + 3 * x[0, 1] * x[0, 2], 4 * x[1, 2] * x[7, 0]))

    observed = curvature.ensemble_curvature(energies, x, [1, 7], 25, 5)
    assert len(observed) == 2
    for row, d, total in zip(observed, (3, 21), (22, 32)):
        # Across the three members, Var(0, 0, a) = 2 a² / 9.
        assert row["uncertainty"]["ensemble_hessian"] == pytest.approx(math.sqrt(2 * total / 9) / d)
        assert row["uncertainty"]["ensemble_hvp_rms"] == pytest.approx(math.sqrt(2 * total / (9 * d)))


@pytest.mark.science
def test_partial_ensemble_probes_are_orthogonal_across_blocks():
    torch = pytest.importorskip("torch")
    x = torch.zeros((8, 3), dtype=torch.float64)
    blocks = curvature._probe_blocks([8], 20, 7, x)
    directions = torch.cat(list(blocks)).flatten(1)
    torch.testing.assert_close(directions @ directions.T, 24 * torch.eye(20, dtype=x.dtype))


def test_ensemble_probes_depend_on_the_whole_seed():
    torch = pytest.importorskip("torch")
    x = torch.zeros((12, 3))

    def directions(seed):
        return torch.cat(list(curvature._probe_blocks([12], 32, seed, x)))

    original = directions(0)
    torch.testing.assert_close(directions(0), original)
    assert not torch.allclose(directions(1), original)
    assert not torch.allclose(directions(2**32), original)


@pytest.mark.parametrize("power", [1, 2])
def test_ensemble_curvature_refuses_nonfinite_derivatives(power):
    torch = pytest.importorskip("torch")
    x = torch.ones((1, 3), requires_grad=True)

    def energies():
        yield x.sum()
        yield (x.sum() if power == 1 else x.square().sum()) * float("nan")

    with pytest.raises(FloatingPointError, match="curvature"):
        curvature.ensemble_curvature(energies, x, [1], 2, 2)

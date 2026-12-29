"""Ensemble curvature checks against analytic energies with known, nonuniform second derivatives."""

import math

import pytest

from alframework.ml_interfaces import ensemble_curvature as curvature


def test_ensemble_curvature_defaults_to_zero_probes_and_orthogonal_directions():
    assert curvature.curvature_settings({}) == (0, "orthogonal", 0)
    assert curvature.curvature_settings({"hessian_probes": 4}) == (4, "orthogonal", 0)
    assert curvature.curvature_settings({"hessian_probes": 4, "hessian_probe_method": "gaussian"}) == (4, "gaussian", 0)


@pytest.mark.science
@pytest.mark.parametrize("method", ["gaussian", "orthogonal"])
def test_ensemble_curvature_uses_shared_isotropic_directions_without_changing_the_rng(method):
    torch = pytest.importorskip("torch")
    x = torch.zeros((2, 3), dtype=torch.float64, requires_grad=True)
    state = torch.get_rng_state()

    def identical():
        for offset in (0., 7.):
            yield x.square().sum() + offset

    zero, = curvature.ensemble_curvature(identical, x, [2], 4, method, 3)
    assert zero["uncertainty"] == {"ensemble_hessian": 0., "ensemble_hvp_rms": 0.}

    def opposite():
        # The members agree on energy and forces at the origin. Each component has curvature ±2 eV/Å².
        yield x.square().sum()
        yield -x.square().sum()

    observed, = curvature.ensemble_curvature(opposite, x, [2], 4, method, 3)
    assert torch.equal(state, torch.get_rng_state())
    expected = 2.
    if method == "gaussian":
        v, = curvature._probe_blocks([2], 4, method, 3, x)
        expected *= v.square().mean().sqrt().item()
    assert observed["uncertainty"]["ensemble_hvp_rms"] == pytest.approx(expected)
    assert observed["uncertainty"]["ensemble_hessian"] == pytest.approx(expected / math.sqrt(6))


@pytest.mark.science
def test_orthogonal_ensemble_probes_cover_each_structure_once_and_ignore_constant_and_linear_terms():
    torch = pytest.importorskip("torch")
    x = torch.zeros((8, 3), dtype=torch.float64, requires_grad=True)

    def energies():
        yield torch.zeros(2)
        yield torch.stack((x[0].sum(), x[1:].sum()))
        # Off-diagonal terms occur twice in each matrix. Sum of squares is 22 and 32, respectively.
        yield torch.stack((x[0, 0].square() + 3 * x[0, 1] * x[0, 2], 4 * x[1, 2] * x[7, 0]))

    observed = curvature.ensemble_curvature(energies, x, [1, 7], 25, "orthogonal", 5)
    assert len(observed) == 2
    for row, d, total in zip(observed, (3, 21), (22, 32)):
        # Across the three members, Var(0, 0, a) = 2 a² / 9.
        assert row["uncertainty"]["ensemble_hessian"] == pytest.approx(math.sqrt(2 * total / 9) / d)
        assert row["uncertainty"]["ensemble_hvp_rms"] == pytest.approx(math.sqrt(2 * total / (9 * d)))


@pytest.mark.science
def test_partial_orthogonal_probes_span_distinct_directions_across_blocks():
    torch = pytest.importorskip("torch")
    x = torch.zeros((8, 3), dtype=torch.float64)
    blocks = curvature._probe_blocks([8], 20, "orthogonal", 7, x)
    directions = torch.cat(list(blocks)).flatten(1)
    torch.testing.assert_close(directions @ directions.T, 24 * torch.eye(20, dtype=x.dtype))


@pytest.mark.parametrize("method", ["gaussian", "orthogonal"])
def test_ensemble_probe_seeds_do_not_repeat_directions_across_blocks(method):
    torch = pytest.importorskip("torch")
    x = torch.zeros((12, 3))

    def directions(seed):
        return torch.cat(list(curvature._probe_blocks([12], 32, method, seed, x)))

    original = directions(0)
    torch.testing.assert_close(directions(0), original)
    assert not torch.equal(directions(2**32), original)
    assert not torch.equal(directions(16)[:16], original[16:])


@pytest.mark.parametrize("power", [1, 2])
def test_ensemble_curvature_refuses_nonfinite_derivatives(power):
    torch = pytest.importorskip("torch")
    x = torch.ones((1, 3), requires_grad=True)

    def energies():
        yield x.sum()
        yield (x.sum() if power == 1 else x.square().sum()) * float("nan")

    with pytest.raises(FloatingPointError, match="curvature"):
        curvature.ensemble_curvature(energies, x, [1], 2, "gaussian", 2)

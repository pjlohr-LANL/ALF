"""Ensemble curvature checks against analytic energies with known, nonuniform second derivatives."""

import math

import pytest

from alframework.ml_interfaces import ensemble_curvature as curvature


def test_ensemble_curvature_defaults_to_zero_probes_and_orthogonal_directions():
    assert curvature.curvature_settings({}) == (0, 0, "orthogonal")
    assert curvature.curvature_settings({"hessian_probes": 4}) == (4, 0, "orthogonal")


@pytest.mark.parametrize("options, problem", [
    ({"probes": 2, "method": "unknown"}, "hessian_probe_method.*unknown"),
    ({"probes": 0}, "probes.*positive integer.*0"),
    ({"probes": -1, "method": "gaussian"}, "probes.*positive integer.*-1"),
    ({"probes": True}, "probes.*positive integer.*True"),
])
def test_ensemble_curvature_checks_probes_before_evaluating_members(options, problem):
    torch = pytest.importorskip("torch")
    x = torch.zeros((1, 3), requires_grad=True)
    with pytest.raises(ValueError, match=problem):
        curvature.ensemble_curvature(lambda: pytest.fail("unexpected model call"), x, [1], seed=0, **options)


@pytest.mark.science
def test_gaussian_ensemble_curvature_counts_every_probe_even_beyond_the_cartesian_dimension():
    torch = pytest.importorskip("torch")
    x = torch.zeros((2, 3), dtype=torch.float64, requires_grad=True)

    def energies():
        # Opposite Hessians with one diagonal entry of 2 and two off-diagonal entries of 3.
        for sign in (1, -1):
            yield sign * (x[0, 0].square() + 3 * x[0, 1] * x[1, 2])

    directions = torch.cat(list(curvature._probe_blocks([2], 19, 7, x, method="gaussian")))
    assert directions.shape == (19, 2, 3)
    expected = 4 * directions[:, 0, 0].square() + 9 * (directions[:, 0, 1].square() + directions[:, 1, 2].square())
    row, = curvature.ensemble_curvature(energies, x, [2], 19, 7, method="gaussian")
    assert row["uncertainty"]["ensemble_hvp_rms"] == pytest.approx(math.sqrt(expected.mean().item() / 6))
    assert row["uncertainty"]["ensemble_hessian"] == pytest.approx(math.sqrt(expected.mean().item()) / 6)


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
@pytest.mark.parametrize("trainable", [None, "offset", "slope"])
def test_ensemble_probes_cover_each_structure_once_and_ignore_constant_and_linear_terms(trainable):
    torch = pytest.importorskip("torch")
    x = torch.zeros((8, 3), dtype=torch.float64, requires_grad=True)
    offset = torch.zeros(2, requires_grad=trainable == "offset")
    slope = torch.ones(2, requires_grad=trainable == "slope")

    def energies():
        yield offset
        yield slope * torch.stack((x[0].sum(), x[1:].sum()))
        # Off-diagonal terms occur twice in each matrix. Sum of squares is 22 and 32, respectively.
        yield torch.stack((x[0, 0].square() + 3 * x[0, 1] * x[0, 2], 4 * x[1, 2] * x[7, 0]))

    observed = curvature.ensemble_curvature(energies, x, [1, 7], 25, 5)
    assert len(observed) == 2
    for row, d, total in zip(observed, (3, 21), (22, 32)):
        # Across the three members, Var(0, 0, a) = 2 a² / 9.
        assert row["uncertainty"]["ensemble_hessian"] == pytest.approx(math.sqrt(2 * total / 9) / d)
        assert row["uncertainty"]["ensemble_hvp_rms"] == pytest.approx(math.sqrt(2 * total / (9 * d)))


def test_ensemble_curvature_propagates_autograd_errors():
    torch = pytest.importorskip("torch")
    x = torch.ones((1, 3), requires_grad=True)

    def reject_derivative(gradient):
        raise RuntimeError("unsupported derivative")

    x.register_hook(reject_derivative)
    with pytest.raises(RuntimeError, match="unsupported derivative"):
        curvature.ensemble_curvature(lambda: (x.square().sum(), -x.square().sum()), x, [1], 2, 0)


@pytest.mark.science
def test_partial_ensemble_probes_are_orthogonal_across_blocks():
    torch = pytest.importorskip("torch")
    x = torch.zeros((8, 3), dtype=torch.float64)
    blocks = curvature._probe_blocks([8], 20, 7, x)
    directions = torch.cat(list(blocks)).flatten(1)
    torch.testing.assert_close(directions @ directions.T, 24 * torch.eye(20, dtype=x.dtype))


@pytest.mark.parametrize("method", ["orthogonal", "gaussian"])
def test_ensemble_probes_depend_on_the_whole_seed(method):
    torch = pytest.importorskip("torch")
    x = torch.zeros((12, 3))

    def directions(seed):
        return torch.cat(list(curvature._probe_blocks([12], 32, seed, x, method=method)))

    original = directions(0)
    torch.testing.assert_close(directions(0), original)
    assert not torch.allclose(directions(1), original)
    assert not torch.allclose(directions(2**32), original)
    assert not torch.allclose(directions(16)[:16], original[16:])


@pytest.mark.parametrize("evaluate", [curvature.ensemble_curvature, curvature.curvature_gradient])
@pytest.mark.parametrize("power", [0, 1, 2])
def test_ensemble_curvature_refuses_nonfinite_derivatives(evaluate, power):
    torch = pytest.importorskip("torch")
    x = torch.ones((1, 3), requires_grad=True)

    def energies():
        yield x.sum()
        if power == 0:
            yield x.new_tensor(float("nan"))
        elif power == 1:
            # Masking the nonfinite value leaves a NaN slope and a zero second derivative.
            yield torch.nan_to_num(x.sum() * float("nan"))
        else:
            yield x.square().sum() * float("nan")

    with pytest.raises(FloatingPointError, match="curvature"):
        evaluate(energies, x, [1], 2, 2)


@pytest.mark.parametrize("names", [[], "E1", [0], ["E01"], ["E2"], ["E1", "E1"], ["dE10"], ["dE11"],
                                   ["dE0_1"], ["half_squared_E1"], ["half_squared_dE02"]])
def test_excited_curvature_requires_unique_targets_on_available_states(names):
    with pytest.raises(ValueError, match="hessian_targets"):
        curvature.curvature_targets(names, 2)


@pytest.mark.science
def test_gap_curvature_cancels_shared_curvature_and_keeps_the_gradient_term_at_zero_gap():
    torch = pytest.importorskip("torch")
    x = torch.zeros((8, 3), dtype=torch.float64, requires_grad=True)
    targets = curvature.curvature_targets(["E1", "dE1_10", "half_squared_dE1_10"], 11)

    def energies():
        for slope in (1., 3.):
            # Both members predict a zero gap on the first frame. Only the second has a quadratic gap.
            a, b = x[0, 0], x[7, 1]
            lower = slope * torch.stack((a.square(), b.square()))
            gap = torch.stack((slope * a, 2 + slope * b.square()))
            yield {1: lower, 10: lower + gap}

    rows = curvature.ensemble_curvature(energies, x, [1, 7], 21, 0, targets=targets)
    assert len(rows) == 2
    # For one nonzero element the spread is half the absolute difference between members.
    # At a=0 the half-squared gap Hessian is slope², at b=0 it is 4 * slope.
    for row, d, spreads in zip(rows, (3, 21), ((2., 0., 4.), (2., 2., 4.)), strict=True):
        assert set(row["uncertainty"]) == set(curvature.curvature_signals(targets))
        for name, std in zip(targets, spreads, strict=True):
            assert row["uncertainty"][f"ensemble_hessian_{name}"] == pytest.approx(std / d)
            assert row["uncertainty"][f"ensemble_hvp_rms_{name}"] == pytest.approx(std / math.sqrt(d))


@pytest.mark.science
def test_half_squared_gap_bias_vanishes_only_where_all_three_members_agree():
    torch = pytest.importorskip("torch")
    x = torch.zeros((8, 3), dtype=torch.float32)
    x[0, 0], x[1, 0], x[7, 1] = 1.1, 0.25, 0.75
    x.requires_grad_()

    def energies():
        for scale in (1., 1., 2.):
            gap = torch.stack((x[0, 0].square(), scale * (x[1, 0] - 2 * x[7, 1]).square()))
            yield {0: x.new_zeros(2), 1: gap}

    # The second Hessian spans two probe blocks. With v = (1, -2) it is 6 * scale² * (v·x)² * v vᵀ.
    # The Frobenius norm of v vᵀ is 5, and the population spread of (1, 1, 4) is √2.
    targets = curvature.curvature_targets(["half_squared_dE01"], 2)
    scores, gradient = curvature.curvature_signal_gradient(
        "ensemble_hessian_half_squared_dE01", energies, x, [1, 7], (21, 0), targets)
    assert scores[0] == 0 and torch.count_nonzero(gradient[0]) == 0
    assert scores[1].item() == pytest.approx(30 * math.sqrt(2) * 1.25**2 / 21)
    expected = torch.zeros_like(x)
    expected[1, 0] = -60 * math.sqrt(2) * 1.25 / 21
    expected[7, 1] = -2 * expected[1, 0]
    torch.testing.assert_close(gradient, expected)


@pytest.mark.science
def test_a_linear_gap_has_zero_curvature_but_its_half_square_retains_the_slope():
    torch = pytest.importorskip("torch")
    x = torch.zeros((1, 3), dtype=torch.float64, requires_grad=True)
    targets = curvature.curvature_targets(["E0", "E1", "dE01", "half_squared_dE01"], 2)

    def energies():
        for value in (1., 3.):
            offset = x.new_tensor(2., requires_grad=True)
            slope = x.new_tensor(value, requires_grad=True)
            yield {0: offset, 1: offset + slope * x[0, 0]}

    row, = curvature.ensemble_curvature(energies, x, [1], 3, 0, targets=targets)
    for target in ("E0", "E1", "dE01"):
        assert row["uncertainty"][f"ensemble_hessian_{target}"] == 0
    # The only nonzero Hessian entry is slope², with population spread (9 - 1) / 2.
    assert row["uncertainty"]["ensemble_hessian_half_squared_dE01"] == pytest.approx(4 / 3)


@pytest.mark.science
def test_curvature_of_the_half_squared_gap_is_invariant_to_a_state_exchange():
    torch = pytest.importorskip("torch")
    x = torch.ones((2, 3), dtype=torch.float64, requires_grad=True)
    targets = curvature.curvature_targets(["half_squared_dE01", "dE01"], 2)

    def energies():
        for sign in (1., -1.):
            yield {0: -sign * x.square().sum(), 1: sign * x.square().sum()}

    row, = curvature.ensemble_curvature(energies, x, [2], 6, 1, targets=targets)
    assert row["uncertainty"]["ensemble_hvp_rms_half_squared_dE01"] == 0
    assert row["uncertainty"]["ensemble_hvp_rms_dE01"] == pytest.approx(4.)

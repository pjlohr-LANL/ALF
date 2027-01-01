"""Following QM forces downhill (``alframework.tools.qm_descent``), on surfaces with known stationary points."""
import numpy as np
import pytest

from alframework.tools.qm_descent import MAX_STEP, SOFTEST, Descent, positive_curvature

pytestmark = pytest.mark.science

#: Curvatures in eV/Å² along the motions of two atoms, from a stiff bond to a soft torsion.
STIFF = np.array([90.0, 40.0, 12.0, 5.0, 2.0, 1.5])
#: The motions, as orthogonal columns.
MOTIONS = np.linalg.qr(np.random.default_rng(3).normal(size=(6, 6)))[0]
MINIMUM = np.array([[0.1, -0.2, 0.3], [1.0, 0.5, -0.4]])


def steps_to_minimum(descent, hessian, start, limit=0.01, most=100):
    """Follow a harmonic surface and count its force evaluations, checking that the energy falls every time."""
    positions, energies = start.copy(), []
    for calls in range(1, most + 1):
        away = (positions - MINIMUM).ravel()
        energies.append(away @ hessian @ away / 2)
        forces = -(hessian @ away).reshape(-1, 3)
        if np.linalg.norm(forces, axis=1).max() <= limit:
            assert np.all(np.diff(energies) < 0)
            return calls
        step = descent.step(positions, forces)
        assert np.linalg.norm(step, axis=1).max() <= MAX_STEP * (1 + 1e-12)
        positions += step
    raise AssertionError(f'no minimum after {most} force evaluations; energies {energies[-3:]}')


def test_the_exact_curvature_goes_straight_to_the_minimum_and_an_approximate_one_saves_calculations():
    hessian = (MOTIONS * STIFF) @ MOTIONS.T
    # 2% of the way along each axis keeps the first step within the limit.
    start = MINIMUM + 0.02 * np.array([[1.0, -1.0, 1.0], [-1.0, 1.0, 1.0]])
    assert steps_to_minimum(Descent(hessian), hessian, start) == 2
    model = (MOTIONS * STIFF * [0.7, 1.3, 0.8, 1.4, 1.2, 0.7]) @ MOTIONS.T
    assert steps_to_minimum(Descent(model), hessian, start) < steps_to_minimum(Descent(), hessian, start)


def test_a_guess_keeps_each_motions_curvature_with_a_positive_sign_and_a_floor():
    values = np.array([30.0, -20.0, 0.01, -0.01, 5.0, 2.0])
    guess = positive_curvature((MOTIONS * values) @ MOTIONS.T)
    assert np.diag(MOTIONS.T @ guess @ MOTIONS) == pytest.approx([30.0, 20.0, SOFTEST, SOFTEST, 5.0, 2.0])
    assert np.linalg.eigvalsh(guess).min() == pytest.approx(SOFTEST)


def test_a_path_beside_a_saddle_point_goes_down_into_the_well():
    # E = (x² - 1)² has its maximum at 0 and wells at ±1. Newton's method would climb from 0.2, where E curves downward.
    positions = np.array([[0.2, 0.0, 0.0]])
    descent = Descent(positive_curvature(np.diag([12 * 0.2 ** 2 - 4, 1.0, 1.0])))
    energies = []
    for _ in range(40):
        x = positions[0, 0]
        energies.append((x ** 2 - 1) ** 2)
        forces = np.array([[-4 * x * (x ** 2 - 1), 0.0, 0.0]])
        if abs(forces).max() < 1e-3:
            break
        positions += descent.step(positions, forces)
    assert positions[0, 0] == pytest.approx(1.0, abs=1e-3) and max(np.diff(energies)) < 1e-6


def test_forgetting_removes_what_another_surface_taught():
    hessian = (MOTIONS * STIFF) @ MOTIONS.T
    used, fresh = Descent(hessian), Descent(hessian)
    forces = np.array([[0.3, 0.1, -0.2], [0.2, 0.4, 0.1]])
    used.step(MINIMUM, forces)
    learned = used.step(MINIMUM + 0.01, -forces)
    used.forget()
    assert used.step(MINIMUM, forces) == pytest.approx(fresh.step(MINIMUM, forces), abs=1e-14)
    assert np.abs(learned - fresh.step(MINIMUM, -forces)).max() > 1e-4
    assert not Descent().step(MINIMUM, np.zeros((2, 3))).any()

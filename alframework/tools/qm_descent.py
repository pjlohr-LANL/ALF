"""Follow QM forces downhill, one calculation at a time.

A QM calculation costs far more than the algebra here, so :class:`Descent` spends effort on needing few of them. It
starts from a guess of the curvature, such as a model's Hessian (:func:`positive_curvature`), and corrects the guess
with the change in force between calculations, as L-BFGS does (`Nocedal, Math. Comput. 35, 773 (1980)
<https://doi.org/10.1090/S0025-5718-1980-0572855-7>`_). It leaves out steps along which the energy curves downward. The
curvature then stays positive and every step points downhill, so a path that starts on a slope doesn't climb to a
saddle point.
"""
import numpy as np

#: Softest curvature in a guess, in eV/Å². Motions the guess has as softer, or flat, would take overlong first steps.
SOFTEST = 1.0
#: Curvature along every motion when there is no guess, in eV/Å². This is ASE's default for BFGS.
NO_GUESS = 70.0
#: No atom moves farther in one step, in Å. A guess from an inaccurate model can otherwise break bonds.
MAX_STEP = 0.1


def positive_curvature(hessian):
    """A curvature guess from a Hessian in eV/Å² of shape ``(3N, 3N)``: each of its motions keeps the size of its
    curvature, at least ``SOFTEST``, with a positive sign."""
    hessian = np.asarray(hessian, dtype=float)
    values, motions = np.linalg.eigh((hessian + hessian.T) / 2)
    return (motions * np.maximum(np.abs(values), SOFTEST)) @ motions.T


class Descent:
    """Steps toward a stationary point of the surface whose forces the caller supplies.

    ``curvature`` is a symmetric positive definite matrix in eV/Å² of shape ``(3N, 3N)``, or ``None`` for the same
    stiffness along every motion.
    """

    def __init__(self, curvature=None):
        from scipy.linalg import cho_factor

        self._factor = None if curvature is None else cho_factor(np.asarray(curvature, dtype=float))
        self.forget()

    def forget(self):
        """Drop what earlier forces taught, before following another surface. The curvature guess stays."""
        self._pairs, self._last = [], None

    def _guess(self, vector):
        from scipy.linalg import cho_solve

        return vector / NO_GUESS if self._factor is None else cho_solve(self._factor, vector)

    def step(self, positions, forces):
        """The displacement in Å to take from ``positions``, where the surface has ``forces`` in eV/Å."""
        position, force = (np.array(values, dtype=float).ravel() for values in (positions, forces))
        if self._last is not None:
            moved, change = position - self._last[0], self._last[1] - force
            if moved @ change > 1e-3 * np.linalg.norm(moved) * np.linalg.norm(change):
                self._pairs.append((moved, change))
        self._last = position, force
        direction, weights = force.copy(), []
        for moved, change in reversed(self._pairs):
            weights.append((moved @ direction) / (moved @ change))
            direction -= weights[-1] * change
        direction = self._guess(direction)
        for (moved, change), weight in zip(self._pairs, reversed(weights)):
            direction += moved * (weight - (change @ direction) / (moved @ change))
        direction = direction.reshape(-1, 3)
        longest = np.linalg.norm(direction, axis=1).max()
        return direction * min(1.0, MAX_STEP / longest) if longest else direction

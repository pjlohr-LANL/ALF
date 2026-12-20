"""Stand-in labelers with a quadratic energy E = ½ (x - x0)ᵀ K (x - x0), for Hessian label tests: central
differences of their forces give K exactly, so the tests check ALF's bookkeeping, not numerics."""

import numpy as np

STIFFNESS_SEED = 3
FAIL_AT = {'x': None}  # Set to a displacement's offset to make the single labeler fail there.


def stiffness(n_atoms):
    """A symmetric K, [3N, 3N], the same for every call."""
    rng = np.random.default_rng(STIFFNESS_SEED)
    a = rng.normal(size=(3 * n_atoms, 3 * n_atoms))
    return a + a.T


REFERENCE = {}


def _label(molecule, properties_list):
    atoms = molecule.get_atoms()
    reference = REFERENCE.setdefault(len(atoms), atoms.positions.copy())
    shift = (atoms.positions - reference).reshape(-1)
    if FAIL_AT['x'] is not None and np.allclose(shift, FAIL_AT['x']):
        molecule.set_converged_flag(False)
        molecule.update_metadata({'qm_error': 'stand-in failure', 'qm_error_type': 'RuntimeError'})
        return molecule
    K = stiffness(len(atoms))
    force_key = next(key for key in properties_list if key in ('forces', 'F0'))
    energy_key = next(key for key in properties_list if key in ('energy', 'E0'))
    molecule.store_results({energy_key: 0.5 * shift @ K @ shift, force_key: -(K @ shift).reshape(-1, 3)})
    molecule.set_converged_flag(True)
    molecule.update_metadata({'label_source': {'labeler': 'quadratic'}})
    return molecule


def single_task(molecule_object, QM_config, properties_list):
    return _label(molecule_object, properties_list)


def batch_task(molecule_objects, QM_config, properties_list):
    """Complete the batch out of order, including the undisplaced geometry."""
    batch_task.sizes.append(len(molecule_objects))
    return [_label(molecule, properties_list) for molecule in molecule_objects][::-1]


batch_task.sizes = []

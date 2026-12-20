"""Hessian labels in the form a run stores them.

``properties_list`` chooses one form per run:

- ``hessian``, scope ``atomic_matrix``: the full Hessian, ``[atoms, 3, atoms, 3]``, in the force units per length.
- ``hvp`` with ``hvp_probes``, scope ``atomic``: products H·v_j along k probes v_j, each ``[atoms, k, 3]``. The
  probes are unnormalized Gaussians, E[v vᵀ] = I, drawn from ``QM_config.hessian_probes = {count, seed}`` and the
  frame's molecule ID, so a frame's probes are reproducible. This is the fixed scheme of Projected Hessian
  Learning (arXiv 2603.04523), and the form that keeps storage per atom.

A labeler that computes Hessians stores either form with :func:`labels_from_hessian`; the finite-difference
labeler (:mod:`alframework.qm_interfaces.finite_difference_hessian`) computes products along the probes directly.
"""

import numpy as np

from alframework.builders.rng import seeded_rng
from alframework.tools.label_validation import HESSIAN_KEY, HVP_KEY, HVP_PROBES_KEY

SETTING = 'hessian_probes'
FORMS = ('full', 'projected')
HESSIAN_PROPERTIES = (HESSIAN_KEY, HVP_KEY, HVP_PROBES_KEY)


def hessian_form(properties_list):
    """``'full'``, ``'projected'``, or ``None``: the Hessian form ``properties_list`` stores."""
    keys = set(properties_list or {})
    if HESSIAN_KEY in keys:
        return 'full'
    return 'projected' if keys & {HVP_KEY, HVP_PROBES_KEY} else None


def require_finite_differences(properties_list, labeler):
    """Direct users of a force-only labeler to the wrapper when the run requests Hessian labels."""
    requested = sorted(set(properties_list or {}) & set(HESSIAN_PROPERTIES))
    if requested:
        raise ValueError(f'{labeler} cannot supply {requested} in properties_list directly. Set QM_task to '
                         'alframework.qm_interfaces.finite_difference_hessian.finite_difference_hessian_task '
                         'and name the force labeler in QM_config.inner_task.')


def probe_settings(QM_config, properties_list):
    """The validated ``hessian_probes`` setting, ``{count, seed}``, or ``None`` when the run stores no products.

    It is required for the projected form and refused otherwise, so it has one meaning.
    """
    form = hessian_form(properties_list)
    settings = (QM_config or {}).get(SETTING)
    if form != 'projected':
        if settings is not None:
            raise ValueError(f"QM_config.{SETTING} sets the probes of projected Hessian labels; properties_list "
                             f"stores none ({HVP_KEY!r} and {HVP_PROBES_KEY!r}).")
        return None
    if not isinstance(settings, dict) or set(settings) - {'count', 'seed'} or 'count' not in settings:
        raise ValueError(f"Projected Hessian labels need QM_config.{SETTING} = {{'count': k, 'seed': s}}; seed "
                         "defaults to 0.")
    count, seed = settings['count'], settings.get('seed', 0)
    if type(count) is not int or count < 1:
        raise ValueError(f'QM_config.{SETTING}.count must be a positive integer.')
    if type(seed) is not int or seed < 0:
        raise ValueError(f'QM_config.{SETTING}.seed must be a nonnegative integer.')
    return {'count': count, 'seed': seed}


def probes(settings, n_atoms, molecule_id):
    """The frame's probes, ``[k, atoms, 3]``: unnormalized Gaussians from the seed and the molecule ID."""
    return seeded_rng(settings['seed'], f'{molecule_id}|{SETTING}').standard_normal((settings['count'], n_atoms, 3))


def stored_products(products, directions):
    """``hvp`` and ``hvp_probes`` as stored, ``[atoms, k, 3]``, from ``[k, atoms, 3]`` products and probes."""
    return {HVP_KEY: np.ascontiguousarray(np.transpose(products, (1, 0, 2))),
            HVP_PROBES_KEY: np.ascontiguousarray(np.transpose(directions, (1, 0, 2)))}


def labels_from_hessian(hessian, properties_list, QM_config, molecule_id, n_atoms=None):
    """The results to store for a computed Hessian ``[atoms, 3, atoms, 3]`` (or ``[3N, 3N]``), in the form the
    run asks for: the full matrix, or its exact products along the frame's probes."""
    form = hessian_form(properties_list)
    if form is None:
        return {}
    matrix = np.asarray(hessian, dtype=float)
    if n_atoms is None:
        n_atoms = matrix.shape[0] // 3 if matrix.ndim == 2 else (matrix.shape[0] if matrix.ndim else 0)
    if (not n_atoms or matrix.shape not in ((3 * n_atoms, 3 * n_atoms), (n_atoms, 3, n_atoms, 3))
            or not np.isfinite(matrix).all()):
        raise ValueError(f'Expected a finite Hessian [3N, 3N] or [N, 3, N, 3] for {n_atoms} atoms, got {matrix.shape}.')
    matrix = matrix.reshape(3 * n_atoms, 3 * n_atoms)
    matrix = (matrix + matrix.T) / 2
    if form == 'full':
        return {HESSIAN_KEY: matrix.reshape(n_atoms, 3, n_atoms, 3)}
    directions = probes(probe_settings(QM_config, properties_list), n_atoms, molecule_id)
    products = (directions.reshape(len(directions), -1) @ matrix).reshape(directions.shape)
    return stored_products(products, directions)


def label_settings(QM_config):
    """``(settings, explicit)`` for recording with the run's labels: other probes would make other labels."""
    probes_setting = (QM_config or {}).get(SETTING)
    if not isinstance(probes_setting, dict):
        return {}, set()
    settings = {SETTING: {'count': probes_setting.get('count'), 'seed': probes_setting.get('seed', 0)}}
    return settings, set(settings)


def without_hessian(properties_list):
    """``properties_list`` without its Hessian entries: what a labeler computes besides them."""
    return {key: value for key, value in properties_list.items() if key not in HESSIAN_PROPERTIES}

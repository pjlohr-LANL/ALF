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
from alframework.tools.config import integer
from alframework.tools.label_validation import HESSIAN_KEY, HVP_KEY, HVP_PROBES_KEY

#: QM setting for the number and seed of projected-label probes.
SETTING = 'hessian_probes'
#: Result keys that belong to either form of the Hessian.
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
    return _probe_settings(settings)


def _probe_settings(settings):
    if not isinstance(settings, dict) or set(settings) - {'count', 'seed'} or 'count' not in settings:
        raise ValueError(f"Projected Hessian labels need QM_config.{SETTING} = {{'count': k, 'seed': s}}. "
                         f"Seed defaults to 0. Received {settings!r}.")
    return {'count': integer(settings['count'], f'QM_config.{SETTING}.count', minimum=1),
            'seed': integer(settings.get('seed', 0), f'QM_config.{SETTING}.seed', minimum=0)}


def source_settings(form, settings):
    """The form and any probe settings for a label's source, common to all frames in a run."""
    if form is None:
        return {}
    return {'form': form, **({'probes': settings} if settings else {})}


def probes(settings, n_atoms, molecule_id):
    """The frame's probes, ``[k, atoms, 3]``: unnormalized Gaussians from the seed and the molecule ID."""
    return seeded_rng(settings['seed'], f'{molecule_id}|{SETTING}').standard_normal((settings['count'], n_atoms, 3))


def stored_products(products, directions):
    """``hvp`` and ``hvp_probes`` as stored, ``[atoms, k, 3]``, from ``[k, atoms, 3]`` products and probes."""
    return {HVP_KEY: np.ascontiguousarray(np.transpose(products, (1, 0, 2))),
            HVP_PROBES_KEY: np.ascontiguousarray(np.transpose(directions, (1, 0, 2)))}


def labels_from_hessian(hessian, properties_list, QM_config, molecule_id, n_atoms=None):
    """The results to store for a computed Hessian ``[atoms, 3, atoms, 3]`` (or ``[3N, 3N]``, or ``[3N, N, 3]`` as
    MACE's calculator gives it), in the form the run asks for: the full matrix, or its exact products along the
    frame's probes."""
    form = hessian_form(properties_list)
    if form is None:
        return {}
    matrix = np.asarray(hessian, dtype=float)
    if n_atoms is None:
        n_atoms = matrix.shape[0] // 3 if matrix.ndim in (2, 3) else (matrix.shape[0] if matrix.ndim else 0)
    shapes = ((3 * n_atoms, 3 * n_atoms), (n_atoms, 3, n_atoms, 3), (3 * n_atoms, n_atoms, 3))
    if not n_atoms or matrix.shape not in shapes or not np.isfinite(matrix).all():
        raise ValueError(f'Expected a finite Hessian [3N, 3N], [N, 3, N, 3] or [3N, N, 3] for {n_atoms} atoms, got '
                         f'{matrix.shape}.')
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
    if probes_setting is None:
        return {}, set()
    settings = {SETTING: _probe_settings(probes_setting)}
    return settings, set(settings)


def without_hessian(properties_list):
    """``properties_list`` without its Hessian entries: what a labeler computes besides them."""
    return {key: value for key, value in properties_list.items() if key not in HESSIAN_PROPERTIES}

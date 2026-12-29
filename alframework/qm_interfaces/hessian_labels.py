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
from alframework.tools.config import finite_float, integer
from alframework.tools.label_validation import (HESSIAN_KEY, HVP_KEY, HVP_PROBES_KEY, validate_hessian_matrix,
                                                validate_hessian_probes, validate_hessian_values)

#: QM setting for the number and seed of projected-label probes.
SETTING = 'hessian_probes'
#: Result keys that belong to either form of the Hessian.
HESSIAN_PROPERTIES = (HESSIAN_KEY, HVP_KEY, HVP_PROBES_KEY)
#: Native methods in order of preference for projected labels.
NATIVE_METHODS = ('native_hvp', 'native')
#: Accepted values of QM_config.hessian.method.
METHODS = ('auto', *NATIVE_METHODS, 'finite_difference')


def hessian_form(properties_list):
    """``'full'``, ``'projected'``, or ``None``: the Hessian form ``properties_list`` stores."""
    keys = set(properties_list or {})
    if HESSIAN_KEY in keys:
        return 'full'
    return 'projected' if keys & {HVP_KEY, HVP_PROBES_KEY} else None


def _resolve(QM_config, properties_list, hessian_methods):
    """Choose a derivative before any calculation. Only a capability check can select a fallback."""
    block = QM_config['hessian']
    if not isinstance(block, dict) or set(block) - {'method', 'finite_difference_step'}:
        raise ValueError(f'QM_config.hessian must contain method and optionally finite_difference_step. '
                         f'Received {block!r}.')
    request = block.get('method')
    if request not in METHODS:
        raise ValueError(f'QM_config.hessian.method is {request!r}. Choose one of {METHODS}.')
    form = hessian_form(properties_list)
    if not form:
        raise ValueError('QM_config.hessian requires hessian or both hvp and hvp_probes in properties_list.')
    probe_settings(QM_config, properties_list)
    if request == 'native_hvp' and form != 'projected':
        raise ValueError("QM_config.hessian.method 'native_hvp' requires hvp and hvp_probes in properties_list.")
    step = None
    if 'finite_difference_step' in block:
        if request in NATIVE_METHODS:
            raise ValueError(f'Remove QM_config.hessian.finite_difference_step for method {request!r}.')
        step = finite_float(block['finite_difference_step'], 'QM_config.hessian.finite_difference_step',
                            positive=True, unit='in Å')
    if request != 'finite_difference':
        available = hessian_methods(QM_config, properties_list) if hessian_methods else set()
        if not isinstance(available, (set, frozenset)) or not available.issubset(NATIVE_METHODS):
            raise ValueError(f'hessian_methods returned {available!r}. Return a subset of {NATIVE_METHODS}.')
        for method in NATIVE_METHODS:
            if method == 'native_hvp' and form == 'full':
                continue
            if method in available and request in ('auto', method):
                return method, None
        if request != 'auto':
            raise ValueError(f'QM_config.hessian.method {request!r} is unsupported by the configured labeler. '
                             f'Available native methods: {sorted(available)}. Choose a supported method or '
                             'finite_difference with a force labeler.')
    if step is None:
        raise ValueError(f'QM_config.hessian.method {request!r} selects finite differences. Set '
                         'QM_config.hessian.finite_difference_step to a positive displacement in Å.')
    return 'finite_difference', step


def native_method(QM_config, properties_list, hessian_methods):
    """The native method for a labeler. Without a policy, preserve its full-matrix path."""
    if 'hessian' not in (QM_config or {}):
        return 'native' if hessian_form(properties_list) else None
    method, _ = _resolve(QM_config, properties_list, hessian_methods)
    if method == 'finite_difference':
        raise ValueError('This request needs the finite_difference_hessian_task wrapper. Run workflow preflight '
                         'to resolve QM_config.hessian before calling the task.')
    return method


def resolve_task(task_path, QM_config, properties_list, *, report=False):
    """Return the effective QM task path and resolve an opt-in Hessian policy in ``QM_config`` in place.

    Called at startup and on configuration edits. Workers receive an explicit method or the existing
    displacement wrapper and its force task. They never choose another method on a failed calculation.
    """
    from alframework.tools.config import load_module_from_string
    if 'hessian' not in QM_config:
        return task_path
    from alframework.tools.capabilities import supports
    from alframework.qm_interfaces.finite_difference_hessian import finite_difference_hessian_task

    task = load_module_from_string(task_path)
    # A task may already accept a calculator option of this name for ordinary single points.
    if not hessian_form(properties_list) and supports(task, 'hessian'):
        return task_path
    if task is finite_difference_hessian_task or {'inner_task', 'finite_difference'} & QM_config.keys():
        raise ValueError('Use QM_config.hessian with the original QM_task, or configure '
                         'finite_difference_hessian_task with inner_task and finite_difference separately.')
    methods = getattr(getattr(task, 'func', task), 'hessian_methods', None)
    method, step = _resolve(QM_config, properties_list, methods)
    if method == 'finite_difference':
        del QM_config['hessian']
        QM_config.update(inner_task=task_path, finite_difference={'step': step})
        task_path = 'alframework.qm_interfaces.finite_difference_hessian.finite_difference_hessian_task'
    else:
        QM_config['hessian'] = {'method': method}
    if report:
        probes = probe_settings(QM_config, properties_list)
        target = f"{probes['count']} products" if probes else 'full matrix'
        cost = 'ALF requests no displaced force calculations'
        if step is not None:
            extra = f"{2 * probes['count']} extra force calculations per structure" if probes else (
                '6 extra force calculations per atom')
            cost = f'{extra} at a step of {step:g} Å'
        print(f'Hessian labels: {target} via {method}, {cost}.', flush=True)
    return task_path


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


def source_settings(form, settings, *, method=None):
    """The form and any probe settings for a label's source, common to all frames in a run."""
    if form is None:
        return {}
    return {'form': form, **({'probes': settings} if settings else {}),
            **({'hessian_method': method} if method else {})}


def clear_derivatives(molecule):
    """Remove the previous derivative representation before storing a successful relabel."""
    for key in HESSIAN_PROPERTIES:
        molecule.get_results().pop(key, None)


def probes(settings, n_atoms, molecule_id):
    """The frame's probes, ``[k, atoms, 3]``: unnormalized Gaussians from the seed and the molecule ID."""
    return seeded_rng(settings['seed'], f'{molecule_id}|{SETTING}').standard_normal((settings['count'], n_atoms, 3))


def stored_products(products, directions):
    """``hvp`` and ``hvp_probes`` as stored, ``[atoms, k, 3]``, from ``[k, atoms, 3]`` products and probes."""
    products, directions = np.asarray(products), np.asarray(directions)
    if (products.ndim != 3 or products.shape[-1] != 3 or not all(products.shape)
            or products.shape != directions.shape):
        raise ValueError('Expected finite real Hessian products and probes of the same shape [k, atoms, 3]. '
                         f'Received {products.shape} and {directions.shape}.')
    validate_hessian_values(products, HVP_KEY)
    validate_hessian_probes(directions, HVP_PROBES_KEY)
    return {HVP_KEY: np.ascontiguousarray(np.transpose(products, (1, 0, 2))),
            HVP_PROBES_KEY: np.ascontiguousarray(np.transpose(directions, (1, 0, 2)))}


def labels_from_hessian(hessian, properties_list, QM_config, molecule_id, n_atoms=None, *, check_symmetry=True):
    """The results to store for a computed Hessian ``[atoms, 3, atoms, 3]`` (or ``[3N, 3N]``, or ``[3N, N, 3]`` as
    MACE's calculator gives it), in the form the run asks for: the full matrix, or its exact products along the
    frame's probes. With ``check_symmetry``, reject inconsistent triangles before symmetrizing a native
    matrix. Finite differences can give different truncation errors for each column."""
    form = hessian_form(properties_list)
    if form is None:
        return {}
    matrix = np.asarray(hessian)
    if matrix.dtype.kind not in 'iuf':
        raise ValueError(f'Expected a finite Hessian with real entries. Received dtype {matrix.dtype}.')
    matrix = matrix.astype(float, copy=False)
    if n_atoms is None:
        n_atoms = matrix.shape[0] // 3 if matrix.ndim in (2, 3) else (matrix.shape[0] if matrix.ndim else 0)
    shapes = ((3 * n_atoms, 3 * n_atoms), (n_atoms, 3, n_atoms, 3), (3 * n_atoms, n_atoms, 3))
    if not n_atoms or matrix.shape not in shapes or not np.isfinite(matrix).all():
        raise ValueError(f'Expected a finite Hessian [3N, 3N], [N, 3, N, 3] or [3N, N, 3] for {n_atoms} atoms, got '
                         f'{matrix.shape}.')
    matrix = matrix.reshape(3 * n_atoms, 3 * n_atoms)
    if check_symmetry:
        validate_hessian_matrix(matrix, HESSIAN_KEY)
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

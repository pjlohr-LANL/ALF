"""Maximize coverage of a feature space with farthest-point sampling (FPS).

Keep each row's distance to its nearest selected neighbor. Updating that vector one center at a time avoids
a square distance matrix and lets a custom distance use the same traversal as the built-ins.
"""

import numpy as np

from alframework.tools.config import configured_callable, integer


def _squared_euclidean(features, reference):
    return ((features - reference) ** 2).sum(axis=1)


def _euclidean(features, reference):
    return np.sqrt(_squared_euclidean(features, reference))


def _cosine(features, reference):
    norms = np.linalg.norm(features, axis=1)
    unit = reference / np.linalg.norm(reference)
    return 1 - np.clip(np.einsum('ij,j->i', features / norms[:, None], unit), -1, 1)


def distance_function(metric):
    """Resolve a distance accepting a matrix of rows and a reference vector, returning one distance per row."""
    if metric == 'euclidean':
        return _euclidean
    if metric == 'cosine':
        return _cosine
    if not isinstance(metric, str) or '.' not in metric:
        raise ValueError(f"training_selection.metric received {metric!r}. Use 'euclidean', 'cosine' "
                         "or the dotted name of a function accepting (features, reference).")
    return configured_callable(metric, 'training_selection.metric', None, None)


def validate_metric_features(features, metric):
    """Reject vectors for which the requested distance is undefined."""
    if metric == 'cosine' and not np.any(features, axis=1).all():
        raise ValueError("training_selection.metric 'cosine' requires nonzero vectors. "
                         "Use 'euclidean' or change the features.")


def validate_start(start):
    """Check how FPS should choose its first row."""
    if start not in ('centroid', 'random'):
        raise ValueError(f"training_selection.start must be 'centroid' or 'random'. Received {start!r}.")
    return start


def _distances(features, reference, distance, metric, rows=None):
    # Bound temporary distance arrays for wide representations as well as long trajectories.
    block_size = min(8192, max(1, 1_000_000 // features.shape[1]))
    reference.flags.writeable = False
    result = np.empty(len(features) if rows is None else len(rows))
    for offset in range(0, len(result), block_size):
        # Integer indexing copies the selected features. Gather only the current block.
        part = slice(offset, offset + block_size)
        block = features[part if rows is None else rows[part]]
        try:
            values = np.asarray(distance(block, reference))
        except (TypeError, ValueError) as exc:
            raise ValueError(f'training_selection.metric {metric!r} failed on shape {block.shape}. '
                             f'Return one distance per row. {exc}') from exc
        if (values.shape != (len(block),) or values.dtype.kind not in 'iuf'
                or not np.isfinite(values).all() or (values < 0).any()):
            raise ValueError(f'training_selection.metric {metric!r} must return {len(block)} finite nonnegative '
                             f'distances in a vector. Received shape {values.shape} and dtype {values.dtype}.')
        result[part] = values
    return result


def _first_row(features, available, metric, distance, start, rng):
    if start == 'random':
        if rng is None:
            raise ValueError("FPS start 'random' needs a NumPy random generator. Pass rng.")
        return rng.choice(np.flatnonzero(available))
    center = features.mean(axis=0)
    if metric == 'cosine' and not center.any():
        return np.argmax(available)
    # Preserve the molecular seed order when taking square roots would introduce a tie at the centroid.
    if metric == 'euclidean':
        distance = _squared_euclidean
    values = _distances(features, center, distance, metric)
    values[~available] = np.inf
    return np.argmin(values)


def _screen(features):
    """Return a function that lists the rows a new center could be nearer to than their nearest selected row.

    One matrix-vector product bounds every squared distance, and few rows pass once some are selected. The caller
    measures those directly, so rounding in the product cannot change a distance or break a tie.
    """
    norms = np.einsum('ij,ij->i', features, features)
    rounding = 2 * (features.shape[1] + 8) * np.finfo(float).eps

    def closer(row, nearest):
        scale = norms + norms[row]
        # Written so that rows whose squares overflow pass and reach the check on distances.
        return np.flatnonzero(~(scale - 2 * (features @ features[row]) - rounding * scale > nearest ** 2))

    return closer


def farthest_point_order(features, count, *, metric='euclidean', start='centroid', rng=None,
                         costs=None, budget=None, initial=()):
    """Return row indices in selection order, favoring the first input row on ties.

    Start nearest the arithmetic mean or draw a random row with the supplied NumPy generator. An explicit
    sequence of initial rows overrides the starting rule. With positive integer costs and a budget, each
    choice must fit the remaining budget. Stop when no more rows fit or the count is reached.
    """
    features = np.asarray(features, dtype=float)
    if features.ndim != 2 or not features.shape[1] or not np.isfinite(features).all():
        raise ValueError('FPS needs a finite 2D feature matrix with at least one column.')
    size = len(features)
    count = integer(count, 'FPS count', minimum=1, maximum=size)
    distance = distance_function(metric)
    validate_start(start)
    validate_metric_features(features, metric)
    features = features.view()
    features.flags.writeable = False
    if costs is None:
        costs = np.ones(size, dtype=int)
    costs = np.asarray(costs)
    if costs.shape != (size,) or costs.dtype.kind not in 'iu' or (costs <= 0).any():
        raise ValueError(f'FPS needs one positive integer cost per row. Received {costs!r}.')
    remaining = int(costs.sum()) if budget is None else integer(budget, 'FPS budget', minimum=1)
    chosen = [integer(i, 'FPS initial row', minimum=0, maximum=size - 1) for i in initial]
    remaining -= int(costs[chosen].sum())
    if remaining < 0 or len(chosen) > count or len(set(chosen)) != len(chosen):
        raise ValueError(f'FPS initial rows must be distinct and fit the count and budget. Received {chosen!r}.')

    available = costs <= remaining
    available[chosen] = False
    nearest = np.full(size, np.inf)
    updated = 0
    closer = _screen(features) if metric == 'euclidean' else None
    while len(chosen) < count and available.any():
        if chosen:
            # Include every reserved center on the first pass, then only the most recently selected row.
            for row in chosen[updated:]:
                # Every row needs a distance to the first center, so read it through views.
                rows = None if closer is None or row == chosen[0] else closer(row, nearest)
                values = _distances(features, features[row], distance, metric, rows)
                if rows is None:
                    np.minimum(nearest, values, out=nearest)
                else:
                    nearest[rows] = np.minimum(nearest[rows], values)
            updated = len(chosen)
            nearest[~available] = -1
            index = np.argmax(nearest)
        else:
            index = _first_row(features, available, metric, distance, start, rng)
        chosen.append(index)
        remaining -= int(costs[index])
        available[index] = False
        available &= costs <= remaining
    return np.asarray(chosen, dtype=np.int64)

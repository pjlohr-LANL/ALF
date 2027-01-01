"""Group atoms with similar surroundings, and find a few structures that hold every group.

Averaging a structure's atoms hides one unusual atom in a large cell, so this module compares atoms. An atom joins a
group of its element whose center is within a tolerance, or starts a new one. Centers of one element are farther apart
than the tolerance, so their number grows with the variety of the environments rather than with the number of atoms.
Only the centers stay in memory while the structures stream through in blocks. The nearest-center search imports
SciPy locally to resolve ambiguous distances.
"""

import heapq

import numpy as np

#: Atoms compared with the centers together.
BLOCK_ATOMS = 8192
#: Distances held at once while comparing a block with the centers.
BLOCK_DISTANCES = 4_000_000
#: More groups than this mean that the tolerance separates thermal motion, and the cost would grow without limit.
MAX_GROUPS = 50_000


def _nearest(vectors, centers):
    """Distance to the nearest center and its index, for each row.

    The nearest center maximizes the dot product with the row minus half the squared norm of the center.
    Screen in single precision. When rounding or overflow could change the winner, subtract coordinates
    directly to avoid cancellation even in double precision.
    """
    from scipy.spatial.distance import cdist

    distance, index = np.empty(len(vectors)), np.empty(len(vectors), dtype=int)
    half = (centers ** 2).sum(axis=1) / 2
    with np.errstate(over='ignore'):
        single, half_single = centers.T.astype(np.float32), half.astype(np.float32)
    precision = np.finfo(np.float32)
    rounding = 4 * (centers.shape[1] + 8)
    size = max(1, BLOCK_DISTANCES // max(centers.shape))
    for start in range(0, len(vectors), size):
        block = vectors[start:start + size]
        with np.errstate(over='ignore', invalid='ignore'):
            scores = block.astype(np.float32) @ single
            scores -= half_single
        best = scores.argmax(axis=1)
        # Subnormal products can lose their entire value, so include an absolute error per component.
        scale = (block ** 2).sum(axis=1) / 2 + half.max()
        bound = rounding * (precision.eps * scale + precision.tiny)
        winner = scores[np.arange(len(block)), best]
        close = (scores >= (winner - bound)[:, None]).sum(axis=1)
        # An overflowing squared norm can give the true nearest center a score of negative infinity.
        unsure = np.flatnonzero((close != 1) | ~np.isfinite(scores).all(axis=1))
        if len(unsure):
            best[unsure] = cdist(block[unsure], centers, 'sqeuclidean').argmin(axis=1)
        index[start:start + size] = best
        distance[start:start + size] = np.linalg.norm(block - centers[best], axis=1)
    return distance, index


def _assign(vectors, centers, tolerance):
    """Give each row a center within the tolerance, adding rows as centers where none is near enough."""
    known = 0 if centers is None else len(centers)
    if known:
        nearest, owner = _nearest(vectors, centers)
    else:
        nearest, owner = np.full(len(vectors), np.inf), np.empty(len(vectors), dtype=int)
    added, left = [], np.flatnonzero(nearest > tolerance)
    while len(left):
        # The farthest row first, which keeps the number of centers low.
        center = vectors[left[nearest[left].argmax()]]
        distance = np.linalg.norm(vectors[left] - center, axis=1)
        near = distance <= tolerance
        owner[left[near]] = known + len(added)
        nearest[left] = np.minimum(nearest[left], distance)
        added.append(center)
        left = left[~near]
        if known + len(added) > MAX_GROUPS:
            break
    if added:
        centers = np.vstack(([] if centers is None else [centers]) + added)
    return owner, centers


def environment_groups(atom_vectors, tolerance):
    """Group atoms by element and by the Euclidean distance between their vectors.

    ``atom_vectors`` yields each structure's element channels and one vector per atom, as
    :func:`alframework.tools.structure_features.atom_vectors` does. Return a sorted array of the distinct groups in
    each structure, and the number of groups. Every atom is within ``tolerance`` of its group's center.
    """
    centers, names, groups, waiting = {}, {}, [], []
    count = 0

    def flush():
        nonlocal count
        channels = np.concatenate([entry[0] for entry in waiting])
        vectors = np.concatenate([entry[1] for entry in waiting])
        labels = np.empty(len(channels), dtype=int)
        for element in np.unique(channels):
            rows = np.flatnonzero(channels == element)
            owner, centers[element] = _assign(vectors[rows], centers.get(element), tolerance)
            known = names.setdefault(element, [])
            new = len(centers[element]) - len(known)
            known.extend(range(count, count + new))
            count += new
            if count > MAX_GROUPS:
                raise ValueError(f'training_selection.tolerance {tolerance} separates more than {MAX_GROUPS} local '
                                 f'environments in the first {len(groups) + len(waiting)} structures. Increase it.')
            labels[rows] = np.asarray(known)[owner]
        ends = np.cumsum([len(entry[0]) for entry in waiting])
        groups.extend(np.unique(part) for part in np.split(labels, ends[:-1]))
        waiting.clear()

    size = 0
    for channels, vectors in atom_vectors:
        waiting.append((channels, vectors))
        size += len(channels)
        if size >= BLOCK_ATOMS:
            flush()
            size = 0
    if waiting:
        flush()
    return groups, count


def cover_order(members, groups, costs):
    """Reorder ``members`` so that each adds the most groups for its cost until every group is held.

    The others follow in the order given, which also settles ties. ``groups`` and ``costs`` are indexed by member.
    Gains can only shrink as groups are covered, so a member is scored again only when it reaches the top of the heap.
    """
    heap = [(-len(groups[i]) / costs[i], position, i) for position, i in enumerate(members)]
    heapq.heapify(heap)
    covered, chosen = set(), []
    while heap:
        _, position, i = heapq.heappop(heap)
        gain = len(set(groups[i].tolist()) - covered)
        if not gain:
            continue
        entry = (-gain / costs[i], position, i)
        if heap and entry > heap[0]:
            heapq.heappush(heap, entry)
            continue
        chosen.append(i)
        covered.update(groups[i].tolist())
    held = set(chosen)
    return chosen + [i for i in members if i not in held]

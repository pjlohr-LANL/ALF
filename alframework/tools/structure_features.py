"""Geometry descriptors shared by molecular seeding, local novelty and training selection.

Training consumes one ASE structure at a time. All rows use the same element channels, including
zero-filled channels for species missing from a structure. The radial basis runs on NumPy arrays
or the sampler's device tensors without importing a model backend here. The neighbor search imports SciPy locally.
"""

import math
from copy import deepcopy

import numpy as np

from alframework.tools.config import configured_callable, finite_float, integer, load_module_from_string
from alframework.tools.label_validation import validate_geometry

#: Default cutoff for the radial basis in Å.
RADIAL_CUTOFF = 5.0
#: Number of equally spaced Gaussian centers, including both endpoints.
RADIAL_BINS = 12


def pair_descriptor(coordinates, numbers):
    """Unscaled pair distances sorted within each unordered element-pair type."""
    numbers = np.asarray(numbers)
    first, second = np.triu_indices(len(numbers), 1)
    low, high = np.minimum(numbers[first], numbers[second]), np.maximum(numbers[first], numbers[second])
    distances = np.linalg.norm(coordinates[:, first] - coordinates[:, second], axis=-1)
    return np.concatenate([np.sort(distances[:, (low == a) & (high == b)], axis=1)
                           for a, b in sorted(set(zip(low.tolist(), high.tolist())))], axis=1)


def radial_weights(distances, centers, cutoff, *, backend=np):
    """Gaussian weights with a cosine envelope for neighbor distances inside the cutoff."""
    width = cutoff / (len(centers) - 1)
    radial = backend.exp(-0.5 * backend.square((distances[:, None] - centers) / width))
    envelope = 0.5 * (1 + backend.cos(math.pi / cutoff * distances))
    return radial * envelope[:, None]


def _neighbors(atoms, cutoff):
    """Return both orders of every pair closer than ``cutoff``, including periodic images, and their distances.

    A KD-tree searches the atoms and periodic images within reach of the cell. For isolated structures, use
    the original Cartesian coordinates so an unused cell cannot break ties between identical geometries.
    """
    from scipy.spatial import cKDTree

    if not atoms.pbc.any():
        first, second = cKDTree(atoms.positions).query_pairs(cutoff, output_type='ndarray').T
        distances = np.linalg.norm(atoms.positions[first] - atoms.positions[second], axis=1)
        keep = distances < cutoff
        return np.r_[first[keep], second[keep]], np.r_[second[keep], first[keep]], np.tile(distances[keep], 2)

    cell = atoms.cell.complete().array
    to_fractions = np.linalg.inv(cell)
    fractions = atoms.positions @ to_fractions
    offsets = np.where(atoms.pbc, np.floor(fractions), 0)
    fractions -= offsets
    # The cutoff in fractions of the distance between opposite faces, so skewed cells get enough images.
    reach = np.where(atoms.pbc, cutoff * np.linalg.norm(to_fractions, axis=0), 0)
    steps = [np.arange(-n, n + 1) for n in np.ceil(reach).astype(int)]
    shifts = np.stack(np.meshgrid(*steps, indexing='ij'), axis=-1).reshape(-1, 3)
    images = fractions + shifts[:, None]
    shift, owner = np.nonzero((((images >= -reach) & (images <= 1 + reach)) | ~atoms.pbc).all(axis=2))
    # A round trip through fractional coordinates can break exact distance ties. Apply only lattice translations.
    positions = atoms.positions - offsets @ cell
    image_positions = positions[owner] + (shifts @ cell)[shift]
    pairs = cKDTree(positions).sparse_distance_matrix(cKDTree(image_positions), cutoff, output_type='ndarray')
    first, second = pairs['i'], owner[pairs['j']]
    itself = (first == second) & ~shifts[shift[pairs['j']]].any(axis=1)
    keep = (pairs['v'] < cutoff) & ~itself
    return first[keep], second[keep], pairs['v'][keep]


def _radial(atoms, channels, n_species, centers, cutoff):
    first, second, distances = _neighbors(atoms, cutoff)
    rows = first * n_species + channels[second]
    values = np.zeros((len(atoms) * n_species, len(centers)))
    # Limit temporary Gaussian arrays for dense periodic cells and fine radial grids.
    block_size = max(1, 1_000_000 // len(centers))
    for start in range(0, len(rows), block_size):
        block = slice(start, start + block_size)
        weights = radial_weights(distances[block], centers, cutoff)
        if not atoms.pbc.any():
            # Preserve the order of additions for molecular descriptors across block boundaries.
            np.add.at(values, rows[block], weights)
            continue
        for k in range(len(centers)):
            values[:, k] += np.bincount(rows[block], weights[:, k], len(values))
    return values.reshape(len(atoms), -1)


def _element_mean(values, channels, n_species):
    sums = np.zeros((n_species, values.shape[1]))
    np.add.at(sums, channels, values)
    counts = np.bincount(channels, minlength=n_species)
    return (sums / np.maximum(1, counts[:, None])).ravel()


def _channels(atoms, elements, source):
    try:
        validate_geometry(atoms)
    except ValueError as exc:
        raise ValueError(f'{source} needs a valid structure. {exc}') from exc
    if atoms.pbc.any() and not atoms.pbc.all():
        # ASE completes unset cell vectors, so a missing periodic vector would create spurious neighbors.
        present = atoms.cell.any(axis=1)
        if (atoms.pbc & ~present).any() or (present.any() and np.linalg.matrix_rank(atoms.cell) != present.sum()):
            raise ValueError(f'{source} needs independent cell vectors for all periodic axes. Received {atoms!r}.')
    channels = np.searchsorted(elements, atoms.numbers)
    if (channels.max() == len(elements) or not np.array_equal(elements[channels], atoms.numbers)
            or atoms.numbers.max() > 118):
        raise ValueError(f'{source} received atomic numbers {atoms.numbers!r}. Use elements 1 to 118 in {elements}.')
    return channels


def _custom_values(output, pool, n_atoms, source):
    try:
        values = np.asarray(output)
    except (TypeError, ValueError) as exc:
        raise ValueError(f'{source} must return a rectangular numeric array. {exc}') from exc
    if pool:
        valid = values.ndim == 2 and len(values) == n_atoms
        expected = f'{n_atoms} rows'
    else:
        valid = values.ndim == 1
        expected = 'one vector'
    if not valid or not values.size or values.dtype.kind not in 'iuf':
        raise ValueError(f'{source} returned shape {values.shape} and dtype {values.dtype}. '
                         f'Return {expected} with at least one real feature.')
    # Detach a frame vector from the plug-in's reusable buffers. Pooling already makes a new array.
    return values if pool else values.astype(float, copy=True)


def validate_features(block, *, per_atom=False):
    """Return the effective descriptor settings, checking custom signatures before training.

    With ``per_atom``, the descriptor keeps one vector per atom, so it takes no ``pooling``.
    """
    if not isinstance(block, dict):
        raise ValueError(f'training_selection.features must be an object with a method. Received {block!r}.')
    method = block.get('method')
    built_in = ('radial',) if per_atom else ('pair_distances', 'radial')
    if not isinstance(method, str) or (method not in built_in and '.' not in method):
        raise ValueError(f"training_selection.features.method received {method!r}. Use "
                         f"{', '.join(map(repr, built_in))} or the dotted name of a function accepting "
                         "(atoms, *, species, settings).")
    options = {'method': method}
    if method == 'radial':
        options['cutoff'] = finite_float(block.get('cutoff', RADIAL_CUTOFF), 'training_selection.features.cutoff',
                                         positive=True, unit='in Å')
        options['radial_bins'] = integer(block.get('radial_bins', RADIAL_BINS),
                                         'training_selection.features.radial_bins', minimum=2)
    elif method != 'pair_distances':
        configured_callable(method, 'training_selection.features.method', None, species=(), settings={})
        settings = block.get('settings', {})
        if not isinstance(settings, dict):
            raise ValueError(f'training_selection.features.settings must be an object. Received {settings!r}.')
        options['settings'] = settings
    if method != 'pair_distances' and not per_atom:
        allowed = ('element_mean',) if method == 'radial' else ('none', 'element_mean')
        pooling = block.get('pooling', allowed[0])
        if pooling not in allowed:
            raise ValueError(f'training_selection.features.pooling for {method!r} must be one of {allowed}. '
                             f'Received {pooling!r}.')
        options['pooling'] = pooling
    for key in block.keys() - options.keys():
        raise ValueError(f'training_selection.features.{key} ({block[key]!r}) is not used by {method!r}. Remove it.')
    return options


def _describer(features, species):
    """Return a function giving one structure's vectors, one per atom or, from a custom function, one for the frame."""
    if features['method'] == 'radial':
        centers = np.linspace(0, features['cutoff'], features['radial_bins'])
        return lambda atoms, channels, per_atom, source: _radial(atoms, channels, len(species), centers,
                                                                 features['cutoff'])
    function = load_module_from_string(features['method'])

    def describe(atoms, channels, per_atom, source):
        output = function(atoms, species=species, settings=deepcopy(features['settings']))
        return _custom_values(output, per_atom, len(atoms), source)

    return describe


def atom_vectors(structures, features, *, species):
    """Yield each structure's element channels, which index ``species``, and one finite vector per atom.

    Pass settings from :func:`validate_features` with ``per_atom``. Structures are read one at a time.
    """
    describe, elements, width = _describer(features, species), np.asarray(species), None
    for i, atoms in enumerate(structures):
        source = f"training_selection.features {features['method']!r} at frame {i}"
        channels = _channels(atoms, elements, source)
        # The caller can hold several structures at once, so detach the rows from a plug-in's reusable buffers.
        vectors = np.array(describe(atoms, channels, True, source), dtype=float)
        if not np.isfinite(vectors).all():
            raise ValueError(f'{source} produced NaN or infinity. Return only finite features.')
        width = width or vectors.shape[1]
        if vectors.shape[1] != width:
            raise ValueError(f'{source} produced width {vectors.shape[1]}. Return width {width} for every structure.')
        yield channels, vectors


def feature_matrix(structures, features, *, species):
    """Return one finite feature vector per geometry from an iterable of ASE structures.

    Pass settings from :func:`validate_features` and the sorted tuple of distinct atomic numbers
    across the eligible structures. A custom function receives ``(atoms, species=species, settings=settings)``
    and returns a vector, or one row per atom for ``element_mean`` pooling.
    """
    method = features['method']
    pool = features.get('pooling') == 'element_mean'
    describe = None if method == 'pair_distances' else _describer(features, species)
    elements = np.asarray(species)
    rows = []
    for i, atoms in enumerate(structures):
        source = f'training_selection.features {method!r} at frame {i}'
        channels = _channels(atoms, elements, source)
        if method == 'pair_distances':
            if len(atoms) < 2 or atoms.pbc.any():
                raise ValueError(f'{source} needs a nonperiodic structure with at least two atoms. '
                                 f'Received {atoms!r}. Use radial features for other structures.')
            current = sorted(atoms.numbers.tolist())
            if not rows:
                composition = current
            elif current != composition:
                raise ValueError(f'{source} needs one composition. Received {current} after {composition}. '
                                 'Use radial features for mixed compositions.')
            values = pair_descriptor(atoms.positions[None], atoms.numbers)[0]
        else:
            values = describe(atoms, channels, pool, source)
        vector = _element_mean(values, channels, len(species)) if pool else values
        if not np.isfinite(vector).all():
            raise ValueError(f'{source} produced NaN or infinity. Return only finite features.')
        if rows and vector.size != rows[0].size:
            raise ValueError(f'{source} produced width {vector.size}. Return width {rows[0].size} for every structure.')
        rows.append(vector)
    if not rows:
        raise ValueError('training_selection.features needs at least one structure. Received 0.')
    return np.stack(rows)

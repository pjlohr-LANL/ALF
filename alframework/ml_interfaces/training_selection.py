"""Select a member's training rows after splitting, leaving its holdouts and the label archive intact.

A frame's HDF5 address survives filtering and reordering. Record the chosen addresses beside the model so a
retry can use the same selection, even for a custom method. The next round starts with all eligible labels.
"""

import hashlib
import json
from collections import Counter, defaultdict
from copy import deepcopy
from itertools import zip_longest
from pathlib import Path
from typing import NamedTuple

import numpy as np
from ase import Atoms
from ase.data import chemical_symbols

from alframework.tools.config import configured_callable, finite_float, integer, load_module_from_string
from alframework.tools.ensemble_training import previous_member_file
from alframework.tools.environment_cover import cover_order, environment_groups
from alframework.tools.farthest_point import (distance_function, farthest_point_order, validate_metric_features,
                                               validate_start)
from alframework.tools.files import write_json_atomic
from alframework.tools.label_hdf5 import shard_fingerprint
from alframework.tools.structure_features import atom_vectors, feature_matrix, validate_features

#: The selection for one ensemble member.
MANIFEST = 'training_selection.json'
#: Built-in methods, and those that read each frame's geometry.
METHODS = ('random', 'stratified', 'fps', 'environments')
GEOMETRY_METHODS = ('fps', 'environments')
#: What frames in one group have in common: the count of each element, the set of elements or the source file.
GROUPS = ('composition', 'elements', 'shard')
#: How groups divide the limit: by their size, or evenly.
SHARES = ('proportional', 'equal')


class TrainingFrame(NamedTuple):
    """One eligible row with the atomic numbers in training order, without padding."""

    shard: str
    group: str
    row: int
    numbers: tuple


def _group_options(block):
    options = {'group_by': block.get('group_by', 'composition'), 'share': block.get('share', 'proportional')}
    for key, allowed in (('group_by', GROUPS), ('share', SHARES)):
        if options[key] not in allowed:
            raise ValueError(f'training_selection.{key} must be one of {allowed}. Received {options[key]!r}.')
    return options


def validate_training_selection(ML_config):
    """Return the effective training policy, or None when the ML configuration omits it."""
    if 'training_selection' not in ML_config:
        return None
    block = ML_config['training_selection']
    if not isinstance(block, dict):
        raise ValueError(f'training_selection must be an object with a method. Received {block!r}.')
    method = block.get('method')
    options = {'method': method, 'seed': integer(block.get('seed', 0), 'training_selection.seed', minimum=0)}
    if method == 'stratified':
        options.update(_group_options(block))
    elif method == 'fps':
        options['features'] = validate_features(block.get('features'))
        options['metric'] = block.get('metric', 'euclidean')
        distance_function(options['metric'])
        options['start'] = validate_start(block.get('start', 'centroid'))
    elif method == 'environments':
        options['features'] = validate_features(block.get('features'), per_atom=True)
        options['tolerance'] = finite_float(block.get('tolerance'), 'training_selection.tolerance', positive=True)
        if 'group_by' in block:
            options.update(_group_options(block))
        elif 'share' in block:
            raise ValueError(f"training_selection.share {block['share']!r} divides the limit among groups. Set "
                             f'training_selection.group_by to one of {GROUPS}, or remove share.')
    elif method != 'random':
        if not isinstance(method, str) or '.' not in method:
            raise ValueError(f"training_selection.method received {method!r}. Use one of {METHODS} "
                             "or the dotted name of a function accepting (frames, *, rng, settings).")
        configured_callable(method, 'training_selection.method', (), rng=None, settings={})
        settings = block.get('settings', {})
        if not isinstance(settings, dict):
            raise ValueError(f'training_selection.settings must be an object. Received {settings!r}.')
        options['settings'] = settings
    limits = {'max_structures', 'max_atoms'} & block.keys()
    if len(limits) > 1 or (not limits and method in METHODS):
        raise ValueError(f'Set one of training_selection.max_structures or training_selection.max_atoms. '
                         f'Received {block!r}.')
    for key in limits:
        options[key] = integer(block[key], f'training_selection.{key}', minimum=1)
    for key in block.keys() - options.keys():
        raise ValueError(f'training_selection.{key} ({block[key]!r}) is not used by {method!r}. Remove it.')
    return options


def _group(frame, group_by):
    if group_by == 'shard':
        return frame.shard
    return tuple(sorted(frame.numbers if group_by == 'composition' else set(frame.numbers)))


def _order(frames, rng, group_by, share, environments=None, cost=None):
    """Shuffle the frames. With groups, interleave them so that every leading part of the order gives each its share.
    With ``environments``, the frames that cover a group's environments come before its others."""
    order = rng.permutation(len(frames))
    if environments is not None and group_by is None:
        return np.asarray(cover_order(order, environments, cost))
    if group_by is None:
        return order
    groups = defaultdict(list)
    for i in order:
        groups[_group(frames[i], group_by)].append(i)
    rank = np.empty(len(frames))
    for group in groups.values():
        if environments is not None:
            group = cover_order(group, environments, cost)
        # A fixed offset would put every one-frame group at the same rank, so many small groups would enter together
        # or not at all. A random one keeps their combined share.
        position = np.arange(len(group)) + rng.random()
        rank[group] = position / len(group) if share == 'proportional' else position
    return order[np.argsort(rank[order], kind='stable')]


def _elements(frames):
    return {z for frame in frames for z in frame.numbers}


def _environment_report(frames, environments, count, rows):
    """Count the local environments found and kept, in total and for each set of elements."""
    sets = defaultdict(list)
    for i, frame in enumerate(frames):
        sets[_group(frame, 'elements')].append(i)
    held = {key: set(np.concatenate([environments[i] for i in members]).tolist()) for key, members in sets.items()}
    kept, holders = set(rows), Counter(group for found in held.values() for group in found)

    def covered(members):
        return {group for i in members if i in kept for group in environments[i].tolist()}

    return {'found': count, 'selected': len(covered(rows)), 'element_sets': [
        {'elements': [chemical_symbols[z] for z in key], 'frames': len(members),
         'selected_frames': len(kept.intersection(members)), 'found': len(held[key]),
         'selected': len(covered(members)), 'found_only_here': sum(holders[group] == 1 for group in held[key])}
        for key, members in sorted(sets.items(), key=lambda item: (len(item[0]), item[0]))]}


def _geometries(frames, structures):
    """Isolate custom features from labels, metadata and mutable training data."""
    if structures is None:
        raise ValueError('This training_selection.method needs structures. Supply one ASE Atoms per training frame.')
    for i, (frame, atoms) in enumerate(zip_longest(frames, structures)):
        if frame is None or not isinstance(atoms, Atoms):
            raise ValueError(f'training_selection expects {len(frames)} ASE structures. Check entry {i}.')
        if tuple(atoms.numbers) != frame.numbers:
            raise ValueError(f'training_selection structures must match the atomic numbers in training order. '
                             f'Received {atoms.numbers!r} for frame {i}, expected {frame.numbers!r}.')
        yield Atoms(numbers=atoms.numbers, positions=atoms.positions, cell=atoms.cell, pbc=atoms.pbc)


def _budgeted(frames, options, rng, structures):
    """Return the chosen rows and, if local environments were compared, how many of them the rows hold."""
    by_atoms = 'max_atoms' in options
    cost = [len(frame.numbers) if by_atoms else 1 for frame in frames]
    budget = options['max_atoms' if by_atoms else 'max_structures']
    features = environments = None
    species = tuple(sorted(_elements(frames)))
    if options['method'] == 'fps':
        features = feature_matrix(_geometries(frames, structures), options['features'], species=species)
    elif options['method'] == 'environments':
        vectors = atom_vectors(_geometries(frames, structures), options['features'], species=species)
        if sum(cost) <= budget:
            # One frame shows whether the descriptor works before a later round needs it.
            next(vectors)
            return range(len(frames)), None
        environments, count = environment_groups(vectors, options['tolerance'])
    if sum(cost) <= budget:
        # Validate the representation now, even if the first round needs no distance traversal.
        if features is not None:
            validate_metric_features(features, options['metric'])
        return range(len(frames)), None
    if features is None:
        order = _order(frames, rng, options.get('group_by'), options.get('share'), environments, cost)
    else:
        order = range(len(frames))

    def fill(chosen):
        if features is not None:
            return farthest_point_order(features, len(frames), metric=options['metric'], start=options['start'],
                                        rng=rng, costs=cost, budget=budget, initial=sorted(chosen))
        left = budget - sum(cost[i] for i in chosen)
        for i in order:
            if left == 0:
                break
            if cost[i] <= left and i not in chosen:
                chosen.add(i)
                left -= cost[i]
        return sorted(chosen)

    def result(rows):
        return rows, None if environments is None else _environment_report(frames, environments, count, rows)

    rows = fill(set())
    uncovered = _elements(frames)
    if uncovered == _elements(frames[i] for i in rows):
        return result(rows)
    # Cover the rarest elements first so that a common composition cannot consume their budget.
    holders = defaultdict(list)
    for i in order:
        for z in set(frames[i].numbers):
            holders[z].append(i)
    reserved, remaining = set(), budget
    while uncovered:
        rare = min(uncovered, key=lambda z: (len(holders[z]), z))
        candidates = (i for i in holders[rare] if cost[i] <= remaining)
        best = max(candidates, key=lambda i: len(uncovered.intersection(frames[i].numbers)) / cost[i], default=None)
        if best is None:
            raise ValueError(f'training_selection {options!r} could not fit elements {sorted(uncovered)} from '
                             f'{len(frames)} eligible structures. Increase the budget or use a custom selector.')
        reserved.add(best)
        uncovered.difference_update(frames[best].numbers)
        remaining -= cost[best]
    return result(fill(reserved))


def _checked_positions(positions, frames, options):
    try:
        rows = [integer(i, 'training_selection row', minimum=0, maximum=len(frames) - 1) for i in positions]
    except TypeError as exc:
        raise ValueError('training_selection must return a sequence of integer row positions.') from exc
    if not rows or len(set(rows)) != len(rows):
        raise ValueError(f'training_selection must return distinct rows and at least one of {len(frames)} '
                         f'eligible structures. Received {len(rows)} rows with {len(set(rows))} distinct positions.')
    atoms = sum(len(frames[i].numbers) for i in rows)
    for key, used in (('max_structures', len(rows)), ('max_atoms', atoms)):
        if key in options and used > options[key]:
            raise ValueError(f'training_selection.{key} is {options[key]}, but the selector returned {used}. '
                             'Return fewer rows or increase the budget.')
    missing = _elements(frames) - _elements(frames[i] for i in rows)
    if missing:
        raise ValueError(f'training_selection dropped elements {sorted(missing)}. Retain at least one frame '
                         'containing each element in the training split.')
    return np.asarray(sorted(rows), dtype=int)


def training_positions(options, frames, split_seed, *, structures=None):
    """Run a validated selector on a tuple of TrainingFrame objects.

    Return sorted positions and, if the method compared local environments, a count of those found and kept.
    """
    if not frames:
        raise ValueError('training_selection needs at least one training frame. Received 0 after splitting.')
    rng = np.random.default_rng([options['seed'], int(split_seed)])
    coverage = None
    if options['method'] in METHODS:
        chosen, coverage = _budgeted(frames, options, rng, structures)
    else:
        chosen = load_module_from_string(options['method'])(frames, rng=rng, settings=deepcopy(options['settings']))
    return _checked_positions(chosen, frames, options), coverage


def _selected_files(frames, positions, sources):
    groups = {path: defaultdict(list) for path in sources}
    for i in positions:
        frame = frames[i]
        groups[frame.shard][frame.group].append(frame.row)
    return [dict(path=path, **sources[path], groups=[dict(path=group, rows=rows) for group, rows in by_group.items()])
            for path, by_group in groups.items()]


def select_rows(selection, frames, species, directory, *, split_seed, structures=None):
    """Select or replay positions within one member's eligible training rows, in their original order.

    Each entry in frames gives the shard, group and row of one frame. Species gives its atomic numbers, optionally
    padded with zeros. The methods in GEOMETRY_METHODS consume one ASE structure per eligible frame on the first
    draw only.
    Only trainers that can trace their split back to the original rows can use this feature.
    """
    options = validate_training_selection({'training_selection': selection})
    eligible = tuple(TrainingFrame(str(f['shard']), f['group'], int(f['row']), tuple(int(z) for z in numbers if z))
                     for f, numbers in zip(frames, species, strict=True))
    sources = {path: shard_fingerprint(path) for path in dict.fromkeys(f.shard for f in eligible)}
    identity = hashlib.sha256()
    for frame in eligible:
        identity.update(json.dumps(frame[:3]).encode())
    record = dict(version=1, selection=options, split_seed=int(split_seed), eligible_count=len(eligible),
                  eligible_sha256=identity.hexdigest())
    path = Path(directory) / MANIFEST
    previous = path if path.exists() else previous_member_file(directory, MANIFEST)
    if previous is not None:
        saved = json.loads(previous.read_text())
        locations = {frame[:3]: i for i, frame in enumerate(eligible)}
        try:
            rows = [locations[file['path'], group['path'], row] for file in saved['files']
                    for group in file['groups'] for row in group['rows']]
            positions = _checked_positions(rows, eligible, options)
            coverage = saved.get('environments')
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f'{previous} does not match the training split. Restore the original inputs.') from exc
    else:
        saved = None
        positions, coverage = training_positions(options, eligible, split_seed, structures=structures)
    record.update(selected_count=len(positions), selected_atoms=sum(len(eligible[i].numbers) for i in positions),
                  files=_selected_files(eligible, positions, sources))
    if coverage is not None:
        record['environments'] = coverage
    if saved is not None and record != saved:
        raise ValueError(f'{previous} does not match the current inputs or training_selection settings. '
                         'Restore the original inputs or start a new training directory.')
    if previous != path:
        write_json_atomic(path, record)
    if saved is None and coverage is not None:
        print(f"training_selection kept {coverage['selected']} of {coverage['found']} local environments in "
              f'{len(positions)} of {len(eligible)} training frames.')
    return positions

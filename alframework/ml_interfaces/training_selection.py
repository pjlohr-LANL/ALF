"""Select a member's training rows after splitting, leaving its holdouts and the label archive intact.

A frame's HDF5 address survives filtering and reordering. Record the chosen addresses beside the model so a
retry can use the same selection, even for a custom method. The next round starts with all eligible labels.
"""

import hashlib
import inspect
import json
from collections import defaultdict
from copy import deepcopy
from pathlib import Path
from typing import NamedTuple

import numpy as np

from alframework.tools.config import integer, load_module_from_string
from alframework.tools.ensemble_training import previous_member_file
from alframework.tools.files import write_json_atomic
from alframework.tools.label_hdf5 import shard_fingerprint

#: The selection for one ensemble member.
MANIFEST = 'training_selection.json'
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


def _selector(method):
    try:
        function = load_module_from_string(method)
        inspect.signature(function).bind((), rng=None, settings={})
    except (ValueError, AttributeError, ImportError, TypeError) as exc:
        raise ValueError(f"training_selection.method {method!r} must be 'random', 'stratified' or the dotted name "
                         f"of a function accepting (frames, *, rng, settings). {exc}") from exc
    return function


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
    elif method != 'random':
        _selector(method)
        settings = block.get('settings', {})
        if not isinstance(settings, dict):
            raise ValueError(f'training_selection.settings must be an object. Received {settings!r}.')
        options['settings'] = settings
    limits = {'max_structures', 'max_atoms'} & block.keys()
    if len(limits) > 1 or (not limits and method in ('random', 'stratified')):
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


def _order(frames, rng, group_by, share):
    """Shuffle the frames. With groups, interleave them so that every leading part of the order gives each its share."""
    order = rng.permutation(len(frames))
    if group_by is None:
        return order
    groups = defaultdict(list)
    for i in order:
        groups[_group(frames[i], group_by)].append(i)
    rank = np.empty(len(frames))
    for group in groups.values():
        # A fixed offset would put every one-frame group at the same rank, so many small groups would enter together
        # or not at all. A random one keeps their combined share.
        position = np.arange(len(group)) + rng.random()
        rank[group] = position / len(group) if share == 'proportional' else position
    return order[np.argsort(rank[order], kind='stable')]


def _elements(frames):
    return {z for frame in frames for z in frame.numbers}


def _budgeted(frames, options, rng):
    by_atoms = 'max_atoms' in options
    cost = [len(frame.numbers) if by_atoms else 1 for frame in frames]
    budget = options['max_atoms' if by_atoms else 'max_structures']
    if sum(cost) <= budget:
        return range(len(frames))
    order = _order(frames, rng, options.get('group_by'), options.get('share'))

    def fill(chosen):
        left = budget - sum(cost[i] for i in chosen)
        for i in order:
            if left == 0:
                break
            if cost[i] <= left and i not in chosen:
                chosen.add(i)
                left -= cost[i]
        return sorted(chosen)

    rows = fill(set())
    uncovered = _elements(frames)
    if uncovered == _elements(frames[i] for i in rows):
        return rows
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
    return fill(reserved)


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


def training_positions(options, frames, split_seed):
    """Run a validated selector on a tuple of TrainingFrame objects. Return sorted positions."""
    if not frames:
        raise ValueError('training_selection needs at least one training frame. Received 0 after splitting.')
    rng = np.random.default_rng([options['seed'], int(split_seed)])
    if options['method'] in ('random', 'stratified'):
        chosen = _budgeted(frames, options, rng)
    else:
        chosen = _selector(options['method'])(frames, rng=rng, settings=deepcopy(options['settings']))
    return _checked_positions(chosen, frames, options)


def _selected_files(frames, positions, sources):
    groups = {path: defaultdict(list) for path in sources}
    for i in positions:
        frame = frames[i]
        groups[frame.shard][frame.group].append(frame.row)
    return [dict(path=path, **sources[path], groups=[dict(path=group, rows=rows) for group, rows in by_group.items()])
            for path, by_group in groups.items()]


def select_rows(selection, frames, species, directory, *, split_seed):
    """Select or replay positions within one member's eligible training rows, in their original order.

    Each entry in frames gives the shard, group and row of one frame. Species gives its atomic numbers, optionally
    padded with zeros. Only trainers that can trace their split back to the original rows can use this feature.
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
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f'{previous} does not match the training split. Restore the original inputs.') from exc
    else:
        saved = None
        positions = training_positions(options, eligible, split_seed)
    record.update(selected_count=len(positions), selected_atoms=sum(len(eligible[i].numbers) for i in positions),
                  files=_selected_files(eligible, positions, sources))
    if saved is not None and record != saved:
        raise ValueError(f'{previous} does not match the current inputs or training_selection settings. '
                         'Restore the original inputs or start a new training directory.')
    if previous != path:
        write_json_atomic(path, record)
    return positions

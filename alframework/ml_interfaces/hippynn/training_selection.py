"""Apply ``training_selection`` to a HIPPYNN member's database after it is screened and split.

:mod:`alframework.ml_interfaces.training_selection` chooses the rows. This module maps HIPPYNN's training split back to
rows in the label shards, keeps the chosen ones and stores their positions in the database's restarter, so a
checkpoint reloads the same subset. Ground- and excited-state training and HIPPYNN fine-tuning share it.
"""

from pathlib import Path

import numpy as np

from alframework.ml_interfaces.training_selection import (GEOMETRY_METHODS, select_rows,
                                                           validate_training_selection)
from alframework.tools import ensemble_training
from alframework.tools.label_hdf5 import frame_boundary, shard_fingerprint


def check_selection_capacity(selection, fraction):
    """Reject a cap that leaves HIPPYNN's per-epoch evaluation empty even with the largest allowed subset."""
    # Every structure contains at least one atom, so either cap bounds the number of training rows.
    key = 'max_atoms' if 'max_atoms' in selection else 'max_structures'
    if key not in selection:
        return
    from alframework.ml_interfaces.hippynn.interface import check_train_eval_fraction

    limit = selection[key]
    try:
        check_train_eval_fraction(limit, fraction)
    except (TypeError, ValueError) as error:
        raise ValueError(f'training_selection.{key} {limit} and controller_options.fraction_train_eval '
                         f'{fraction!r} must allow at least one evaluation frame. Increase the limit or choose a '
                         'fraction in (0, 1] that selects a frame.') from error


def validate_selection(config, default_fraction=0.1):
    """The effective ``training_selection`` of an ML configuration, or None, checked against ``fraction_train_eval``."""
    selection = validate_training_selection(config)
    if selection is not None and ensemble_training.validated_gpus_per_member(config.get('gpus_per_member', 1)) == 1:
        fraction = (config.get('controller_options') or {}).get('fraction_train_eval', default_fraction)
        check_selection_capacity(selection, fraction)
    return selection


def _selection_structures(database, frames, species):
    """Use the screened training coordinates in the model's atom order, without zero padding."""
    from ase import Atoms

    train = database.splits['train']
    positions = train[database.coordinates_key].cpu().numpy()
    for i, (frame, numbers, xyz) in enumerate(zip(frames, species, positions, strict=True)):
        source = database._explicit_boundaries.get((frame['shard'], frame['group']))
        if source is None:
            cell, pbc = frame_boundary(train, i, database.cell_key)
        else:
            cell, pbc = frame_boundary(source, frame['row'], database.cell_key or 'cell')
        keep = numbers != 0
        yield Atoms(numbers=numbers[keep], positions=xyz[keep], cell=cell, pbc=pbc)


def source_positions(database, original_indices):
    """Return positions in source order, independent of how the trainer ordered its split."""
    indices = database.splits['train']['indices'].cpu().numpy()
    positions = np.flatnonzero(np.isin(original_indices, indices))
    if len(positions) != len(indices) or len(np.unique(original_indices)) != len(original_indices):
        raise ValueError('Cannot map the HIPPYNN training split to unique rows in the label shards.')
    return positions


def training_groups(database, positions, original_count):
    """Yield the source shard, group and zero-based rows for each ground-state group used in training."""
    offset = 0
    for shard, group, count in database.alf_frame_groups:
        left, right = np.searchsorted(positions, (offset, offset + count))
        if left < right:
            yield shard, group, (positions[left:right] - offset).tolist()
        offset += count
    if offset != original_count:
        raise ValueError('The HIPPYNN source groups do not match the original training database.')


def _training_frames(database, positions, original_count):
    if database.excited_state_properties is None:
        for shard, group, rows in training_groups(database, positions, original_count):
            for row in rows:
                yield dict(shard=shard, group=group, row=row)
    else:
        for index in positions:
            frame = database.alf_frame_manifest[index]
            yield dict(shard=frame['file'], group='/' + frame['group'].lstrip('/'), row=frame['frame'])


def record_revisit_rows(database, original_indices, context):
    """Record only the final training rows in the member's working directory."""
    from alframework.tools.revisit_frames import write_revisit_rows

    positions = source_positions(database, original_indices)
    write_revisit_rows('.', context, _training_frames(database, positions, len(original_indices)))


def apply_training_selection(database, selection, original_indices, species_key, split_seed, *,
                             energy_key='energy', quadrupole_key=None, h5_test_dir=None,
                             hessian_training=None, probe_count=None):
    """Select among this member's training rows after screening and splitting. Store the exact original positions
    in its database restarter, so neither a later archive append nor a changed selector can redraw the subset.
    Return the original positions kept for training and internal holdouts.
    """
    import torch

    train = database.splits['train']
    positions = source_positions(database, original_indices)
    # Selection pairs each source row with the corresponding training arrays, so their order must match.
    if not np.array_equal(original_indices[positions], train['indices'].cpu().numpy()):
        raise ValueError('The HIPPYNN training split must be in source order for training_selection.')
    frames = list(_training_frames(database, positions, len(original_indices)))
    species = train[species_key].cpu().numpy()
    structures = (_selection_structures(database, frames, species) if selection.get('method') in GEOMETRY_METHODS
                  else None)
    selected = select_rows(selection, frames, species, Path.cwd(), split_seed=split_seed, structures=structures)
    if len(selected) < len(positions):
        for key, values in train.items():
            train[key] = values[selected]
        train['split_indices'] = torch.arange(len(selected))

    # An external test set has its own numbering and a member can also have validation alone.
    held_out = ('test', 'valid') if h5_test_dir is None and 'test' in database.splits else ('valid',)
    splits = {key: database.splits[key]['indices'].tolist() for key in held_out}
    retained = np.isin(original_indices, [i for split in splits.values() for i in split])
    retained[positions[selected]] = True
    test_restarter = database.alf_test_restarter if h5_test_dir is not None else None
    test_files = test_restarter.kwargs['files'] if test_restarter is not None else []
    sources = [str(Path(database.directory or '.', file).absolute()) for file in database.files]
    replay = dict(fingerprints={path: shard_fingerprint(path) for path in sources + test_files},
                  inputs=database.inputs, targets=database.targets, energy_key=energy_key,
                  quadrupole_key=quadrupole_key, test_restarter=test_restarter)
    if hessian_training is not None:
        replay.update(hessian_training=hessian_training, probe_count=probe_count)
    retained_indices = np.flatnonzero(retained).tolist()
    database.restarter.kwargs.update(files=sources, selection_replay=replay, split_indices=splits,
                                     cell_key=database.cell_key, retained_indices=retained_indices)
    return retained_indices

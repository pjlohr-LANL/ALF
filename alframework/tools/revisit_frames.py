"""Keep the frames sampling sent to QM, so that new trajectories can start from them.

A builder that declares ``revisit_frames``, such as
:func:`alframework.builders.revisit_builder.revisit_builder_task`, starts from frames that sampling found uncertain.
:class:`RevisitFrames` is the coordinator's side. It exists only while a builder in use declares the feature:

- **save** each selected frame before it goes to QM. Keep its fixed atoms, tags, cell and ``info``.
  The label shard alone lacks the information needed to reconstruct the frame.
- **publish** the index when ALF promotes a model. Match saved frames to recent label rows in the final training
  splits of more than half of the ensemble members. Each trainer records its members' rows after filtering,
  splitting and selection. Members hold out different rows, so requiring all of them would leave a large ensemble
  few frames.

A sampler lets a structure's own metadata override what it records, so sampling results carried into a second
trajectory would replace that trajectory's results. The coordinator therefore notes which metadata came from the
builder (:meth:`RevisitFrames.note_builder_metadata`) and saves only that.

The files are in ``<status_path>.revisit_frames``: ``selected-<shard>-<number>.pkl`` holds frames, named by the shard
that was next when they were selected, and ``model-<id>.json`` is a model's index. Builder workers read them with
:func:`published_frames` and :func:`read_frame`, so they need the run directory, as trainers do.
"""

import functools
import json
import math
import numbers
import pickle
import re
from collections import Counter
from pathlib import Path

from alframework.tools.capabilities import require, supports, wrapped_tasks
from alframework.tools.config import integer, load_module_from_string
from alframework.tools.ensemble_training import member_directories, member_directory
from alframework.tools.files import file_key, write_bytes_atomic, write_json_atomic
from alframework.tools.label_hdf5 import frame_ids

#: Declared by builders that draw saved frames, samplers that preserve them and trainers that record training rows.
REVISIT_FRAMES = 'revisit_frames'
#: Metadata of a structure in sampling: the names of what its builder recorded.
BUILDER_METADATA = 'builder_metadata_keys'
#: How many recent label shards a builder checks unless ``recent_rounds`` says otherwise.
DEFAULT_RECENT_ROUNDS = 2
PIECE_FORMAT = 1
INDEX_FORMAT = 3  # Eligibility requires a strict majority of the ensemble.
ROWS_FILE = 'revisit_rows.json'


def recent_rounds(builder_config):
    """The number of newest shards to start from, from ``recent_rounds``."""
    return integer(builder_config.get('recent_rounds', DEFAULT_RECENT_ROUNDS), 'recent_rounds', minimum=1)


def revisit_directory(status_path):
    return Path(f'{status_path}.revisit_frames')


def check_revisits(builder, builder_config, sampler, sampler_config, master_config, ml, ml_config):
    """Check that the sampler can save frames and the trainer can identify its training rows."""
    if supports(builder, REVISIT_FRAMES):
        raise ValueError(f"{master_config['builder_task']} starts from sampled frames, and the bootstrap has none. "
                         'Make it a recipe of alframework.builders.adaptive_builder.adaptive_builder_task beside a '
                         'recipe with another builder.')
    if not any(supports(task, REVISIT_FRAMES) for task, _ in wrapped_tasks(builder, builder_config)):
        return
    if not supports(sampler, REVISIT_FRAMES):
        raise ValueError(f"A builder recipe starts from sampled frames, but {master_config['sampler_task']} doesn't "
                         f'declare {REVISIT_FRAMES!r}. Use an MLMD sampler, such as '
                         'alframework.samplers.batched_mlmd.mlmd_trajectories_task, or remove the recipe. A sampler of '
                         "your own that keeps each structure's metadata and records ranking_score declares it with "
                         f"@alf_task('sampler', declares=({REVISIT_FRAMES!r},)).")
    if 'min_time' not in sampler_config:
        raise ValueError('A builder recipe starts from sampled frames, so the sampler configuration must set min_time, '
                         'the simulated time [ps] before a frame can be selected. Its default of 0 can select a '
                         "trajectory's first frame, a near copy of the one it started from.")
    require(ml, master_config['ML_task'], REVISIT_FRAMES, 'The revisit builder')
    if 'fine_tune' in ml_config:
        block = ml_config['fine_tune']
        if not isinstance(block, dict) or not isinstance(block.get('adapter'), str):
            raise ValueError('Set fine_tune.adapter to a class that records training rows for the revisit builder.')
        adapter = block['adapter']
        if not supports(load_module_from_string(adapter), REVISIT_FRAMES):
            raise ValueError(f'fine_tune.adapter {adapter!r} does not support revisit_frames. Choose an adapter '
                             'that records training rows or remove the revisit recipe.')
    else:
        integer(ml_config.get('n_models'), 'n_models', minimum=1)


def write_revisit_rows(member_dir, context, rows):
    """Record a member's final training rows for the coordinator at promotion.

    Pass the coordinator's ``ML_config['_revisit']`` as ``context``. Each row names its source ``shard`` (absolute
    path), HDF5 ``group`` and zero-based ``row``. Store only the range of shards that can still have saved frames.
    Shard numbers keep the record usable when the run directory moves.
    """
    paths = context['paths']
    shard_ids = {path: number for number, path in enumerate(paths, context['shards'] - len(paths))}
    selected = [[shard_ids[str(row['shard'])], row['group'].lstrip('/'), int(row['row'])]
                for row in rows if str(row['shard']) in shard_ids]
    record = dict(model=context['model'], members=context['members'], shards=context['shards'], rows=selected)
    write_json_atomic(Path(member_dir) / ROWS_FILE, record, indent=None)


def _majority_rows(ensemble_dir, model):
    """The number of shards the ensemble trained from, and the rows more than half of its members trained on.

    Read only successful member directories. A partial set of records cannot establish eligibility.
    """
    members = len(member_directories(ensemble_dir))
    if not members:
        raise ValueError(f'No member directories in {ensemble_dir}.')
    trained = Counter()
    for member in range(members):
        path = Path(member_directory(ensemble_dir, member)) / ROWS_FILE
        with path.open() as handle:
            record = json.load(handle)
        if member == 0:
            shards = integer(record['shards'], 'shards', minimum=0)
        if (record['model'], record['members'], record['shards']) != (model, members, shards):
            raise ValueError(f'{path} does not match model {model:04d} with {members} members and {shards} shards.')
        trained.update({(shard, group, row) for shard, group, row in record['rows']})
    return shards, {row for row, count in trained.items() if 2 * count > members}


@functools.lru_cache(maxsize=4)
def _read_index(key):
    with open(key[0]) as handle:
        index = json.load(handle)
    # Version 1 included held-out rows. Some version 2 writers required unanimity.
    # Rebuild both from the members' training records before offering any frames.
    if index.get('format') in (1, 2):
        return None
    if index.get('format') != INDEX_FORMAT:
        raise ValueError(f'{key[0]} has an unknown format; it was written by another ALF version.')
    return index


@functools.lru_cache(maxsize=4)
def _read_piece(key):
    with open(key[0], 'rb') as handle:
        piece = pickle.load(handle)
    if piece.get('format') != PIECE_FORMAT:
        raise ValueError(f'{key[0]} has an unknown format; it was written by another ALF version.')
    return piece['frames']


def _index_path(directory, model):
    return directory / f'model-{model:04d}.json'


def _recent(index, rounds):
    return [entry for entry in index['frames'] if entry['shard'] >= index['shards'] - rounds]


def published_frames(status_path, model, rounds):
    """Return eligible frames in the most recent ``rounds`` label shards for ``model``. Each is a
    dictionary with its ``id``, ``shard`` and ``score`` (``None`` for a frame its sampler didn't score)."""
    path = _index_path(revisit_directory(status_path), model)
    if not path.exists():
        raise FileNotFoundError(f'{path} does not exist, so model {model:04d} has no sampled frames to start from.')
    index = _read_index(file_key(path))
    return _recent(index, rounds) if index else []


def read_frame(status_path, entry):
    """A published frame's ``(atoms, builder metadata)``. Neither may be changed in place."""
    frame = _read_piece(file_key(revisit_directory(status_path) / entry['piece']))[entry['position']]
    return frame['atoms'], frame['metadata']


class RevisitFrames:
    """The frames a run's builders can start from. Everything but the counts of this process is on disk, so a restart
    or a changed builder configuration reads it back.

    Args:
        directory: Where the files go (:func:`revisit_directory`).
        h5_path (str): The run's label shards, with a field for the number.
        rounds (int): The newest shards to publish frames from.
        model_path (str): The run's ensemble directories, with a field for the number.
    """

    PIECE_SIZE = 100

    def __init__(self, directory, h5_path, rounds, model_path=None):
        self.directory, self.h5_path, self.rounds = Path(directory), h5_path, rounds
        self.model_path = model_path
        self._eligible = set()
        self.index = None  # the current model's, once published
        self._saved = {}  # molecule ID -> its piece, position and score
        self._number = 0
        for path in self._pieces():
            self._catalog(path.name, _read_piece(file_key(path)))
            self._number = _piece_numbers(path)[1] + 1

    @classmethod
    def for_run(cls, builder, builder_config, master_config):
        """The run's frames, or ``None`` when no builder in use starts from them."""
        rounds = [recent_rounds(settings) for task, settings in wrapped_tasks(builder, builder_config)
                  if supports(task, REVISIT_FRAMES)]
        if not rounds:
            return None
        return cls(revisit_directory(master_config['status_path']), master_config['h5_path'], max(rounds),
                   master_config['model_path'])

    def training_config(self, ml_config, status):
        """Freeze the training's shard range and member count before a reload, a retry or a later store."""
        if 'fine_tune' in ml_config:
            from alframework.ml_interfaces.fine_tuning import DEFAULT_N_MODELS
            members = ml_config['fine_tune'].get('n_models', DEFAULT_N_MODELS)
        else:
            members = ml_config['n_models']
        shards = status['current_h5_id']
        start = min((_piece_numbers(path)[0] for path in self._pieces()), default=shards)
        paths = [str(Path(self.h5_path.format(i)).resolve()) for i in range(start, shards)]
        context = dict(model=status['current_training_id'], members=members, shards=shards, paths=paths)
        return dict(ml_config, _revisit=context)

    def _pieces(self):
        return sorted(self.directory.glob('selected-*.pkl'), key=lambda path: _piece_numbers(path)[1])

    def _catalog(self, piece, frames):
        # A later frame replaces an earlier one of the same ID.
        self._saved.update((frame['id'], dict(piece=piece, position=position, score=frame['score']))
                           for position, frame in enumerate(frames))

    @staticmethod
    def note_builder_metadata(structure):
        """Record the names of what a structure's builder recorded, before sampling adds to it."""
        structure.update_metadata({BUILDER_METADATA: sorted(structure.get_metadata())})

    def save(self, frames, status):
        """Write the ``frames`` selected for QM.

        A frame without :data:`BUILDER_METADATA` is left out: its structure went to sampling before a builder used the
        frames, so a charge its builder set can't be told from a sampling result.
        """
        saved = []
        for frame in frames:
            metadata = frame.get_metadata()
            if BUILDER_METADATA not in metadata:
                continue
            atoms = frame.get_atoms().copy()
            atoms.arrays.pop('momenta', None)
            score = metadata.get('ranking_score')
            scored = isinstance(score, numbers.Real) and not math.isnan(score)
            saved.append(dict(id=frame.get_moleculeid(), atoms=atoms, score=float(score) if scored else None,
                              metadata={key: metadata[key] for key in metadata[BUILDER_METADATA] if key in metadata}))
        for start in range(0, len(saved), self.PIECE_SIZE):
            piece = saved[start:start + self.PIECE_SIZE]
            name = f'selected-{status["current_h5_id"]:04d}-{self._number:08d}.pkl'
            write_bytes_atomic(self.directory / name,
                               pickle.dumps(dict(format=PIECE_FORMAT, frames=piece), pickle.HIGHEST_PROTOCOL))
            self._catalog(name, piece)
            self._number += 1

    def update(self, status):
        """Publish the frames the current model can start from, unless that is done."""
        model = status['current_model_id']
        if self.index is not None and self.index['model'] == model:
            return
        if model < 0:
            self._discard_all()  # Left by an earlier run: nothing is selected before the first model.
            return
        path = _index_path(self.directory, model)
        # A restart can reuse a verified index unless the requested window grew.
        found = _read_index(file_key(path)) if self.index is None and path.exists() else None
        if found and found['model'] == model and found['rounds'] >= self.rounds:
            self.index = found
        else:
            self._publish(model)
        self._eligible = {entry['id'] for entry in self.index['frames']}

    def eligible(self, source):
        """A queued builder can finish after promotion. Check its source against the new model too."""
        return source in self._eligible

    def _publish(self, model):
        try:
            if self.model_path is None:
                raise ValueError('Set model_path to read the ensemble training records.')
            shards, trained = _majority_rows(self.model_path.format(model), model)
        except (OSError, ValueError, TypeError, KeyError) as error:
            print(f'No verified training rows for model {model:04d} ({error}). Revisit recipes will wait for '
                  'a model with complete training records.', flush=True)
            shards, trained = 0, set()
        frames = []
        for shard in range(max(0, shards - self.rounds), shards):
            labels = frame_ids(self.h5_path.format(shard))
            ids = sorted({name for (group, row), name in labels.items()
                          if (shard, group, row) in trained and name in self._saved})
            frames.extend(dict(id=frame, shard=shard, **self._saved[frame]) for frame in ids)
        self.index = dict(format=INDEX_FORMAT, model=model, shards=shards, rounds=self.rounds, frames=frames)
        write_json_atomic(_index_path(self.directory, model), self.index, indent=None)
        self._clean_up(model, shards)

    def _clean_up(self, model, shards):
        """Keep this model's index, the one before, whose builder tasks may still run, and the pieces they name. Drop
        the other indexes, and the other pieces selected before the published shards."""
        indexes = {int(path.stem.split('-')[1]): path for path in self.directory.glob('model-*.json')}
        kept = {model, max((number for number in indexes if number < model), default=model)}
        named = set()
        for number, path in indexes.items():
            if number in kept:
                index = _read_index(file_key(path))
                if index is not None:
                    named.update(entry['piece'] for entry in index['frames'])
            else:
                path.unlink()
        for path in self._pieces():
            if _piece_numbers(path)[0] < shards - self.rounds and path.name not in named:
                path.unlink()
        self._saved = {frame: entry for frame, entry in self._saved.items()
                       if (self.directory / entry['piece']).exists()}

    def _discard_all(self):
        for path in (*self._pieces(), *self.directory.glob('model-*.json')):
            path.unlink()
        self._saved = {}
        self.index = None
        self._eligible.clear()

    def count(self, status, rounds):
        """How many frames the current model can start from, out of its newest ``rounds`` shards."""
        if self.index is None or self.index['model'] != status['current_model_id']:
            return 0
        return len(_recent(self.index, rounds))


def _piece_numbers(path):
    """The shard number and the piece number in a piece's name."""
    return tuple(int(number) for number in re.fullmatch(r'selected-(\d+)-(\d+)\.pkl', Path(path).name).groups())

"""Record the stored frames a run sends to QM, so active selection doesn't send them again, and tell when none is left.

A sampler that scores stored structures, such as :func:`alframework.samplers.pool_sampling.pool_scoring_task`,
declares ``pool_ledger``. Its run then keeps JSON lines beside the status file (``<status stem>-pool-frames.jsonl``):

- one for each frame before it goes to QM, with its source and molecule ID;
- one for each harvest of QM tasks, with the molecule IDs whose tasks ended (``{"ended": [...]}``): labeled, not
  converged, screened out, or failed through an error of their own.

Active selection skips a frame while it waits for QM and once its task ended. A task that never ended, because the run
stopped or its worker was lost, leaves the frame free to be selected when the builder next returns to it. A frame sent
:data:`MAX_SUBMISSIONS` times that way is skipped too, since one that takes its worker down would do so on every pass.
The bootstrap records its frames but follows its usual retry rules.

A frame is identified by where it came from, as the external geometry builder records it: the source file's SHA-256,
the HDF5 group and the frame number. Frames without that record pass through unchanged.

The status file counts the submissions (:data:`FRAMES_SENT`), so a start without the whole ledger, or with one left by
another run, stops before anything is labeled (:meth:`PoolLedger.check_start`). :class:`PoolCoverage` follows which
frames the current model could still select, so the run can end instead of scoring a used-up pool over and over.
"""

import glob
import json
import os
import re
from collections import Counter
from pathlib import Path

import numpy as np

from alframework.samplers.acquisition import ranking_key
from alframework.tools.files import resolve_path
from alframework.tools.restarts import find_empty_directory

#: External geometry builder metadata identifying a stored frame.
SOURCE_KEYS = ('geometry_source_sha256', 'geometry_group', 'geometry_frame')
#: The model that scored a frame, and the pool it was drawn from: a fingerprint of its files and its size in frames.
POOL_KEYS = ('sampling_model_id', 'geometry_pool_sha256', 'geometry_pool_frames')
#: Task capability that opts a sampler into tracking which pool frames have been sent to QM.
POOL_LEDGER = 'pool_ledger'
#: The status file's count of the ledger's submissions.
FRAMES_SENT = 'pool_frames_sent'
#: How often a frame is sent to QM without its task ending before selection skips it.
MAX_SUBMISSIONS = 3
#: How many of a run's shard names :func:`check_own_shards` compares with each source.
SHARD_NAMES = 10_000


def pool_frame(metadata):
    """The frame's source identity, ``(sha256, group, frame)``, or ``None`` without one."""
    metadata = metadata or {}
    if not all(key in metadata for key in SOURCE_KEYS) or metadata['geometry_source_sha256'] is None:
        return None
    group = metadata['geometry_group']
    return (str(metadata['geometry_source_sha256']), None if group is None else str(group),
            int(metadata['geometry_frame']))


def ledger_path(master_config):
    """``<status stem>-pool-frames.jsonl`` beside the run's status file."""
    status = Path((master_config or {}).get('status_path', 'status.txt'))
    return status.with_name(status.stem + '-pool-frames.jsonl')


def _configured_sources(config):
    """Every file or pattern under a ``sources`` key of a builder configuration, at any depth, since a builder that
    wraps another nests its settings."""
    if isinstance(config, dict):
        for key, value in config.items():
            if key == 'sources' and isinstance(value, list):
                yield from value
            else:
                yield from _configured_sources(value)
    elif isinstance(config, list):
        for value in config:
            yield from _configured_sources(value)


def check_own_shards(builder_config, master_config):
    """Refuse ``sources`` that name the run's own label shards, whether or not they exist yet.

    A stored label is a new file, so its frames would look unsent and go to QM again.
    """
    root = Path(master_config.get('master_directory') or '.').expanduser().resolve()
    shards = resolve_path(master_config['h5_path'], root)
    if '{' not in str(shards.parent):
        shards = shards.parent.resolve() / shards.name
    names = [str(shards).format(number) for number in range(SHARD_NAMES)]
    known = set(names)
    for source in _configured_sources(builder_config):
        path = resolve_path(source, root)
        if any(char in str(source) for char in '*?[') and not path.is_file():
            pattern = str(resolve_path(source))
            if not os.path.isabs(pattern):
                pattern = os.path.join(glob.escape(str(root)), pattern)
            matches = re.compile(glob.translate(os.path.normpath(pattern), recursive=True, include_hidden=True)).match
            own = next(filter(matches, names), None)
        else:
            own = str(path.resolve()) if str(path.resolve()) in known else None
        if own is not None:
            raise ValueError(f"The builder's sources entry {str(source)!r} matches this run's own label shards, such "
                             f"as {own!r}, so pool scoring would send labeled frames to QM again. Choose sources "
                             f"outside h5_path {str(master_config['h5_path'])!r}, or give the run its own h5_path.")


class PoolLedger:
    """The pool frames this run has sent to QM. The file is read when first needed and appended to after."""

    def __init__(self, path):
        self.path = Path(path)
        self._status = None  # The run's status, which counts the submissions (see start).
        self._forget()

    def _forget(self):
        self._loaded = False
        self._sent = Counter()  # frame -> times sent
        self._awaiting = {}  # molecule ID -> frame, for submissions whose QM task hasn't ended
        self._in_flight = set()  # frames sent by this process whose task hasn't ended
        self._ended = set()  # frames that are never selected again
        self._torn = None

    def _load(self):
        if self._loaded:
            return
        self._loaded = True
        if self.path.exists():
            with self.path.open('rb') as handle:
                for number, line in enumerate(handle, 1):
                    try:
                        self._read(json.loads(line))
                    except (ValueError, KeyError, TypeError) as exc:
                        if not line.endswith(b'\n'):
                            # A stop interrupted the final append: its frames were never submitted, and an outcome
                            # is recovered from the held labels (see start).
                            self._torn = handle.tell() - len(line)
                            break
                        self._forget()
                        raise ValueError(f'Invalid pool ledger {self.path} at line {number}. Restore the ledger '
                                         'before restarting to avoid duplicate QM submissions.') from exc
        self._ended.update(frame for frame in self._awaiting.values() if self._sent[frame] >= MAX_SUBMISSIONS)

    def _read(self, entry):
        if 'ended' in entry:
            self._end(entry['ended'])
            return
        frame, moleculeid = (entry['sha256'], entry['group'], entry['frame']), entry['molecule_id']
        if (not isinstance(frame[0], str) or not isinstance(frame[1], (str, type(None)))
                or type(frame[2]) is not int or frame[2] < 0 or not isinstance(moleculeid, str)):
            raise ValueError('invalid source identity')
        self._sent[frame] += 1
        self._awaiting[moleculeid] = frame

    def _end(self, moleculeids):
        for moleculeid in moleculeids:
            frame = self._awaiting.pop(moleculeid, None)
            if frame is not None:
                self._in_flight.discard(frame)
                self._ended.add(frame)

    def __len__(self):
        """How many different frames were sent."""
        self._load()
        return len(self._sent)

    def __contains__(self, frame):
        """Whether selection skips ``frame``."""
        self._load()
        return frame in self._ended or frame in self._in_flight

    @property
    def submissions(self):
        """How often a frame was sent, counting each time for one sent again."""
        self._load()
        return self._sent.total()

    def check_start(self, master_config):
        """Refuse to start a run whose ledger is incomplete, or was left by a run that isn't being continued."""
        status_path = Path(master_config['status_path'])
        if status_path.exists():
            counted = json.loads(status_path.read_text()).get(FRAMES_SENT, 0)
            if self.submissions < counted:
                raise ValueError(f'The pool ledger {self.path} records {self.submissions} frames sent to QM, but the '
                                 f'status file {status_path} counts {counted}. Restore the ledger, or the run would '
                                 f'send frames to QM again. To accept that, remove {FRAMES_SENT!r} from the status '
                                 'file.')
        elif self.submissions and not find_empty_directory(master_config['h5_path']):
            raise ValueError(f'The pool ledger {self.path} records {self.submissions} frames sent to QM, but there is '
                             f'no status file {status_path} and no stored label, so it belongs to an earlier run whose '
                             'frames this one would skip. Delete the ledger to start a new run, or restore the '
                             "earlier run's status file and labels to continue it.")

    def start(self, status, held):
        """Read the ledger once the run owns its files, and count its submissions in ``status`` from now on.

        A stop between holding a label and recording it here leaves the label in ``held``.
        """
        self._forget()
        self._status = status
        self._record_ended(held.molecule_ids())
        status[FRAMES_SENT] = self.submissions

    def unsent(self, candidates):
        """Cohort candidates whose frame selection may send, best-ranked first, each frame once.

        A frame scored twice within the cohorts keeps its better-ranked candidate.
        """
        return self._unsent(sorted(candidates, key=ranking_key), lambda item: item.get('metadata'))

    def unsent_frames(self, frames):
        """Frames with distinct source identities that selection may send, in input order."""
        return self._unsent(frames, lambda item: item.get_metadata())

    def _unsent(self, items, metadata):
        seen, kept = set(), []
        for item in items:
            frame = pool_frame(metadata(item))
            if frame is not None:
                if frame in self or frame in seen:
                    continue
                seen.add(frame)
            kept.append(item)
        return kept

    def record_frames(self, structures):
        """Record ``structures`` (``MoleculesObject``) about to be sent to QM, before any is."""
        entries = {}
        for structure in structures:
            metadata = structure.get_metadata() or {}
            frame = pool_frame(metadata)
            if frame is not None and frame not in self and frame not in entries:
                entries[frame] = {'sha256': frame[0], 'group': frame[1], 'frame': frame[2],
                                  'source': metadata.get('geometry_source'), 'molecule_id': structure.get_moleculeid()}
        self._append(entries.values())
        for frame, entry in entries.items():
            self._read(entry)
            self._in_flight.add(frame)
        if self._status is not None:
            self._status[FRAMES_SENT] = self.submissions

    def harvested(self, results, receipts, queue):
        """Record the outcome of the QM tasks just harvested from ``queue``, once their labels are held.

        ``results`` are labeled structures, converged or not, and ``receipts`` those a QM worker wrote itself. Returns
        whether a frame lost with its worker can be selected again.
        """
        failed, expired = queue.failed_inputs_by_cause()
        self._record_ended([*(result.get_moleculeid() for result in results),
                            *(moleculeid for receipt in receipts for moleculeid in receipt.ids()),
                            *(structure.get_moleculeid() for structure in failed)])
        released = False
        for structure in expired:
            frame = self._awaiting.pop(structure.get_moleculeid(), None)
            if frame is None:
                continue
            self._in_flight.discard(frame)
            if self._sent[frame] >= MAX_SUBMISSIONS:
                self._ended.add(frame)
            else:
                released = True
        return released

    def _record_ended(self, moleculeids):
        self._load()
        ended = [moleculeid for moleculeid in moleculeids if moleculeid in self._awaiting]
        if ended:
            self._append([{'ended': ended}])
            self._end(ended)

    def _append(self, entries):
        self._load()
        if not entries:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # Discard only a partial trailing record on a restart.
        with self.path.open('a+b') as handle:
            if self._torn is not None:
                handle.truncate(self._torn)
                handle.seek(0, os.SEEK_END)
            if handle.tell():
                handle.seek(-1, os.SEEK_END)
                if handle.read(1) != b'\n':
                    handle.write(b'\n')
            for entry in entries:
                handle.write(json.dumps(entry).encode() + b'\n')
            handle.flush()
            os.fsync(handle.fileno())
        self._torn = None


class PoolCoverage:
    """Which frames of the pool the newest model can't select, to tell when it has none left.

    Those are the frames ``ledger`` skips and the ones the model scored without finding them eligible. An eligible
    frame that a cohort passed over can still be chosen by a later one. A new model, or a source file added to the
    pool, starts the count again. Structures that don't record their pool are left out, so a run with only those
    never ends this way.
    """

    def __init__(self, ledger):
        self.ledger = ledger
        self.reset()

    def reset(self):
        self._pool = None  # POOL_KEYS of the frames counted
        self._ruled_out = None
        self._left = None

    def observe(self, structures):
        """Count scored structures, those of failed sampler tasks, and frames just sent to QM."""
        for structure in structures:
            metadata = structure.get_metadata() or {}
            pool = tuple(metadata.get(key) for key in POOL_KEYS)
            if None in pool or (self._pool is not None and pool[0] < self._pool[0]):
                continue
            if pool != self._pool:
                self._pool, self._ruled_out, self._left = pool, np.zeros(pool[2], dtype=bool), pool[2]
            index = metadata['geometry_index']
            if not self._ruled_out[index] and (metadata.get('trajectory_outcome') != 'eligible'
                                               or pool_frame(metadata) in self.ledger):
                self._ruled_out[index] = True
                self._left -= 1

    def exhausted(self, model_id):
        """Whether model ``model_id`` has scored the pool and can select nothing more from it."""
        return self._pool is not None and self._pool[0] == model_id and self._left == 0

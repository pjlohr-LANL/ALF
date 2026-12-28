"""Record stored frames sent to QM so active selection can skip previous submissions.

A sampler that scores stored structures, such as :func:`alframework.samplers.pool_sampling.pool_scoring_task`,
declares ``pool_ledger``. Its run then keeps one JSON line per frame it sends to QM, beside the status file
(``<status stem>-pool-frames.jsonl``), so active selection skips previous submissions after
training a new model or restarting. The bootstrap records its submissions but follows its usual retry rules.
A frame counts as sent even when its label fails to converge or the QM task screens it out.

A frame is identified by where it came from, as the external geometry builder records it: the source file's SHA-256,
the HDF5 group and the frame number. Frames without that record pass through unchanged.
"""

import json
import os
from pathlib import Path

from alframework.samplers.acquisition import ranking_key

#: External geometry builder metadata identifying a stored frame.
SOURCE_KEYS = ('geometry_source_sha256', 'geometry_group', 'geometry_frame')
#: Task capability that opts a sampler into tracking which pool frames have been sent to QM.
POOL_LEDGER = 'pool_ledger'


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


class PoolLedger:
    """Every pool frame this run has sent to QM. The file is read when first needed and appended to after."""

    def __init__(self, path):
        self.path = Path(path)
        self._sent = None
        self._torn = None

    def _load(self):
        if self._sent is not None:
            return self._sent
        sent = set()
        if self.path.exists():
            with self.path.open('rb') as handle:
                for number, line in enumerate(handle, 1):
                    try:
                        entry = json.loads(line)
                        key = (entry['sha256'], entry['group'], entry['frame'])
                        if (not isinstance(key[0], str) or not isinstance(key[1], (str, type(None)))
                                or type(key[2]) is not int or key[2] < 0):
                            raise ValueError('invalid source identity')
                        sent.add(key)
                    except (ValueError, KeyError, TypeError) as exc:
                        if not line.endswith(b'\n'):
                            # A stop interrupted the final append before the frames could be submitted.
                            self._torn = handle.tell() - len(line)
                            break
                        raise ValueError(f'Invalid pool ledger {self.path} at line {number}. Restore the ledger '
                                         'before restarting to avoid duplicate QM submissions.') from exc
        self._sent = sent
        return sent

    def __len__(self):
        return len(self._load())

    def __contains__(self, key):
        return key in self._load()

    def unsent(self, candidates):
        """Cohort candidates whose frame hasn't been sent, best-ranked first, each frame once.

        A frame scored twice within the cohorts keeps its better-ranked candidate.
        """
        return self._unsent(sorted(candidates, key=ranking_key), lambda item: item.get('metadata'))

    def unsent_frames(self, frames):
        """Frames with distinct source identities that have not been sent, in input order."""
        return self._unsent(frames, lambda item: item.get_metadata())

    def _unsent(self, items, metadata):
        sent, seen, kept = self._load(), set(), []
        for item in items:
            key = pool_frame(metadata(item))
            if key is not None:
                if key in sent or key in seen:
                    continue
                seen.add(key)
            kept.append(item)
        return kept

    def record(self, candidates):
        """Add cohort candidates about to be sent to QM."""
        self._write([(candidate.get('metadata') or {}, candidate.get('trajectory_id')) for candidate in candidates])

    def record_frames(self, frames):
        """Add frames (``MoleculesObject``) about to be sent to QM."""
        self._write([(frame.get_metadata() or {}, frame.get_moleculeid()) for frame in frames])

    def _write(self, entries):
        sent, lines = self._load(), {}
        for metadata, moleculeid in entries:
            key = pool_frame(metadata)
            if key is None or key in sent or key in lines:
                continue
            lines[key] = json.dumps({'sha256': key[0], 'group': key[1], 'frame': key[2],
                                      'source': metadata.get('geometry_source'), 'molecule_id': moleculeid})
        if not lines:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # Commit the reservations before dispatch. Discard only a partial trailing record on a restart.
        with self.path.open('a+b') as handle:
            if self._torn is not None:
                handle.truncate(self._torn)
                handle.seek(0, os.SEEK_END)
            if handle.tell():
                handle.seek(-1, os.SEEK_END)
                if handle.read(1) != b'\n':
                    handle.write(b'\n')
            for line in lines.values():
                handle.write(line.encode() + b'\n')
            handle.flush()
            os.fsync(handle.fileno())
        self._torn = None
        sent.update(lines)

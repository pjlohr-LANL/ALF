"""The pool ledger: the stored frames a run has sent to QM, kept across restarts so none is sent twice."""

import json

import pytest
from ase import Atoms

from alframework.tools.molecules import MoleculesObject
from alframework.tools.pool_ledger import PoolLedger, ledger_path, pool_frame


def source(frame, group="H2", sha256="a" * 64):
    return {"geometry_source": "pool/data-0000.h5", "geometry_source_sha256": sha256, "geometry_group": group,
            "geometry_frame": frame}


def candidate(frame, score, name=None, **metadata):
    return {"trajectory_id": name or f"mol-0000-{frame:010d}", "step": 0, "ranking_score": score,
            "metadata": {**source(frame), **metadata}}


def frame(index, **metadata):
    molecule = MoleculesObject(Atoms("H2", positions=[[0, 0, 0], [0, 0, 1.0]]), f"mol-boot-{index:010d}")
    molecule.update_metadata(metadata)
    return molecule


def test_pool_ledger_keeps_sent_frames_across_a_restart(tmp_path):
    path = tmp_path / "status-pool-frames.jsonl"
    ledger = PoolLedger(path)
    ledger.record([candidate(1, 2.0), candidate(2, 1.0)])
    ledger.record_frames([frame(3, **source(3))])
    reopened = PoolLedger(path)
    assert len(reopened) == 3 and pool_frame(source(2)) in reopened
    assert [c["trajectory_id"] for c in reopened.unsent([candidate(2, 9.0), candidate(4, 0.5)])] == \
        ["mol-0000-0000000004"]


def test_pool_ledger_skips_a_line_cut_short_and_keeps_writing_whole_lines(tmp_path):
    path = tmp_path / "ledger.jsonl"
    PoolLedger(path).record([candidate(1, 1.0)])
    with open(path, "a") as handle:
        handle.write('{"sha256": "' + "a" * 64)  # The coordinator stopped mid-write.
    ledger = PoolLedger(path)
    assert len(ledger) == 1
    ledger.record([candidate(2, 1.0)])
    assert len(PoolLedger(path)) == 2
    assert [json.loads(line)["frame"] for line in path.read_text().splitlines()] == [1, 2]


def test_pool_ledger_keeps_the_best_ranked_copy_of_a_frame_scored_twice(tmp_path):
    ledger = PoolLedger(tmp_path / "ledger.jsonl")
    kept = ledger.unsent([candidate(5, 0.5, "mol-0000-a"), candidate(5, 3.0, "mol-0001-b"), candidate(6, 1.0)])
    assert [c["trajectory_id"] for c in kept] == ["mol-0001-b", "mol-0000-0000000006"]
    frames = ledger.unsent_frames([frame(0, **source(7)), frame(1, **source(7)), frame(2, **source(8))])
    assert [f.get_moleculeid() for f in frames] == ["mol-boot-0000000000", "mol-boot-0000000002"]


def test_pool_ledger_passes_frames_without_a_source_through(tmp_path):
    path = tmp_path / "ledger.jsonl"
    ledger = PoolLedger(path)
    plain = {"trajectory_id": "mol-0000-x", "step": 4, "ranking_score": 1.0, "metadata": {}}
    assert ledger.unsent([plain, dict(plain)]) == [plain, plain]
    ledger.record([plain])
    ledger.record_frames([frame(0)])
    assert not path.exists()
    # The same frame from two different source files is two frames.
    assert pool_frame(source(1, sha256="b" * 64)) != pool_frame(source(1))
    assert pool_frame(source(1, group=None)) == ("a" * 64, None, 1)


def test_pool_ledger_lives_beside_the_status_file():
    assert str(ledger_path({"status_path": "runs/status-relabel.txt"})) == "runs/status-relabel-pool-frames.jsonl"
    assert str(ledger_path({})) == "status-pool-frames.jsonl"


def test_corrupt_completed_ledger_lines_do_not_silently_enable_repeat_labeling(tmp_path):
    path = tmp_path / "ledger.jsonl"
    path.write_text('{"frame":12}\n')
    with pytest.raises(ValueError, match="ledger.jsonl.*line 1"):
        PoolLedger(path).unsent([candidate(12, 1.0)])

"""The pool ledger: the stored frames a run has sent to QM, kept across restarts so none is labeled twice.

It also refuses a start that would lose or misread that record, and tells when the pool has no frame left to select.
"""

import json
from types import SimpleNamespace

import pytest
from ase import Atoms

from alframework.tools.molecules import MoleculesObject
from alframework.tools.parsl_tasks import ParslTaskQueue
from alframework.tools.pool_ledger import (FRAMES_SENT, MAX_SUBMISSIONS, PoolCoverage, PoolLedger, check_own_shards,
                                           ledger_path, pool_frame)
from tests.helpers.fakes import FakeTask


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


def stored(index, name=None):
    """Frame ``index`` of the source, built under molecule ID ``name``."""
    molecule = MoleculesObject(Atoms("H2", positions=[[0, 0, 0], [0, 0, 1.0]]), name or f"mol-{index}")
    molecule.update_metadata(source(index))
    return molecule


def harvest(results=(), failed=(), expired=()):
    """A labeling queue whose last harvest returned ``results`` and lost the other structures."""
    from parsl.executors.high_throughput.errors import ManagerLost

    queue = ParslTaskQueue()
    for molecule in results:
        queue.add_task(FakeTask("exec_done", result=molecule), inputs=[molecule])
    for molecule in failed:
        queue.add_task(FakeTask("failed", exception=RuntimeError("no SCF")), inputs=[molecule])
    for molecule in expired:
        queue.add_task(FakeTask("failed", exception=ManagerLost(b"expired", "worker")), inputs=[molecule])
    queue.get_task_results()
    return list(results), [], queue


def available(ledger, *indices):
    """Which of the frames ``indices`` selection may still send."""
    return [molecule.get_metadata()["geometry_frame"]
            for molecule in ledger.unsent_frames([stored(index) for index in indices])]


def test_pool_ledger_skips_frames_whose_tasks_ended_and_offers_unfinished_ones_after_a_restart(tmp_path):
    path = tmp_path / "status-pool-frames.jsonl"
    ledger = PoolLedger(path)
    frames = [stored(index) for index in range(5)]
    ledger.record_frames(frames)
    assert available(ledger, 0, 1, 2, 3, 4, 5) == [5], "a frame waiting for QM isn't sent again"
    # One converged, one didn't, one's task failed, and one came back as a worker's receipt. Frame 4 still runs.
    results, _, queue = harvest(frames[:2], failed=[frames[2]])
    ledger.harvested(results, [SimpleNamespace(ids=lambda: ["mol-3"])], queue)
    assert available(ledger, 0, 1, 2, 3, 4, 5) == [5]
    reopened = PoolLedger(path)
    assert len(reopened) == 5 and available(reopened, 0, 1, 2, 3, 4, 5) == [4, 5]
    assert [c["trajectory_id"] for c in reopened.unsent([candidate(2, 9.0), candidate(4, 0.5)])] == \
        ["mol-0000-0000000004"]


def test_pool_ledger_offers_a_frame_lost_with_its_worker_a_limited_number_of_times(tmp_path):
    path = tmp_path / "ledger.jsonl"
    ledger = PoolLedger(path)
    for attempt in range(MAX_SUBMISSIONS):
        assert available(ledger, 7) == [7]
        lost = stored(7, f"mol-{attempt}")
        ledger.record_frames([lost])
        assert ledger.harvested(*harvest(expired=[lost])) == (attempt + 1 < MAX_SUBMISSIONS)
    assert available(ledger, 7, 8) == [8] and available(PoolLedger(path), 7, 8) == [8]


def test_pool_ledger_counts_a_structure_a_labeler_left_out_as_ended(tmp_path):
    from alframework.tools.batching import BatchedTaskQueue

    ledger = PoolLedger(tmp_path / "ledger.jsonl")
    frames = [stored(0), stored(1)]
    ledger.record_frames(frames)
    queue = BatchedTaskQueue()
    queue.outputs_per_input = True
    queue.add_task(FakeTask("exec_done", result=frames[:1]), width=2, inputs=frames)
    results, _ = queue.get_task_results()
    ledger.harvested(results, [], queue)
    assert available(PoolLedger(tmp_path / "ledger.jsonl"), 0, 1, 2) == [2]


def test_pool_ledger_ends_frames_whose_labels_were_held_just_before_a_stop(tmp_path):
    path = tmp_path / "ledger.jsonl"
    PoolLedger(path).record_frames([stored(0), stored(1)])
    status, ledger = {}, PoolLedger(path)
    ledger.start(status, SimpleNamespace(molecule_ids=lambda: {"mol-1", "mol-other"}))
    assert available(ledger, 0, 1) == [0] and available(PoolLedger(path), 0, 1) == [0]
    assert status == {FRAMES_SENT: 2}
    ledger.record_frames([stored(0, "mol-again"), stored(2)])
    assert status == {FRAMES_SENT: 4} and len(ledger) == 3


def run_files(tmp_path, sent=2, counted=None, shard=False):
    """The files a run left: ``sent`` frames in the ledger, and a status file that counts ``counted`` of them."""
    master = {"status_path": str(tmp_path / "status.txt"), "h5_path": str(tmp_path / "data-{:04d}.h5")}
    if sent:
        PoolLedger(ledger_path(master)).record_frames([stored(index) for index in range(sent)])
    if counted is not None:
        (tmp_path / "status.txt").write_text(json.dumps({} if counted == "older" else {FRAMES_SENT: counted}))
    if shard:
        (tmp_path / "data-0000.h5").touch()
    return master


@pytest.mark.parametrize("files, reason", [
    (dict(sent=0, counted=2), "records 0 frames sent to QM, but the status file .* counts 2"),
    (dict(sent=1, counted=2), "records 1 frames .* counts 2.*remove 'pool_frames_sent'"),
    (dict(sent=2), "no status file .* belongs to an earlier run.*Delete the ledger"),
], ids=["missing", "truncated", "left_over"])
def test_pool_ledger_refuses_to_start_with_a_record_that_does_not_match_the_run(tmp_path, files, reason):
    master = run_files(tmp_path, **files)
    with pytest.raises(ValueError, match=reason):
        PoolLedger(ledger_path(master)).check_start(master)


@pytest.mark.parametrize("files", [dict(sent=0), dict(sent=2, counted=2), dict(sent=3, counted=2),
                                   dict(sent=0, counted="older"), dict(sent=2, shard=True)],
                         ids=["new_run", "restart", "stopped_before_status", "older_status", "status_rebuilt"])
def test_pool_ledger_starts_with_a_record_that_matches_the_run(tmp_path, files):
    master = run_files(tmp_path, **files)
    PoolLedger(ledger_path(master)).check_start(master)


@pytest.mark.parametrize("sources, refused", [
    (["pool/data-*.h5", "h5/other-*.h5", "h5/data-0001.xyz"], False),
    (["pool/data-0000.h5", "h5/*.h5"], True),
    (["h5/data-0012.h5"], True),
    (["**/data-*.h5"], True),
    (["{root}/h5/data-000[0-3].h5"], True),
], ids=["elsewhere", "pattern", "one_file", "recursive", "absolute"])
def test_pool_scoring_refuses_sources_that_match_the_runs_own_shards(tmp_path, sources, refused):
    config = {"sources": [entry.replace("{root}", str(tmp_path)) for entry in sources]}
    master = {"h5_path": "h5/data-{:04d}.h5", "master_directory": str(tmp_path) + "/"}
    for builder_config in (config, {"builder": "a.wrapping.task", "base": config, "arms": {}}):
        if refused:
            with pytest.raises(ValueError, match="own label shards.*data-00"):
                check_own_shards(builder_config, master)
        else:
            check_own_shards(builder_config, master)


def scored(index, outcome="completed", model=0, pool="a", frames=3):
    molecule = stored(index)
    molecule.update_metadata({"geometry_index": index, "sampling_model_id": model, "geometry_pool_sha256": pool,
                              "geometry_pool_frames": frames, "trajectory_outcome": outcome})
    return molecule


def test_pool_coverage_is_exhausted_once_no_frame_can_be_selected(tmp_path):
    ledger = PoolLedger(tmp_path / "ledger.jsonl")
    coverage = PoolCoverage(ledger)
    assert not coverage.exhausted(0)
    coverage.observe([scored(0), scored(0), scored(1, "failed"), scored(2, "eligible")])
    assert not coverage.exhausted(0), "an eligible frame a cohort passed over can still be selected"
    ledger.record_frames([stored(2)])
    coverage.observe([scored(2, "eligible")])
    assert coverage.exhausted(0) and not coverage.exhausted(1)
    # A new model scores the pool afresh. Results still arriving from the older one don't count for it.
    coverage.observe([scored(0, model=1), scored(1, model=0), scored(2, "eligible", model=1)])
    assert not coverage.exhausted(1)
    coverage.observe([scored(1, model=1)])
    assert coverage.exhausted(1)
    # A file added to the pool brings frames no model has scored.
    coverage.observe([scored(0, model=1, pool="b", frames=4)])
    assert not coverage.exhausted(1)


def test_pool_coverage_ignores_structures_without_a_pool(tmp_path):
    coverage = PoolCoverage(PoolLedger(tmp_path / "ledger.jsonl"))
    coverage.observe([frame(0), frame(1, sampling_model_id=0)])
    assert not coverage.exhausted(0)


def test_pool_ledger_skips_a_line_cut_short_and_keeps_writing_whole_lines(tmp_path):
    path = tmp_path / "ledger.jsonl"
    PoolLedger(path).record_frames([stored(1)])
    with open(path, "a") as handle:
        handle.write('{"sha256": "' + "a" * 64)  # The coordinator stopped mid-write.
    ledger = PoolLedger(path)
    assert len(ledger) == 1
    ledger.record_frames([stored(2)])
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

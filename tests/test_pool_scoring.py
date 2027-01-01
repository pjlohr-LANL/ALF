"""Pool scoring: choosing stored frames to label by ensemble disagreement, without dynamics.

The scorer runs on spring stand-ins whose members disagree more the further a bond is from its rest length, plus one
real HIPPYNN ensemble, through the ASE and packed engines. The full loop runs through the real coordinator with the
real external geometry builder.
"""

import json
import shutil
import threading
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
from ase import Atoms
from parsl import python_app

from alframework.builders.external_geometry_builder import external_geometry_builder_task
from alframework.samplers.acquisition import acquisition_settings
from alframework.samplers.pool_sampling import pool_scoring_task, score_structures, validate_pool_scoring_config
from alframework.tools.cohorts import CohortPool
from alframework.tools.molecules import MoleculesObject
from alframework.tools.pool_ledger import SOURCE_KEYS
from tests.helpers.driver import MODEL_PATTERN, fixed_label, run_alf_driver, stored_ids
from tests.helpers.fakes import spring_ensemble
from tests.helpers.molecules import WATER

#: Pool scoring settings for the spring ensemble.
CONFIG = {"ase_calculator": "tests.helpers.fakes.load_spring_ensemble", "Escut": 0.05, "Fscut": 100.0,
          "distcut": 0.7, "device": "cpu"}
#: Bond lengths at equilibrium, two stretches and a close contact, in Å.
BONDS = [1.2, 1.25, 2.0, 0.5]


def dimers(bonds=BONDS):
    return [MoleculesObject(Atoms("H2", positions=[[0, 0, 0], [0, 0, bond]]), f"mol-0000-{index:010d}")
            for index, bond in enumerate(bonds)]


def cohort(size, k):
    return dict(CONFIG, acquisition={"selection": {"mode": "cohort_top_k", "cohort_size": size, "k": k}})


@pytest.mark.science
def test_pool_scoring_task_labels_frames_over_the_cutoffs_without_moving_them():
    molecules = dimers()
    before = [molecule.get_atoms().positions.copy() for molecule in molecules]
    results = score_structures(molecules, spring_ensemble(), CONFIG)
    outcomes = [result.get_metadata()["trajectory_outcome"] for result in results]
    assert outcomes == ["completed", "completed", "eligible", "rejected"]
    for result, positions in zip(results, before, strict=True):
        metadata = result.get_metadata()
        assert metadata["step"] == 0 and metadata["simulationtime"] == 0.0
        assert metadata["frame_id"] == f"{result.get_moleculeid()}:step-000000000"
        assert {"Es", "Fs", "Fsmax", "distmin", "Ecrit", "distcrit"} <= set(metadata)
    eligible = results[2]
    np.testing.assert_array_equal(eligible.get_atoms().positions, before[2])
    assert eligible.get_atoms().calc is None and not eligible.get_atoms().constraints
    # The four spring coefficients have population variance 1.25. Only the z force components vary.
    expected = 1.25 ** 0.5
    metadata = eligible.get_metadata()
    assert metadata["Es"] == pytest.approx(expected * 0.8 ** 2)
    assert metadata["Fsmax"] == pytest.approx(2 * 0.8 * expected)
    assert metadata["Fs"] == pytest.approx(metadata["Fsmax"] / 3)
    assert metadata["ranking_score"] == pytest.approx(metadata["Es"] / CONFIG["Escut"])
    assert all(result.get_atoms() is None for index, result in enumerate(results) if index != 2)
    assert results[3].get_metadata()["distcrit"]


def test_pool_scoring_task_offers_cohorts_one_step_zero_candidate_per_frame():
    config = cohort(4, 1)
    frames = dimers([1.5, 1.2, 2.2, 1.7])
    frames[2].update_metadata({"charge": -1, "mult": 2})
    frames[2].get_atoms().set_initial_magnetic_moments([1.0, 0.0])
    results = score_structures(frames, spring_ensemble(), config)
    assert all(result.get_atoms() is None for result in results)
    candidates = [len(result.get_metadata()["acquisition_candidates"]) for result in results]
    assert candidates == [1, 0, 1, 1]
    pool = CohortPool(acquisition_settings(config)["selection"])
    for result in results:
        pool.admit(result, 0)
        pool.record(result)
    [chosen] = pool.ready()
    assert chosen.get_moleculeid() == "mol-0000-0000000002-s000000000"
    np.testing.assert_array_equal(chosen.get_atoms().positions, [[0, 0, 0], [0, 0, 2.2]])
    np.testing.assert_array_equal(chosen.get_atoms().get_initial_magnetic_moments(), [1.0, 0.0])
    assert chosen.get_metadata()["charge"] == -1 and chosen.get_metadata()["mult"] == 2
    assert not chosen.get_atoms().constraints


def test_pool_scoring_task_records_a_frame_it_could_not_score():
    class FailingEngine:
        def __init__(self, atoms_list, *args):
            self.atoms_list = atoms_list

        def observe(self, index):
            raise RuntimeError("no prediction")

    [result] = score_structures(dimers([2.0]), spring_ensemble(), cohort(1, 1), engine_class=FailingEngine)
    metadata = result.get_metadata()
    assert metadata["trajectory_outcome"] == "failed" and "no prediction" in metadata["sampling_error"]
    assert metadata["acquisition_candidates"] == [] and result.get_atoms() is None


@pytest.mark.parametrize("change,reason", [
    ({"acquisition": {"selection": {"mode": "final_frame"}}}, "no final frame"),
    ({"acquisition": {"trajectory_policy": "continue",
                      "selection": {"mode": "cohort_top_k", "cohort_size": 2, "k": 1}}}, "nothing to continue"),
    ({"acquisition": {"selection": {"mode": "cohort_top_k", "cohort_size": 2, "k": 1, "selector": "adaptive_ntk",
                                    "max_candidates_per_trajectory": 1}}}, "'top_k' or 'fps'"),
    ({"acquisition": {"force_atoms": {"indices": [0]}}}, "force_atoms"),
    ({"min_time": 0.1}, "min_time"),
    ({"model_mode": "excited_state"}, "ground-state"),
    ({"max_force_cutoff": 10.0}, "max_force_cutoff"),
    ({"ase_calculator": None}, "ase_calculator or batched_calculator"),
], ids=["final_frame", "continue", "adaptive_ntk", "force_atoms", "min_time", "excited_state", "screen", "no_loader"])
def test_pool_scoring_task_refuses_settings_that_need_dynamics(change, reason):
    with pytest.raises(ValueError, match=reason):
        validate_pool_scoring_config(dict(CONFIG, **change))


def test_pool_scoring_task_declares_the_pool_ledger():
    from alframework.tools.capabilities import declared

    assert "pool_ledger" in declared(pool_scoring_task)
    validate_pool_scoring_config(cohort(4, 1))


def _water_frames():
    frames = []
    for index, stretch in enumerate([0.0, 0.15, 0.3]):
        atoms = WATER.copy()
        atoms.positions[1] += [stretch, 0.0, 0.0]
        frames.append(MoleculesObject(atoms, f"mol-0000-{index:010d}"))
    return frames


def _scored(results):
    return {result.get_moleculeid(): {key: result.get_metadata()[key] for key in ("Es", "Fs", "Fsmax")}
            for result in results}


@pytest.mark.slow
def test_pool_scoring_task_scores_a_trained_hippynn_ensemble(trained_ensemble):
    from alframework.ml_interfaces.hippynn.interface import HIPNN_ASE_load_ensemble

    models = HIPNN_ASE_load_ensemble(str(trained_ensemble), device="cpu")
    scored = _scored(score_structures(_water_frames(), models, dict(CONFIG, Escut=1e-9, Fscut=1e-9)))
    assert len(scored) == 3
    assert all(np.isfinite(list(values.values())).all() and values["Es"] > 0 for values in scored.values())


@pytest.mark.slow
def test_pool_scoring_task_scores_the_same_with_a_packed_engine(trained_ensemble, engine_name):
    from alframework.ml_interfaces.hippynn.interface import HIPNN_ASE_load_ensemble, load_hippynn_batched_ensemble

    config = dict(CONFIG, Escut=1e-9, Fscut=1e-9)
    ase = _scored(score_structures(_water_frames(), HIPNN_ASE_load_ensemble(str(trained_ensemble), device="cpu"),
                                   config))
    packed_config = dict(config, driver={"strategy": "batched", "engine": engine_name},
                         batching={"batch_size": 3}, ase_calculator=None,
                         batched_calculator="alframework.ml_interfaces.hippynn.load_hippynn_batched_ensemble")
    packed = _scored(score_structures(_water_frames(), load_hippynn_batched_ensemble(str(trained_ensemble),
                                                                                       device="cpu"),
                                      packed_config, device="cpu"))
    assert len(ase) == len(packed) == 3
    for name, values in ase.items():
        for key, value in values.items():
            np.testing.assert_allclose(packed[name][key], value, rtol=1e-4, atol=1e-7, err_msg=f"{name} {key}")


def _write_pool(path, bonds):
    with h5py.File(path, "w") as handle:
        group = handle.create_group("H2")
        group["coordinates"] = np.array([[[0, 0, 0], [0, 0, bond]] for bond in bonds], dtype=float)
        group["species"] = np.array(["H", "H"], dtype="S")


def pool_run(tmp_path, monkeypatch, labeled, before_label=None, converge=None, sources=("pool/data-*.h5",)):
    """``run(stop_when)`` for a coordinator that labels a stored pool.

    ``before_label(count, frame)`` can delay or fail a QM task, given how many labels were made and its source frame.
    ``converge(name)`` says whether the label of molecule ``name`` converges.
    """
    @python_app(executors=["alf_QM_executor"])
    def qm(molecule_object):
        metadata = molecule_object.get_metadata()
        if before_label is not None:
            before_label(len(labeled), metadata["geometry_frame"])
        labeled.append((molecule_object.get_moleculeid(), tuple(metadata[key] for key in SOURCE_KEYS)))
        label = fixed_label(molecule_object)
        label.set_converged_flag(converge is None or bool(converge(label.get_moleculeid())))
        return label

    @python_app(executors=["alf_ML_executor"])
    def ml(current_training_id):
        (tmp_path / MODEL_PATTERN.format(current_training_id)).mkdir(parents=True)
        return [True] * 4, current_training_id

    def run(stop_when=lambda status: False, **options):
        return run_alf_driver(
            tmp_path, monkeypatch, builder=external_geometry_builder_task, sampler=pool_scoring_task, qm=qm, ml=ml,
            builder_config={"sources": list(sources), "selection_mode": "shuffled", "selection_seed": 3},
            sampler_config=dict(cohort(6, 2), batching={"batch_size": 3, "max_wait_seconds": 0.05}),
            bootstrap_set=2, finite_bootstrap=True, parallel_samplers=4, target_queued_QM=4,
            maximum_builder_structures=3, retraining={"after": 12, "counts": "sampled"}, gpus_per_node=0,
            poll_interval=0.1, stop_when=stop_when, **options)
    return run


def ledger_entries(tmp_path):
    return [json.loads(line) for line in (tmp_path / "status-pool-frames.jsonl").read_text().splitlines()]


def stored_frames(tmp_path):
    """The pool frame of every stored label, from the molecule IDs the ledger sent them under."""
    sent = {entry["molecule_id"]: (entry["sha256"], entry["group"], entry["frame"])
            for entry in ledger_entries(tmp_path) if "ended" not in entry}
    return [sent[name] for name in stored_ids(tmp_path / "h5")]


def write_stretched_pool(tmp_path, *frames):
    """A file of dimers for each count in ``frames``, all stretched past the cutoff, so every one is eligible."""
    (tmp_path / "pool").mkdir()
    rng = np.random.default_rng(5)
    for number, count in enumerate(frames):
        _write_pool(tmp_path / "pool" / f"data-{number:04d}.h5", 1.2 + rng.uniform(0.25, 0.9, count))


@pytest.mark.integration
@pytest.mark.slow
def test_pool_selection_never_labels_a_stored_frame_twice(tmp_path, monkeypatch):
    # Every frame is eligible, so each cohort has frames to choose and the loop keeps retraining.
    write_stretched_pool(tmp_path, 24, 16)
    labeled = []
    run = pool_run(tmp_path, monkeypatch, labeled)
    first = run(lambda status: status["current_model_id"] >= 2)
    assert first.status["lifetime_failed_sampler_tasks"] == 0 and first.status["lifetime_failed_QM_tasks"] == 0
    before_restart = len(labeled)
    # A restart reads the ledger, so the next generation still skips every frame labeled before it.
    run(lambda status: status["current_model_id"] >= 3, killed=False)
    sources = [source for _, source in labeled]
    stored = stored_frames(tmp_path)
    assert len(stored) == len(set(stored)), "a stored frame was labeled twice"
    assert len(labeled) > before_restart >= 4
    bootstrap = [name for name, _ in labeled if name.startswith("mol-boot-")]
    active = [name for name, _ in labeled if not name.startswith("mol-boot-")]
    assert len(bootstrap) >= 2 and active and all(name.endswith("-s000000000") for name in active)
    assert {(entry["sha256"], entry["group"], entry["frame"]) for entry in ledger_entries(tmp_path)
            if "ended" not in entry} == set(sources)


@pytest.mark.integration
@pytest.mark.slow
def test_pool_run_ends_once_every_eligible_frame_is_labeled(tmp_path, monkeypatch, capsys):
    (tmp_path / "pool").mkdir()
    # Frames 0-6 are eligible. Frames 7-9 sit at the springs' rest length, where the ensemble agrees.
    _write_pool(tmp_path / "pool" / "data-0000.h5", [1.5, 1.6, 1.7, 1.8, 1.9, 2.0, 2.1, 1.2, 1.2, 1.2])
    labeled = []
    run = pool_run(tmp_path, monkeypatch, labeled)()
    assert run.coordinator_cleaned_up, "the run stops by itself and releases its allocation"
    frames = [frame for _, _, frame in stored_frames(tmp_path)]
    assert len(frames) == len(set(frames)) and set(range(7)) <= set(frames)
    active = {source[2] for name, source in labeled if not name.startswith("mol-boot-")}
    assert active and active <= set(range(7))
    # The labels too few for retraining.after still train a last model, which selects nothing more.
    assert run.status["current_h5_id"] == run.status["current_training_id"] == run.status["current_model_id"] + 1
    assert "Stopping: stored" in (out := capsys.readouterr().out) and "every pool frame was sent to QM" in out


@pytest.mark.integration
@pytest.mark.slow
@pytest.mark.parametrize("killed", [True, False], ids=["killed", "stopped"])
def test_pool_frames_in_flight_at_a_stop_are_labeled_after_a_restart(tmp_path, monkeypatch, killed):
    write_stretched_pool(tmp_path, 14)
    labeled, release = [], threading.Event()
    run = pool_run(tmp_path, monkeypatch, labeled,
                   before_label=lambda count, frame: release.wait(30) if count >= 4 else None)
    unfinished = []

    def in_flight(status):
        path = tmp_path / "status-pool-frames.jsonl"
        if status["current_model_id"] < 0 or not path.exists():
            return False
        entries = ledger_entries(tmp_path)
        ended = {name for entry in entries for name in entry.get("ended", ())}
        unfinished[:] = [entry["frame"] for entry in entries if entry.get("molecule_id", None) not in ended | {None}]
        if len(unfinished) < 2:
            return False
        threading.Timer(0.5, release.set).start()  # The tasks finish only after the coordinator stopped.
        return True

    run(in_flight, killed=killed)
    assert len(unfinished) >= 2
    restarted = run()
    assert restarted.coordinator_cleaned_up
    frames = [frame for _, _, frame in stored_frames(tmp_path)]
    assert sorted(frames) == list(range(14)), "every frame is stored once, including those the stop interrupted"


@pytest.mark.integration
@pytest.mark.slow
def test_pool_frame_lost_with_its_worker_is_labeled_later_and_a_failed_one_is_not(tmp_path, monkeypatch):
    from parsl.executors.high_throughput.errors import ManagerLost

    write_stretched_pool(tmp_path, 12)
    labeled, failures = [], {}

    def fail_two(count, frame):
        if count < 2:  # The bootstrap.
            return
        if not failures:
            failures["worker"] = frame
            raise ManagerLost(b"expired", "worker")
        if failures.setdefault("own", frame if frame != failures["worker"] else None) == frame:
            raise RuntimeError("no SCF")

    run = pool_run(tmp_path, monkeypatch, labeled, before_label=fail_two)()
    assert run.coordinator_cleaned_up and None not in failures.values()
    assert run.status["lifetime_failed_QM_tasks"] == 2, "the frame that failed by itself isn't sent again"
    frames = [frame for _, _, frame in stored_frames(tmp_path)]
    assert sorted([*frames, failures["own"]]) == list(range(12))


@pytest.mark.integration
@pytest.mark.slow
def test_pool_run_that_ended_continues_with_a_file_added_to_the_pool(tmp_path, monkeypatch):
    write_stretched_pool(tmp_path, 9)
    labeled, converge = [], []

    def finish():
        run = pool_run(tmp_path, monkeypatch, labeled, converge=lambda name: converge or "boot" in name)()
        assert run.coordinator_cleaned_up
        return len(list((tmp_path / "h5").glob("*.h5"))), len(stored_frames(tmp_path))

    # No active label converges, so nothing is stored after the bootstrap, not even an empty shard. A restart agrees.
    assert finish() == (1, 2) and len(labeled) == 9
    assert finish() == (1, 2) and len(labeled) == 9
    converge.append(True)
    _write_pool(tmp_path / "pool" / "data-0001.h5", [1.7, 1.8, 1.9])
    assert finish()[1] == 5 and len(labeled) == 12


@pytest.mark.integration
@pytest.mark.slow
@pytest.mark.parametrize("removed, reason", [
    (["status-pool-frames.jsonl"], "records 0 frames sent to QM"),
    (["status.json", "h5", "models"], "belongs to an earlier run"),
], ids=["ledger_missing", "ledger_left_over"])
def test_pool_run_stops_at_startup_when_its_ledger_does_not_match(tmp_path, monkeypatch, removed, reason):
    write_stretched_pool(tmp_path, 24)
    labeled = []
    run = pool_run(tmp_path, monkeypatch, labeled)
    run(lambda status: status["current_model_id"] >= 1)
    for name in removed:
        path = tmp_path / name
        shutil.rmtree(path) if path.is_dir() else path.unlink()
    count = len(labeled)
    with pytest.raises(ValueError, match=reason):
        run()
    assert len(labeled) == count


@pytest.mark.integration
def test_pool_run_refuses_its_own_shards_as_sources_at_startup_and_on_reload(tmp_path, monkeypatch):
    from alframework.tools.config import WorkflowConfigs
    from alframework.tools.preflight import check_reloaded_stages

    labeled = []
    with pytest.raises(ValueError, match="own label shards"):
        pool_run(tmp_path, monkeypatch, labeled, sources=["h5/*.h5"])(arguments=["--check_config"])
    tasks = [SimpleNamespace(func=function) for function in
             (lambda moleculeids, builder_config: None, pool_scoring_task.func, lambda molecule_object: None,
              lambda ML_config: None)]
    configs = WorkflowConfigs(master={"h5_path": "h5/data-{:04d}.h5", "master_directory": str(tmp_path),
                                      "model_path": "model-{:04d}"},
                              builder={"sources": ["h5/data-*.h5"]}, sampler=cohort(6, 2), QM={}, ML={})
    with pytest.raises(ValueError, match="own label shards"):
        check_reloaded_stages(configs, *tasks, {"current_model_id": 1})
    configs.builder = {"sources": ["pool/data-*.h5"]}
    check_reloaded_stages(configs, *tasks, {"current_model_id": 1})


@pytest.mark.parametrize("settings, reason", [
    (dict(MLMD_calculator_options={"udd_bias_weight": -1.0}), "MLMD_calculator_options"),
    (dict(udd_bias_weight=1.0), "udd_bias_weight"),
    (dict(sampling_windows=[{}]), "sampling_windows"),
    (dict(maxt=0.2), "maxt"),
    (dict(velocity_initialization="maxwell_boltzmann_if_missing"), "velocity_initialization"),
    (dict(min_time=-1), "min_time"),
    (dict(distcut=np.nan), "distcut"),
    (dict(Escut=np.inf), "Escut"),
    (dict(driver={"engine": "lammps"}), "lammps"),
    (dict(batching={"partial_policy": "timeout"}), "batching.batch_size is required"),
    (dict(batched_calculator_options={"device": "cuda"}), "batched_calculator_options"),
    (dict(driver={"engine": "torchsim"}, ase_calculator=None,
          batched_calculator="an_adapter.loader", batched_calculator_options={"device": "cpu"}), "device"),
])
def test_pool_preflight_rejects_incompatible_dynamics_and_loader_options(settings, reason):
    from alframework.tools.capabilities import validate_task_config

    with pytest.raises(ValueError, match=reason):
        validate_task_config(pool_scoring_task, dict(CONFIG, **settings), {})


def test_pool_scoring_accepts_a_batch_size_supplied_by_master_sizing():
    from alframework.tools.capabilities import validate_task_config
    from alframework.tools.preflight import resolve_sizing
    from alframework.tools.sampler_coordinator import driver_settings

    master = {"sizing": {"trajectories_per_sampler_task": 5, "sampler_tasks_at_once": 2}}
    config = dict(CONFIG, driver={"strategy": "batched"}, batching={"partial_policy": "timeout"})
    validate_task_config(pool_scoring_task, config, master)
    with pytest.raises(ValueError, match="batching.batch_size is required"):
        driver_settings(config)
    resolve_sizing(master, config, {}, {}, sampler=pool_scoring_task)
    batching = driver_settings(config)["batching"]
    assert batching["batch_size"] == 5 and batching["partial_policy"] == "timeout"
    assert master["parallel_samplers"] == 10


def test_pool_rejects_a_structure_whose_state_differs_from_the_models():
    class ChargedEnsemble(list):
        charge = 2
        spin = 1

    frames = dimers([2.0])
    frames[0].update_metadata({"charge": 0})
    with pytest.raises(ValueError, match="charge"):
        score_structures(frames, ChargedEnsemble(spring_ensemble()), CONFIG)

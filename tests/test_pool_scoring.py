"""Pool scoring: choosing stored frames to label by ensemble disagreement, without dynamics.

The scorer runs on spring stand-ins whose members disagree more the further a bond is from its rest length, plus one
real HIPPYNN ensemble, through the ASE and packed engines. The full loop runs through the real coordinator with the
real external geometry builder.
"""

import json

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
from tests.helpers.driver import MODEL_PATTERN, run_alf_driver
from tests.helpers.fakes import spring_ensemble
from tests.helpers.molecules import WATER

CONFIG = {"ase_calculator": "tests.helpers.fakes.load_spring_ensemble", "Escut": 0.05, "Fscut": 100.0,
          "distcut": 0.7, "device": "cpu"}
# Bond lengths: at the springs' rest length, slightly and strongly stretched, and a close contact.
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


@pytest.mark.integration
@pytest.mark.slow
def test_pool_selection_never_labels_a_stored_frame_twice(tmp_path, monkeypatch):
    (tmp_path / "pool").mkdir()
    # Every bond is stretched past the cutoff, so each cohort has frames to choose and the loop keeps retraining.
    rng = np.random.default_rng(5)
    _write_pool(tmp_path / "pool" / "data-0000.h5", 1.2 + rng.uniform(0.25, 0.9, 24))
    _write_pool(tmp_path / "pool" / "data-0001.h5", 1.2 + rng.uniform(0.25, 0.9, 16))
    labeled = []

    @python_app(executors=["alf_QM_executor"])
    def qm(molecule_object):
        metadata = molecule_object.get_metadata()
        labeled.append((molecule_object.get_moleculeid(), tuple(metadata[key] for key in SOURCE_KEYS)))
        molecule_object.store_results({"energy": -1.0, "forces": np.zeros((len(molecule_object), 3))})
        molecule_object.set_converged_flag(True)
        return molecule_object

    @python_app(executors=["alf_ML_executor"])
    def ml(current_training_id):
        (tmp_path / MODEL_PATTERN.format(current_training_id)).mkdir(parents=True)
        return [True] * 4, current_training_id

    def run(stop_when):
        return run_alf_driver(
            tmp_path, monkeypatch, builder=external_geometry_builder_task, sampler=pool_scoring_task, qm=qm, ml=ml,
            builder_config={"sources": ["pool/data-*.h5"], "selection_mode": "shuffled", "selection_seed": 3},
            sampler_config=dict(cohort(6, 2), batching={"batch_size": 3, "max_wait_seconds": 0.05}),
            bootstrap_set=2, finite_bootstrap=True, parallel_samplers=4, target_queued_QM=4,
            maximum_builder_structures=3, retraining={"after": 12, "counts": "sampled"}, gpus_per_node=0,
            poll_interval=0.1, stop_when=stop_when)

    first = run(lambda status: status["current_model_id"] >= 2)
    assert first.status["lifetime_failed_sampler_tasks"] == 0 and first.status["lifetime_failed_QM_tasks"] == 0
    before_restart = len(labeled)
    # A restart reads the ledger, so the next generation still skips every frame sent before it.
    run(lambda status: status["current_model_id"] >= 3)
    sources = [source for _, source in labeled]
    assert len(sources) == len(set(sources)), "a stored frame was labeled twice"
    assert len(labeled) > before_restart >= 4
    bootstrap = [name for name, _ in labeled if name.startswith("mol-boot-")]
    active = [name for name, _ in labeled if not name.startswith("mol-boot-")]
    assert len(bootstrap) >= 2 and active and all(name.endswith("-s000000000") for name in active)
    ledger = [json.loads(line) for line in (tmp_path / "status-pool-frames.jsonl").read_text().splitlines()]
    assert {(entry["sha256"], entry["group"], entry["frame"]) for entry in ledger} == set(sources)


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
    (dict(batched_calculator_options={"device": "cuda"}), "batched_calculator_options"),
    (dict(driver={"engine": "torchsim"}, ase_calculator=None,
          batched_calculator="an_adapter.loader", batched_calculator_options={"device": "cpu"}), "device"),
])
def test_pool_preflight_rejects_incompatible_dynamics_and_loader_options(settings, reason):
    from alframework.tools.capabilities import validate_task_config

    with pytest.raises(ValueError, match=reason):
        validate_task_config(pool_scoring_task, dict(CONFIG, **settings), {})


def test_pool_rejects_a_structure_whose_state_differs_from_the_models():
    class ChargedEnsemble(list):
        charge = 2
        spin = 1

    frames = dimers([2.0])
    frames[0].update_metadata({"charge": 0})
    with pytest.raises(ValueError, match="charge"):
        score_structures(frames, ChargedEnsemble(spring_ensemble()), CONFIG)

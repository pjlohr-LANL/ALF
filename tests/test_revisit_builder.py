"""The revisit builder: new trajectories start from frames that sampling sent to QM.

The coordinator's side saves the selected frames and publishes those a model trained on, from real label shards. The
builder's side draws from them. The full loop runs through the real coordinator with a sampler that moves dimers.
"""

import json
import pickle
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from ase.constraints import FixAtoms

from alframework.builders.adaptive_builder import adaptive_builder_task, validate_adaptive_builder_config
from alframework.builders.revisit_builder import (draw_weights, revisit_builder_task,
                                                  validate_revisit_builder_config)
from alframework.testing import check_builder_task
from alframework.tools.adaptive_recipes import AdaptiveRecipes
from alframework.tools.data_shards import store_current_data
from alframework.tools.ensemble_training import member_directory
from alframework.tools.label_hdf5 import frame_ids
from alframework.tools.molecules import MoleculesObject
from alframework.tools.revisit_frames import RevisitFrames, check_revisits, published_frames, write_revisit_rows
from alframework.tools.tasks import alf_task
from tests.helpers.driver import fixed_label, restart_tasks, run_alf_driver, stored_ids
from tests.helpers.fakes import dimer_builder_task
from tests.helpers.labels import PROPERTIES

REVISIT = {"builder_task": "alframework.builders.revisit_builder.revisit_builder_task"}
CONFIG = {"recipes": {"new": {"builder_task": "tests.helpers.fakes.dimer_builder_task", "settings": {"bond": 1.2}},
                      "revisit": {**REVISIT, "settings": {"recent_rounds": 1}}}}


def slab(name, height=1.8):
    """An adsorbate over two fixed substrate atoms, as a builder returns it, with a charge and spin."""
    atoms = Atoms("Cu2OH", positions=[[0, 0, 0], [2, 0, 0], [0.5, 0.4, height], [0.5, 0.4, height + 1]],
                  cell=[4, 5, 12], pbc=True, tags=[0, 0, 2, 2], info={"site": "top"})
    atoms.set_constraint(FixAtoms([0, 1]))
    structure = MoleculesObject(atoms, name)
    structure.update_metadata({"charge": -1, "mult": 2, "surface_builder": {"facet": [1, 1, 1]}})
    return structure


def sampled(structure, score=1.5, shift=0.3):
    """``structure`` as a sampler returns it: moved, with velocities and results of its own."""
    RevisitFrames.note_builder_metadata(structure)
    atoms = structure.get_atoms()
    atoms.positions[2:] += [shift, 0, 0]
    atoms.set_velocities(np.full((len(atoms), 3), 0.01))
    structure.update_metadata({"Es": 7.0, "step": 40, "sampling_model_id": 0, "ranking_score": score})
    return structure


def record_members(model_path, context, splits=None):
    """Simulate final train splits in member order. By default keep every row."""
    ensemble = model_path.format(context["model"])
    rows = {name: dict(shard=path, group="/" + group, row=row)
            for path in context["paths"] for (group, row), name in frame_ids(path).items()}
    for member in range(context["members"]):
        names = splits[member] if splits is not None else rows
        directory = Path(member_directory(ensemble, member))
        directory.mkdir(parents=True, exist_ok=True)
        if names is not None:
            write_revisit_rows(directory, context, (rows[name] for name in names))


class Run:
    """The files and status of a run whose coordinator calls ``frames``, without its tasks."""

    def __init__(self, directory, rounds=2):
        self.master = {"status_path": str(directory / "status.txt"), "h5_path": str(directory / "h5/data-{:04d}.h5"),
                       "model_path": str(directory / "models/model-{:04d}")}
        self.directory, self.rounds = directory / "status.txt.revisit_frames", rounds
        self.status = {"current_model_id": 0, "current_training_id": 1, "current_h5_id": 1}
        (directory / "h5").mkdir()
        record_members(self.master["model_path"], dict(model=0, shards=1, members=1, paths=[]))
        self.frames = self.restart()

    def restart(self):
        self.frames = RevisitFrames(self.directory, self.master["h5_path"], self.rounds, self.master["model_path"])
        self.frames.update(self.status)
        return self.frames

    def select(self, *structures):
        self.frames.save(structures, self.status)
        return list(structures)

    def store(self, structures, unconverged=()):
        """Store the labels of ``structures`` as the next shard."""
        for structure in structures:
            fixed_label(structure).set_converged_flag(structure.get_moleculeid() not in unconverged)
        store_current_data(self.master["h5_path"].format(self.status["current_h5_id"]), structures, PROPERTIES)
        self.status["current_h5_id"] += 1

    def train(self, splits=None):
        config = self.frames.training_config({"n_models": len(splits) if splits else 1}, self.status)
        record_members(self.master["model_path"], config["_revisit"], splits)

    def promote(self, splits=None):
        """Finish a training that started after the last store."""
        self.train(splits)
        self.status["current_model_id"] = self.status["current_training_id"]
        self.status["current_training_id"] += 1
        self.frames.update(self.status)

    def published(self, rounds=2):
        frames = published_frames(self.master["status_path"], self.status["current_model_id"], rounds)
        return [frame["id"] for frame in frames]

    def build(self, ids=("mol-0001-0000000000",), **config):
        return revisit_builder_task.func(moleculeids=list(ids), builder_config=config,
                                         status_path=self.master["status_path"],
                                         current_model_id=self.status["current_model_id"])


def test_revisit_builder_task_returns_a_whole_frame_without_its_velocities_or_sampling_results(tmp_path):
    run = Run(tmp_path)
    frame, = run.select(sampled(slab("mol-0000-0000000004")))
    found = frame.get_atoms().copy()
    run.store([frame])
    run.promote()
    built, = run.build()
    atoms, metadata = built.get_atoms(), built.get_metadata()
    assert built.get_moleculeid() == "mol-0001-0000000000"
    assert atoms.get_positions() == pytest.approx(found.get_positions()) and atoms.positions[2, 0] == 0.8
    assert atoms.get_chemical_symbols() == ["Cu", "Cu", "O", "H"] and atoms.pbc.all()
    assert atoms.cell.lengths() == pytest.approx([4, 5, 12])
    assert list(atoms.get_tags()) == [0, 0, 2, 2] and atoms.info == {"site": "top"}
    assert [list(constraint.get_indices()) for constraint in atoms.constraints] == [[0, 1]]
    assert not atoms.has("momenta") and atoms.calc is None
    assert metadata == {"charge": -1, "mult": 2, "surface_builder": {"facet": [1, 1, 1]},
                        "revisit_source": "mol-0000-0000000004", "revisit_score": 1.5, "revisit_depth": 1}
    assert not built.get_results()
    # A frame found from a revisited structure is one step further from a built one.
    run.store(run.select(sampled(built, score=2.5)))
    run.promote()
    again, = run.build(recent_rounds=1)
    assert again.get_metadata()["revisit_source"] == "mol-0001-0000000000"
    assert again.get_metadata()["revisit_depth"] == 2 and again.get_metadata()["mult"] == 2
    assert again.get_atoms().positions[2, 0] == pytest.approx(1.1)


def test_revisit_builder_task_shakes_only_atoms_that_can_move_and_repeats_itself(tmp_path):
    run = Run(tmp_path)
    run.store(run.select(sampled(slab("mol-0000-0000000004"))))
    run.promote()
    ids = [f"mol-0001-{n:010d}" for n in range(200)]
    still = run.build()[0].get_atoms().positions
    moves = np.array([built.get_atoms().positions - still for built in run.build(ids, shake=0.05)])
    assert not moves[:, :2].any()
    assert moves[:, 2:].std() == pytest.approx(0.05, rel=0.1) and moves[:, 2:].mean() == pytest.approx(0, abs=0.01)
    [alone] = run.build([ids[7]], shake=0.05)
    assert alone.get_atoms().positions - still == pytest.approx(moves[7])
    [other_seed] = run.build([ids[7]], shake=0.05, seed=1)
    assert other_seed.get_atoms().positions[2] != pytest.approx(alone.get_atoms().positions[2])


def test_revisit_frames_publish_only_converged_labels_the_model_trained_on(tmp_path):
    run = Run(tmp_path)
    first = run.select(*(sampled(slab(name)) for name in ("a", "b", "c")))
    assert run.published() == []  # The first model trained on the bootstrap alone.
    run.store(first[:2], unconverged=("b",))  # QM is still running for the third.
    run.promote()
    assert run.published() == ["a"]
    second = run.select(sampled(slab("d")))
    run.store([first[2], *second])
    run.train()
    run.status["current_training_id"] += 1  # Training on it now, while the older model samples.
    run.frames.update(run.status)
    assert run.published() == ["a"]
    # A restart reads the actual training records even if several retries followed the same store.
    (run.directory / "model-0001.json").unlink()
    run.status["current_training_id"] += 2
    run.restart()
    assert run.published() == ["a"]
    run.status["current_model_id"] = 2
    run.frames.update(run.status)
    assert run.published() == ["a", "c", "d"] and run.published(rounds=1) == ["c", "d"]


def test_revisit_builder_draws_only_the_row_selected_for_training(tmp_path):
    from alframework.ml_interfaces.training_selection import select_rows

    run = Run(tmp_path)
    frames = run.select(*(sampled(slab(f"frame-{i}", height=1.8 + i / 10)) for i in range(4)))
    run.store(frames)
    path = run.master["h5_path"].format(1)
    labels = frame_ids(path)
    inputs = [dict(shard=path, group=group, row=row) for group, row in labels]
    member = tmp_path / "member"
    member.mkdir()
    selected = select_rows({"method": "random", "max_structures": 1}, inputs,
                           [frame.get_atoms().numbers for frame in frames], member, split_seed=4)
    trained = [list(labels.values())[i] for i in selected]
    run.promote([trained])
    assert len(trained) == 1 and run.published() == trained
    assert {m.get_metadata()["revisit_source"] for m in run.build([f"mol-{i}" for i in range(40)])} == set(trained)


def test_revisit_builder_starts_from_frames_more_than_half_of_the_members_trained_on(tmp_path):
    run = Run(tmp_path)
    run.store(run.select(*(sampled(slab(name)) for name in ("all", "three", "two", "one", "none"))))
    run.promote([["all", "three", "two", "one"], ["all", "three", "two"], ["all", "three"], ["all"]])
    assert run.published() == ["all", "three"]
    assert [name for name in ("all", "three", "two", "one", "none") if run.frames.eligible(name)] == ["all", "three"]
    run.promote([["two", "one"], ["two"], []])
    assert run.published() == ["two"]


def test_revisit_builder_requires_both_members_of_a_pair(tmp_path):
    run = Run(tmp_path)
    run.store(run.select(*(sampled(slab(name)) for name in ("shared", "held-out", "filtered"))))
    run.promote([["shared", "held-out"], ["shared", "filtered"]])
    assert run.published() == ["shared"] and run.frames.eligible("shared")
    run.promote([["shared"], ["filtered"]])
    assert run.published() == [] and not run.frames.eligible("shared")
    AdaptiveRecipes.for_run(adaptive_builder_task, CONFIG, run.status, None, run.frames)
    assert run.status["adaptive_recipe_probabilities"] == {"new": 1.0, "revisit": 0.0}


def test_revisit_restart_rebuilds_an_index_that_required_every_member(tmp_path):
    run = Run(tmp_path)
    run.store(run.select(sampled(slab("two")), sampled(slab("one"))))
    run.promote([["two"], ["two"], ["one"]])
    path = run.directory / "model-0001.json"
    # The old writer found no frame used by all three members.
    path.write_text(json.dumps(dict(format=2, model=1, shards=2, rounds=2, frames=[])))
    run.restart()
    assert run.published() == ["two"]
    assert run.frames.eligible("two") and not run.frames.eligible("one")
    assert run.build()[0].get_metadata()["revisit_source"] == "two"
    assert json.loads(path.read_text())["format"] == 3


@pytest.mark.parametrize("version", [1, 2])
def test_revisit_restart_never_uses_legacy_index_or_incomplete_training_records(tmp_path, capsys, version):
    run = Run(tmp_path)
    run.store(run.select(sampled(slab("held-out"))))
    run.promote([["held-out"], None])
    assert run.published() == [] and "model-01" in capsys.readouterr().out
    path = run.directory / "model-0001.json"
    legacy = dict(format=version, model=1, shards=2, rounds=2, frames=[dict(id="held-out", shard=1)])
    path.write_text(json.dumps(legacy))
    assert run.published() == []
    run.restart()
    assert run.published() == []
    assert json.loads(path.read_text())["format"] == 3
    run.promote([["held-out"], ["held-out"]])
    assert run.published() == ["held-out"]


def test_revisit_requires_all_expected_members_and_ignores_failed_attempts(tmp_path):
    run = Run(tmp_path)
    run.store(run.select(sampled(slab("a"))))
    run.promote([["a"], []])
    ensemble = Path(run.master["model_path"].format(1))
    (ensemble / "model-01").rename(ensemble / "failed-model-01-attempt-0")
    (run.directory / "model-0001.json").unlink()
    run.restart()
    assert run.published() == []
    run.promote([["a"]])
    assert run.published() == ["a"]


def test_revisit_frames_forget_frames_older_than_the_window(tmp_path):
    run = Run(tmp_path, rounds=1)
    for n in range(5):
        run.store(run.select(sampled(slab(f"frame-{n}"))))
        run.promote()
        assert run.published() == [f"frame-{n}"]
    # The model before the current one keeps its frames for builder tasks that still run.
    older = published_frames(run.master["status_path"], 4, 1)
    assert [frame["id"] for frame in older] == ["frame-3"]
    assert revisit_builder_task.func(["x"], {}, run.master["status_path"], 4)[0].get_metadata()[
        "revisit_source"] == "frame-3"
    assert sorted(path.name for path in run.directory.iterdir()) == [
        "model-0004.json", "model-0005.json", "selected-0004-00000003.pkl", "selected-0005-00000004.pkl"]
    # A run that starts over in the directory doesn't inherit them.
    run.status.update(current_model_id=-1, current_training_id=0, current_h5_id=0)
    run.restart()
    assert list(run.directory.iterdir()) == []


def test_revisit_frames_are_the_same_after_a_restart_and_cover_more_rounds_when_asked(tmp_path):
    run = Run(tmp_path, rounds=1)
    for n in range(2):
        run.store(run.select(sampled(slab(f"frame-{n}"))))
        run.promote()
    before = run.build([f"mol-0002-{n:010d}" for n in range(3)])
    index = (run.directory / "model-0002.json").read_bytes()
    run.restart()
    assert (run.directory / "model-0002.json").read_bytes() == index
    assert [m.get_metadata() for m in run.build([m.get_moleculeid() for m in before])] == [
        m.get_metadata() for m in before]
    run.rounds = 2
    run.restart()
    assert run.published() == ["frame-0", "frame-1"]
    # Numbering goes on, so a later piece never replaces an earlier one.
    run.select(sampled(slab("frame-2")))
    assert (run.directory / "selected-0003-00000002.pkl").exists()


def test_revisit_frames_leave_out_structures_submitted_before_a_builder_used_them(tmp_path):
    """Their charge can't be told from a sampling result, so a revisited structure would lose it."""
    run = Run(tmp_path)
    early, late = sampled(slab("early")), sampled(slab("late"))
    del early.get_metadata()["builder_metadata_keys"]
    run.store(run.select(early, late))
    run.promote()
    assert run.published() == ["late"]


def test_revisit_frames_are_written_in_pieces_a_builder_worker_can_read_alone(tmp_path):
    run = Run(tmp_path)
    run.frames.PIECE_SIZE = 2
    run.store(run.select(*(sampled(slab(f"frame-{n}", height=2 + n / 10)) for n in range(5))))
    run.promote()
    pieces = sorted(run.directory.glob("selected-*.pkl"))
    assert [len(pickle.loads(path.read_bytes())["frames"]) for path in pieces] == [2, 2, 1]
    heights = {m.get_metadata()["revisit_source"]: m.get_atoms().positions[2, 2]
               for m in run.build([f"x-{n}" for n in range(60)])}
    assert heights == pytest.approx({f"frame-{n}": 2 + n / 10 for n in range(5)})


def test_revisit_builder_task_prefers_uncertain_frames_by_rank(tmp_path):
    # One extreme score weighs no more than the highest of four does: 4 / (1 + 2 + 3 + 4).
    assert draw_weights([3.0, 1.0, 1e9, 2.0]) == pytest.approx([0.3, 0.1, 0.4, 0.2])
    # Equal scores share their ranks, and a frame its sampler didn't score comes last.
    assert draw_weights([2.0, None, 2.0, np.inf]) == pytest.approx([0.25, 0.1, 0.25, 0.4])
    assert draw_weights([None, None]) == pytest.approx([0.5, 0.5])
    assert draw_weights([3.0, 1.0, 1e9, 2.0], prefer_uncertain=False) == pytest.approx([0.25] * 4)
    run = Run(tmp_path)
    scores = {"low": 1.0, "high": 1e9, "middle": 3.0, "unscored": float("nan")}
    run.store(run.select(*(sampled(slab(name), score=score) for name, score in scores.items())))
    run.promote()
    ids = [f"mol-0001-{n:010d}" for n in range(4000)]
    for config, expected in (({}, {"high": 0.4, "middle": 0.3, "low": 0.2, "unscored": 0.1}),
                             ({"prefer_uncertain": False}, dict.fromkeys(scores, 0.25))):
        drawn = [m.get_metadata()["revisit_source"] for m in run.build(ids, **config)]
        assert {name: drawn.count(name) / len(ids) for name in scores} == pytest.approx(expected, abs=0.03)
    assert run.build(ids[:50], prefer_uncertain=True)[0].get_metadata()["revisit_score"] in (1.0, 3.0, 1e9, None)


def test_revisit_builder_task_names_the_model_without_frames(tmp_path):
    run = Run(tmp_path)
    for model, reason in ((0, "members of model 0000"), (3, "model 0003 has no sampled frames")):
        run.status["current_model_id"] = model
        failure = run.build()
        with pytest.raises((ValueError, FileNotFoundError), match=reason):
            failure.reraise()


@pytest.mark.parametrize("config,reason", [
    ({"prefer_uncertain": "yes"}, "prefer_uncertain must be true or false"),
    ({"recent_rounds": 0}, "recent_rounds"),
    ({"shake": -0.1}, "shake"),
    ({"seed": 1.5}, "seed"),
    ({"prefer_uncertian": True}, "Unknown revisit builder settings \\['prefer_uncertian'\\]"),
])
def test_revisit_builder_task_refuses_settings_it_cannot_use(config, reason):
    with pytest.raises(ValueError, match=reason):
        validate_revisit_builder_config(config)
    with pytest.raises(ValueError, match="recipe 'revisit' failed validation"):
        validate_adaptive_builder_config({"recipes": {**CONFIG["recipes"], "revisit": {**REVISIT, "settings": config}}})


@alf_task("sampler", declares=("revisit_frames",))
def moving_sampler_task(molecule_object, sampler_config):
    """Stretch a dimer by 0.1 Å and select it."""
    atoms = molecule_object.get_atoms()
    atoms.positions[1, 2] += 0.1
    molecule_object.update_metadata({"ranking_score": 1.0, "Es": 2.0})
    return molecule_object


@alf_task("sampler")
def plain_sampler_task(molecule_object, sampler_config):
    return molecule_object


@alf_task("ML", declares=("revisit_frames",))
def recording_ml_task(ML_config, model_path, current_training_id):
    if "_revisit" in ML_config:
        record_members(model_path, ML_config["_revisit"])
    return [True] * ML_config["n_models"], current_training_id


def test_a_run_that_cannot_revisit_frames_is_refused_at_startup():
    master = {"builder_task": "the.builder", "sampler_task": "the.sampler", "ML_task": "the.trainer"}

    def check(builder=adaptive_builder_task, config=CONFIG, sampler=moving_sampler_task, settings={"min_time": 0.1},
              ml=recording_ml_task, ml_config=None):
        check_revisits(builder, config, sampler, settings, master, ml, ml_config or {"n_models": 2})

    check()
    with pytest.raises(ValueError, match="the.trainer does not"):
        check(ml=plain_sampler_task)
    with pytest.raises(ValueError, match="n_models"):
        check(ml_config={"n_models": 0})
    with pytest.raises(ValueError, match="does not"):
        check(ml_config={"fine_tune": {"adapter": "builtins.object"}})
    with pytest.raises(ValueError, match="the.sampler doesn't declare 'revisit_frames'"):
        check(sampler=plain_sampler_task)
    with pytest.raises(ValueError, match="must set min_time"):
        check(settings={})
    with pytest.raises(ValueError, match="the.builder starts from sampled frames, and the bootstrap has none"):
        check(builder=revisit_builder_task, config={})
    # Without such a recipe, neither is needed.
    check(config={"recipes": {"new": CONFIG["recipes"]["new"]}}, sampler=plain_sampler_task, settings={})
    check(builder=dimer_builder_task, config={"bond": 1.0}, sampler=plain_sampler_task, settings={})
    for config in ({"recipes": {"revisit": REVISIT}}, {**REVISIT, "factors": {"push": {"none": {}, "small": {}}}}):
        with pytest.raises(ValueError, match="Every adaptive builder choice starts from sampled frames"):
            validate_adaptive_builder_config(config)


@pytest.mark.parametrize("task,declared", [
    ("alframework.samplers.mlmd_sampling.simple_mlmd_sampling_task", True),
    ("alframework.samplers.udd_sampling.simple_udd_sampling_task", True),
    ("alframework.samplers.batched_mlmd.mlmd_trajectories_task", True),
    ("alframework.samplers.reactive_sampler.reactive_sampling", False),
    ("alframework.samplers.batched_reactive.batched_reactive_task", False),
])
def test_mlmd_samplers_give_frames_to_revisit_and_reaction_paths_do_not(task, declared):
    from alframework.tools.capabilities import supports
    from alframework.tools.config import load_module_from_string

    assert supports(load_module_from_string(task), "revisit_frames") is declared


def test_builder_recipes_share_the_draws_of_one_with_nothing_to_revisit(tmp_path):
    run = Run(tmp_path)
    config = {"recipes": {**CONFIG["recipes"],
                          "wide": {**CONFIG["recipes"]["new"], "share": 2, "settings": {"bond": 2.0}},
                          "revisit": {**CONFIG["recipes"]["revisit"], "share": 3}}}
    recipes = AdaptiveRecipes.for_run(adaptive_builder_task, config, run.status, None, run.frames)
    assert run.status["adaptive_recipe_probabilities"] == pytest.approx({"new": 1 / 3, "wide": 2 / 3, "revisit": 0})
    ids = [f"mol-0000-{n:010d}" for n in range(60)]
    for probabilities in (run.status["adaptive_recipe_probabilities"], None):  # as in a preview, without a status
        built = adaptive_builder_task.func(moleculeids=ids, builder_config=config,
                                           adaptive_recipe_probabilities=probabilities)
        assert len(built) == 60 and {m.get_metadata()["adaptive_recipe"] for m in built} == {"new", "wide"}
    run.store(run.select(sampled(slab("found"))))
    run.promote()
    recipes.update(run.status, config, run.frames)
    assert run.status["adaptive_recipe_probabilities"] == pytest.approx({"new": 1 / 6, "wide": 1 / 3, "revisit": 1 / 2})
    built = adaptive_builder_task.func(moleculeids=ids, builder_config=config, current_model_id=1,
                                       adaptive_recipe_probabilities=run.status["adaptive_recipe_probabilities"],
                                       status_path=run.master["status_path"])
    revisited = [m for m in built if m.get_metadata()["adaptive_recipe"] == "revisit"]
    assert len(built) == 60 and 15 < len(revisited) < 45
    assert {m.get_metadata()["revisit_source"] for m in revisited} == {"found"}
    # Once its newest rounds hold no sampled frame, the recipe waits again.
    run.store([slab("built")])
    run.promote()
    recipes.update(run.status, config, run.frames)
    assert run.frames.count(run.status, 2) == 1 and run.status["adaptive_recipe_probabilities"]["revisit"] == 0


def test_revisit_builder_contract_builds_the_requested_ids(tmp_path):
    run = Run(tmp_path)
    run.store(run.select(sampled(slab("found"))))
    run.promote()
    check_builder_task(revisit_builder_task, builder_config={"shake": 0.02}, count=4, current_model_id=1,
                       status_path=run.master["status_path"])


def coordinator_run(tmp_path, monkeypatch, built, stop_after, config=CONFIG):
    tasks = dict(restart_tasks(tmp_path, []), builder=adaptive_builder_task, sampler=recording_sampler(built),
                 ml=recording_ml_task, ml_config={"n_models": 2})
    return run_alf_driver(
        tmp_path, monkeypatch, **tasks, builder_config=config, sampler_config={"min_time": 0.1}, bootstrap_set=2,
        parallel_samplers=4, target_queued_QM=4, maximum_builder_structures=2,
        retraining={"after": 4, "counts": "labels"}, gpus_per_node=0, poll_interval=0.1,
        stop_when=lambda status: status["current_model_id"] >= stop_after)


def recording_sampler(built):
    @alf_task("sampler", declares=("revisit_frames",))
    def sampler(molecule_object, sampler_config, current_model_id):
        metadata = molecule_object.get_metadata()
        length = molecule_object.get_atoms().get_distance(0, 1)
        built.append((current_model_id, metadata["adaptive_recipe"], metadata.get("revisit_source"),
                      metadata.get("revisit_depth", 0), round(length, 3), "Es" in metadata))
        return moving_sampler_task.func(molecule_object, sampler_config)

    return sampler


@pytest.mark.base_only
@pytest.mark.integration
@pytest.mark.slow
def test_revisit_builder_starts_trajectories_from_labeled_frames_after_the_first_model(tmp_path, monkeypatch):
    from alframework.builders import revisit_builder

    built, offers = [], {}

    def recorded_offer(status_path, model, rounds):
        frames = published_frames(status_path, model, rounds)
        offers[model] = {frame["id"] for frame in frames}
        return frames

    monkeypatch.setattr(revisit_builder, "published_frames", recorded_offer)
    first = coordinator_run(tmp_path, monkeypatch, built, 3)
    assert first.status["lifetime_failed_builder_tasks"] == first.status["lifetime_failed_sampler_tasks"] == 0
    # The bootstrap and the first model have nothing to revisit.
    assert {recipe for model, recipe, *_ in built if model == 0} == {"new"}
    revisited = [entry for entry in built if entry[1] == "revisit"]
    assert revisited and all(model >= 1 for model, *_ in revisited)
    # recent_rounds is 1: a model offers the newest shard that it trained on, model N shard N.
    assert offers and min(offers) >= 1
    for model, sources in offers.items():
        assert sources and sources <= set(stored_ids(tmp_path / f"h5/data-{model:04d}.h5"))
    for model, _, source, depth, length, stale in revisited:
        assert source in offers[model]
        assert length == pytest.approx(1.2 + 0.1 * depth, abs=1e-3) and depth >= 1 and not stale
    # A restart offers the same frames, and goes on from them.
    directory = tmp_path / "status.json.revisit_frames"
    model = json.loads((tmp_path / "status.json").read_text())["current_model_id"]
    published = json.loads((directory / f"model-{model:04d}.json").read_text())["frames"]
    assert published and first.status["adaptive_recipe_counts"]["revisit"][1] > 0
    again = []
    coordinator_run(tmp_path, monkeypatch, again, model + 1)
    sources = {source for number, recipe, source, *_ in again if recipe == "revisit" and number == model}
    assert sources and sources <= {frame["id"] for frame in published}


@pytest.mark.base_only
@pytest.mark.integration
@pytest.mark.slow
def test_a_run_without_a_revisit_recipe_keeps_no_frames(tmp_path, monkeypatch):
    built = []
    coordinator_run(tmp_path, monkeypatch, built, 1, config={"recipes": {"new": CONFIG["recipes"]["new"]}})
    assert built and not list(tmp_path.glob("*revisit_frames*"))

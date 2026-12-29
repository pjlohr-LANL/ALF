"""Adaptive builder choices: arms of one builder, drawn more often the more labels their structures yield.

The builder side draws each ID's arm, or its level of every factor, and builds it through the wrapped builder; the
coordinator side counts trials and labels and turns them into probabilities. The full loop runs through the real
coordinator with a sampler that sends only stretched dimers to QM.
"""

import pytest
from ase import Atoms
from parsl import python_app

from alframework.builders.adaptive_builder import (LevelDraw, adaptive_builder_task, base_probabilities,
                                                   current_probabilities, draw_arm, exclusion_settings,
                                                   factor_settings, validate_adaptive_builder_config)
from alframework.testing import check_builder_task
from alframework.tools.builder_arms import BuilderArms, arm_probabilities
from alframework.tools.molecules import MoleculesObject
from alframework.tools.parsl_tasks import ParslTaskQueue
from tests.helpers.driver import fixed_label, restart_tasks, run_alf_driver, stored_ids
from tests.helpers.fakes import FakeTask

CONFIG = {"builder": "tests.helpers.fakes.dimer_builder_task", "base": {"bond": 1.2},
          "arms": {"stretched": {"settings": {"bond": 2.0}}, "relaxed": {"weight": 3.0}},
          "adaptation": {"exploration": 0.2, "memory": 0.5, "seed": 4}}


def build(ids, probabilities=None, config=CONFIG):
    return adaptive_builder_task.func(moleculeids=ids, builder_config=config, builder_arm_probabilities=probabilities)


def test_adaptive_builder_task_builds_each_id_with_the_arm_it_draws():
    ids = [f"mol-0001-{n:010d}" for n in range(40)]
    probabilities = {"stretched": 0.5, "relaxed": 0.5}
    built = {m.get_moleculeid(): m for m in build(ids, probabilities)}
    assert set(built) == set(ids)
    for moleculeid, molecule in built.items():
        arm = molecule.get_metadata()["builder_arm"]
        assert arm == draw_arm(moleculeid, probabilities, seed=4)
        assert molecule.get_metadata()["builder_arm_probability"] == 0.5
        assert molecule.get_atoms().get_distance(0, 1) == pytest.approx(2.0 if arm == "stretched" else 1.2)
    # An ID builds the same arm whatever task it is in.
    single = adaptive_builder_task.func(moleculeid=ids[7], builder_config=CONFIG,
                                        builder_arm_probabilities=probabilities)
    assert single.get_metadata()["builder_arm"] == built[ids[7]].get_metadata()["builder_arm"]
    assert {m.get_metadata()["builder_arm"] for m in built.values()} == {"stretched", "relaxed"}


def test_adaptive_builder_task_draws_arms_at_their_probabilities():
    probabilities = {"a": 0.7, "b": 0.2, "c": 0.1}
    draws = [draw_arm(f"mol-0000-{n:010d}", probabilities) for n in range(4000)]
    for name, probability in probabilities.items():
        assert draws.count(name) / len(draws) == pytest.approx(probability, abs=0.03)


def test_adaptive_builder_task_uses_the_weights_until_the_coordinator_has_probabilities():
    ids = [f"mol-boot-{n:010d}" for n in range(400)]
    for probabilities in (None, {"stretched": 1.0}):  # none yet, or from before an edit added an arm
        arms = [m.get_metadata()["builder_arm"] for m in build(ids, probabilities)]
        assert arms.count("relaxed") / len(arms) == pytest.approx(0.75, abs=0.06)
    assert base_probabilities({"a": {"weight": 1.0}, "b": {"weight": 3.0}}) == {"a": 0.25, "b": 0.75}


def test_adaptive_builder_task_calls_a_batch_builder_once_per_arm(monkeypatch):
    from tests.helpers import fakes

    calls = []
    original = fakes.dimer_batch_builder

    def counting(moleculeids, builder_config, bond):
        calls.append((tuple(moleculeids), bond))
        return original(moleculeids, builder_config, bond)

    monkeypatch.setattr(fakes, "dimer_batch_builder", counting)
    config = dict(CONFIG, builder="tests.helpers.fakes.dimer_batch_builder")
    built = build([f"mol-0000-{n:010d}" for n in range(12)], {"stretched": 0.5, "relaxed": 0.5}, config)
    assert len(built) == 12 and sorted(bond for _, bond in calls) == [1.2, 2.0]


def fail_stretched_builds(monkeypatch):
    """Make the wrapped builder stand-ins raise for the ``stretched`` arm's bond length."""
    from tests.helpers import fakes

    batch = fakes.dimer_batch_builder

    def dimer(moleculeid, bond, element="H"):
        return dimers([moleculeid], {}, bond)[0]

    def dimers(moleculeids, builder_config, bond):
        if bond > 1.5:
            raise RuntimeError("no room for a stretched dimer")
        return batch(moleculeids, builder_config, bond)

    monkeypatch.setattr(fakes, "dimer_builder_task", dimer)
    monkeypatch.setattr(fakes, "dimer_batch_builder", dimers)


@pytest.mark.parametrize("builder", ["dimer_builder_task", "dimer_batch_builder"])
def test_adaptive_builder_task_keeps_what_the_other_arms_built_when_one_fails(monkeypatch, builder):
    fail_stretched_builds(monkeypatch)
    config = dict(CONFIG, builder=f"tests.helpers.fakes.{builder}")
    probabilities = {"stretched": 0.5, "relaxed": 0.5}
    ids = [f"mol-0000-{n:010d}" for n in range(12)]
    arms = {identifier: draw_arm(identifier, probabilities, seed=4) for identifier in ids}
    kept = [identifier for identifier in ids if arms[identifier] == "relaxed"]
    assert 0 < len(kept) < len(ids)
    assert [m.get_moleculeid() for m in build(ids, probabilities, config)] == kept
    # With nothing built, the task fails with the wrapped builder's own error.
    failure = build([identifier for identifier in ids if identifier not in kept], probabilities, config)
    with pytest.raises(RuntimeError, match="no room for a stretched dimer"):
        failure.reraise()


def test_adaptive_builder_task_resolves_directory_settings_against_the_master_directory():
    config = {"builder": "tests.helpers.fakes.library_dimer_builder_task", "base": {"library_dir": "fragments/"},
              "arms": {"shared": {}, "own": {"settings": {"library_path": "own_fragments/set.xyz"}}},
              "adaptation": {"seed": 1}}
    own = {**config, "base": {}, "arms": {"own": config["arms"]["own"]}}
    validate_adaptive_builder_config(own)
    assert check_builder_task(adaptive_builder_task, builder_config=own)[0].get_metadata()["library_dir"].endswith(
        "own_fragments/")
    built = adaptive_builder_task.func(moleculeids=[f"mol-0000-{n:010d}" for n in range(20)], builder_config=config,
                                       master_directory="/run/")
    directories = {m.get_metadata()["builder_arm"]: m.get_metadata()["library_dir"] for m in built}
    assert directories == {"shared": "/run/fragments/", "own": "/run/own_fragments/"}
    # An absolute directory is left alone.
    absolute = dict(config, base={"library_dir": "/data/fragments/"}, arms={"shared": {}})
    assert adaptive_builder_task.func(moleculeid="mol-0000-0000000001", builder_config=absolute,
                                      master_directory="/run/").get_metadata()["library_dir"] == "/data/fragments/"


@pytest.mark.parametrize("change,reason", [
    ({"arms": {}}, "dictionary of named arms"),
    ({"arms": {"a": {"weight": 0}}}, "positive number"),
    ({"arms": {"a": {"settings": [1]}}}, "settings must be a dictionary"),
    ({"arms": {"a": {"rate": 1}}}, "takes"),
    ({"adaptation": {"exploration": 0}}, "exploration"),
    ({"adaptation": {"memory": 2}}, "memory"),
    ({"adaptation": {"seed": -1}}, "seed"),
    ({"extra": 1}, "Unknown adaptive builder settings"),
    ({"base": {}}, "needs \\['bond'\\]"),
    ({"builder": "alframework.builders.adaptive_builder.adaptive_builder_task"}, "another adaptive builder"),
    ({"builder": None}, "import path"),
], ids=["no_arms", "weight", "settings", "arm_key", "exploration", "memory", "seed", "unknown", "unresolved",
        "nested", "no_builder"])
def test_adaptive_builder_task_refuses_configurations_it_cannot_run(change, reason):
    with pytest.raises(ValueError, match=reason):
        validate_adaptive_builder_config(dict(CONFIG, **change))


def result(arm, outcome="completed", atoms=True):
    molecule = MoleculesObject(Atoms("H2", positions=[[0, 0, 0], [0, 0, 1.0]]), f"mol-{arm}")
    molecule.update_metadata({"builder_arm": arm, "trajectory_outcome": outcome})
    if not atoms:
        molecule.update_atoms(None)
    return molecule


def test_builder_arms_draw_arms_that_yield_labels_more_often():
    status = {}
    arms = BuilderArms.for_run(adaptive_builder_task, CONFIG, status)
    assert status["builder_arm_probabilities"] == pytest.approx({"stretched": 0.25, "relaxed": 0.75})
    stretched = [result("stretched", "eligible") for _ in range(6)]
    relaxed = [result("relaxed", atoms=False) for _ in range(8)] + [result("relaxed", "rejected", atoms=False)]
    failed = [result("relaxed", "failed", atoms=False), result("other"), MoleculesObject(Atoms("H"), "plain")]
    arms.observe(stretched + relaxed + failed, stretched)
    arms.update(status, CONFIG)
    assert status["builder_arm_counts"] == {"stretched": [6.0, 6.0], "relaxed": [0.0, 10.0]}
    probabilities = status["builder_arm_probabilities"]
    assert probabilities["stretched"] > 0.25 and sum(probabilities.values()) == pytest.approx(1.0)
    # However few labels an arm yields, it keeps its share of the exploration.
    assert arm_probabilities({"a": {"weight": 1.0}, "b": {"weight": 1.0}}, {"a": [1e6, 1e6], "b": [0, 1e6]},
                             0.2)["b"] == pytest.approx(0.1, abs=1e-6)
    assert "stretched" in arms.describe() and "relaxed" in arms.describe()


def test_builder_arms_discount_older_models_and_carry_on_after_a_restart():
    status = {}
    arms = BuilderArms.for_run(adaptive_builder_task, CONFIG, status)
    arms.observe([result("stretched", "eligible")] * 4, [result("stretched", "eligible")] * 2)
    arms.new_generation()
    arms.update(status, CONFIG)
    assert status["builder_arm_counts"]["stretched"] == [1.0, 2.0]
    restored = BuilderArms.for_run(adaptive_builder_task, CONFIG, dict(status))
    assert restored.counts == arms.counts and restored.probabilities == pytest.approx(arms.probabilities)
    # An edit that adds an arm starts it with no counts; one that removes an arm drops it.
    edited = dict(CONFIG, arms={"stretched": {"settings": {"bond": 2.0}}, "wide": {"settings": {"bond": 3.0}}})
    restored.update(status, edited)
    assert status["builder_arm_counts"] == {"stretched": [1.0, 2.0], "wide": [0.0, 0.0]}


def finished_queue(task, inputs=()):
    """A queue whose one ``task`` has been harvested."""
    queue = ParslTaskQueue()
    queue.add_task(task, inputs=inputs)
    queue.get_task_results()
    return queue


def failed_task(expired):
    from parsl.executors.high_throughput.errors import ManagerLost

    return FakeTask("failed", exception=ManagerLost(b"expired", "worker") if expired else RuntimeError("diverged"))


@pytest.mark.parametrize("expired", [False, True], ids=["own_error", "lost_worker"])
def test_builder_arms_count_a_lost_sampler_task_as_trials_unless_its_worker_ended(expired):
    arms = BuilderArms.for_run(adaptive_builder_task, CONFIG, {})
    members = [result("stretched"), result("relaxed"), result("stretched")]
    arms.observe([], [], failed=finished_queue(failed_task(expired), members).failed_inputs_by_cause()[0])
    assert arms.counts == ({"stretched": [0, 0], "relaxed": [0, 0]} if expired
                           else {"stretched": [0, 2], "relaxed": [0, 1]})


def test_builder_arms_count_a_cohorts_lost_members_when_it_closes():
    arms = BuilderArms.for_run(adaptive_builder_task, CONFIG, {})
    member = result("stretched")
    member.update_metadata({"cohort_id": "first"})
    arms.observe([], [], {"open": [{"cohort_id": "first"}]}, failed=[member])
    assert arms.counts["stretched"] == [0, 0]
    arms.observe([], [], {"open": []})
    assert arms.counts["stretched"] == [0, 1]


@pytest.mark.parametrize("fate,counted,unbuilt", [("partly_built", True, 2), ("own_error", True, 0),
                                                 ("lost_worker", False, 0)])
def test_builder_arms_count_structures_that_were_not_built_as_trials(fate, counted, unbuilt, capsys):
    status = {}
    arms = BuilderArms.for_run(adaptive_builder_task, CONFIG, status)
    ids = [f"mol-0000-{n:010d}" for n in range(8)]
    # The draws this task makes, not those of the probabilities in force when it is harvested.
    drawn = [draw_arm(identifier, status["builder_arm_probabilities"], seed=4) for identifier in ids]
    built = build(ids[2:], status["builder_arm_probabilities"])
    task = FakeTask("exec_done", built) if fate == "partly_built" else failed_task(fate == "lost_worker")
    missing = drawn[:2] if fate == "partly_built" else drawn
    arms.submitted(task, ids, CONFIG)
    arms.observe([result("stretched", "eligible")] * 20, [result("stretched", "eligible")] * 20)
    arms.update(status, CONFIG)
    before = arms.counts
    assert arms.finish_builds(finished_queue(task), [built] if fate == "partly_built" else []) == unbuilt
    added = {arm: arms.counts[arm][1] - before[arm][1] for arm in before}
    assert added == {arm: missing.count(arm) if counted else 0 for arm in before}
    assert {arm: pair[0] for arm, pair in arms.counts.items()} == {arm: pair[0] for arm, pair in before.items()}
    # A failed task is already logged; one that returned the rest is reported once for each arm.
    assert capsys.readouterr().out.count("built nothing for") == (len(set(missing)) if fate == "partly_built" else 0)


def test_builder_arms_wait_for_builder_tasks_that_are_still_running():
    arms = BuilderArms.for_run(adaptive_builder_task, CONFIG, {})
    queue, task = ParslTaskQueue(), FakeTask("running", done=False)
    queue.add_task(task)
    arms.submitted(task, ["mol-0000-0000000001"], CONFIG)
    assert arms.finish_builds(queue, []) == 0 and sum(pair[1] for pair in arms.counts.values()) == 0


def test_builder_arms_are_only_for_builders_that_declare_them():
    from alframework.builders.external_geometry_builder import external_geometry_builder_task

    assert BuilderArms.for_run(external_geometry_builder_task, {}, {}) is None
    with pytest.raises(ValueError, match=r"data_by_reference\.sampler_frames"):
        BuilderArms.for_run(adaptive_builder_task, CONFIG, {},
                            {"data_by_reference": {"directory": "spool", "sampler_frames": True}})


FACTORS = {"builder": "tests.helpers.fakes.dimer_builder_task", "base": {"bond": 1.2},
           "factors": {"bond": {"stretched": {"settings": {"bond": 2.0}}, "relaxed": {}},
                       "element": {"H": {}, "He": {"settings": {"element": "He"}},
                                   "Li": {"settings": {"element": "Li"}}}},
           "adaptation": {"seed": 3}}
EXCLUDE = [{"bond": "stretched", "element": ["He", "Li"]}]


def factors_of(config):
    return factor_settings(config), exclusion_settings(config, factor_settings(config))


def test_adaptive_builder_task_draws_each_factor_at_its_probabilities():
    probabilities = {"bond": {"stretched": 0.3, "relaxed": 0.7}, "element": {"H": 0.5, "He": 0.3, "Li": 0.2}}
    draw = LevelDraw(probabilities, seed=3)
    draws = [draw(f"mol-0000-{n:010d}")[0] for n in range(4000)]
    for factor, levels in probabilities.items():
        for level, probability in levels.items():
            assert sum(d[factor] == level for d in draws) / len(draws) == pytest.approx(probability, abs=0.03)
    # Factors draw independently.
    together = sum(d == {"bond": "stretched", "element": "He"} for d in draws) / len(draws)
    assert together == pytest.approx(0.09, abs=0.02)
    ids = [f"mol-0001-{n:010d}" for n in range(60)]
    built = adaptive_builder_task.func(moleculeids=ids, builder_config=FACTORS, builder_arm_probabilities=probabilities)
    assert sorted(m.get_moleculeid() for m in built) == ids
    for molecule in built:
        metadata = molecule.get_metadata()
        drawn, probability = draw(molecule.get_moleculeid())
        assert metadata["builder_arm"] == drawn
        assert metadata["builder_arm_probability"] == pytest.approx(
            probabilities["bond"][drawn["bond"]] * probabilities["element"][drawn["element"]])
        atoms = molecule.get_atoms()
        assert atoms.get_distance(0, 1) == pytest.approx(2.0 if drawn["bond"] == "stretched" else 1.2)
        assert set(atoms.get_chemical_symbols()) == {drawn["element"]}
    # An ID builds the same levels whatever task it is in.
    single = adaptive_builder_task.func(moleculeid=ids[5], builder_config=FACTORS,
                                        builder_arm_probabilities=probabilities)
    assert single.get_metadata()["builder_arm"] == draw(ids[5])[0]


def test_adaptive_builder_task_never_builds_an_excluded_combination():
    config = dict(FACTORS, exclude=EXCLUDE)
    built = adaptive_builder_task.func(moleculeids=[f"mol-0002-{n:010d}" for n in range(400)], builder_config=config)
    combinations = [tuple(sorted(m.get_metadata()["builder_arm"].values())) for m in built]
    allowed = {("H", "relaxed"), ("He", "relaxed"), ("Li", "relaxed"), ("H", "stretched")}
    assert set(combinations) == allowed
    for combination in allowed:  # equal weights: the four allowed combinations are equally likely
        assert combinations.count(combination) / len(built) == pytest.approx(0.25, abs=0.06)
    assert [m.get_metadata()["builder_arm_probability"] for m in built] == pytest.approx([0.25] * len(built))
    # With the coordinator's probabilities, the allowed combinations share them in proportion.
    probabilities = {"bond": {"stretched": 0.8, "relaxed": 0.2}, "element": {"H": 0.5, "He": 0.25, "Li": 0.25}}
    draw = LevelDraw(probabilities, factors_of(config)[1], seed=3)
    assert sum(draw.shares) == pytest.approx(1.0)
    expected = {("relaxed", "H"): 1 / 6, ("relaxed", "He"): 1 / 12, ("relaxed", "Li"): 1 / 12,
                ("stretched", "H"): 2 / 3}
    draws = [draw(f"mol-0003-{n:010d}") for n in range(4000)]
    for (bond, element), share in expected.items():
        hits = [p for d, p in draws if d == {"bond": bond, "element": element}]
        assert len(hits) / len(draws) == pytest.approx(share, abs=0.03)
        assert hits[0] == pytest.approx(share)


def test_adaptive_builder_task_calls_a_batch_builder_once_per_combination(monkeypatch):
    from tests.helpers import fakes

    calls = []
    original = fakes.dimer_batch_builder

    def counting(moleculeids, builder_config, bond):
        calls.append((tuple(moleculeids), bond, builder_config.get("element", "H")))
        return original(moleculeids, builder_config, bond)

    monkeypatch.setattr(fakes, "dimer_batch_builder", counting)
    config = dict(FACTORS, builder="tests.helpers.fakes.dimer_batch_builder")
    built = adaptive_builder_task.func(moleculeids=[f"mol-0004-{n:010d}" for n in range(60)], builder_config=config)
    drawn = {tuple(sorted(m.get_metadata()["builder_arm"].items())) for m in built}
    assert len(built) == 60 and len(calls) == len(drawn) == 6
    assert {(bond, element) for _, bond, element in calls} == {(b, e) for b in (1.2, 2.0) for e in ("H", "He", "Li")}


def many_levels(count):
    return {f"level{n}": {} for n in range(count)}


@pytest.mark.parametrize("change,reason", [
    ({"arms": {"a": {}}}, "exactly one of"),
    ({"factors": None}, "dictionary of named factors"),
    ({"factors": {"bond": {}}}, "factor 'bond' needs a dictionary of named levels"),
    ({"factors": {**FACTORS["factors"], "size": {"big": {"settings": {"bond": 3.0}}}}}, "both set \\['bond'\\]"),
    ({"exclude": [{"bond": "stretched"}]}, "two or more factors"),
    ({"exclude": [{"bond": "stretched", "color": "red"}]}, "unknown factor 'color'"),
    ({"exclude": [{"bond": "stretched", "element": "Ne"}]}, "has levels"),
    ({"exclude": {"bond": "stretched"}}, "must be a list"),
    ({"exclude": [{"bond": ["stretched", "relaxed"], "element": ["H", "He", "Li"]}]}, "leaves no combination"),
    ({"factors": {"a": many_levels(400), "b": many_levels(400)}, "exclude": [{"a": "level0", "b": "level0"}]},
     "span 160000 combinations"),
    ({"base": {}}, "levels bond=relaxed, element=H: .* needs \\['bond'\\]"),
], ids=["arms_and_factors", "factors_type", "empty_factor", "shared_key", "one_factor_exclusion", "unknown_factor",
        "unknown_level", "exclude_type", "everything_excluded", "too_many_combinations", "unresolved"])
def test_adaptive_builder_task_refuses_factors_it_cannot_run(change, reason):
    with pytest.raises(ValueError, match=reason):
        validate_adaptive_builder_config(dict(FACTORS, **change))


def test_adaptive_builder_task_accepts_a_setting_every_level_of_a_factor_gives():
    bond = {"stretched": {"settings": {"bond": 2.0}}, "relaxed": {"settings": {"bond": 1.2}}}
    factors = {**FACTORS["factors"], "bond": bond}
    validate_adaptive_builder_config(dict(FACTORS, base={}, exclude=EXCLUDE, factors=factors))
    with pytest.raises(ValueError, match='"exclude" goes with "factors"'):
        validate_adaptive_builder_config(dict(CONFIG, exclude=EXCLUDE))
    with pytest.raises(ValueError, match="exactly one of"):
        validate_adaptive_builder_config({key: value for key, value in CONFIG.items() if key != "arms"})


def test_adaptive_builder_task_runs_the_wrapped_builders_check_on_every_allowed_combination():
    config = dict(FACTORS, builder="tests.helpers.fakes.checked_dimer_builder_task")
    with pytest.raises(ValueError, match="stretched Li"):
        validate_adaptive_builder_config(config)
    validate_adaptive_builder_config(dict(config, exclude=[{"bond": "stretched", "element": "Li"}]))


def sampled(levels, outcome="completed"):
    return result(levels, outcome, atoms=outcome == "eligible")


def test_builder_arms_credit_every_level_a_structure_was_built_from():
    status = {}
    arms = BuilderArms.for_run(adaptive_builder_task, FACTORS, status)
    assert status["builder_arm_probabilities"]["bond"] == pytest.approx({"stretched": 0.5, "relaxed": 0.5})
    assert status["builder_arm_probabilities"]["element"] == pytest.approx({"H": 1 / 3, "He": 1 / 3, "Li": 1 / 3})
    eligible = [sampled({"bond": "stretched", "element": "He"}, "eligible") for _ in range(4)]
    quiet = [sampled({"bond": "relaxed", "element": "H"}) for _ in range(6)]
    failed = [sampled({"bond": "relaxed", "element": "Li"}, "failed"), sampled("stretched")]
    arms.observe(eligible + quiet + failed, eligible)
    arms.update(status, FACTORS)
    assert status["builder_arm_counts"] == {"bond": {"stretched": [4.0, 4.0], "relaxed": [0.0, 7.0]},
                                            "element": {"H": [0.0, 6.0], "He": [4.0, 4.0], "Li": [0.0, 1.0]}}
    probabilities = status["builder_arm_probabilities"]
    for factor in ("bond", "element"):
        assert sum(probabilities[factor].values()) == pytest.approx(1.0)
    assert probabilities["bond"]["stretched"] > 0.5 and probabilities["element"]["He"] > 1 / 3
    assert probabilities["element"]["Li"] >= 0.2 / 3 - 1e-9
    # A structure from before an edit removed a factor still counts for the factors it shares.
    arms.observe([sampled({"bond": "stretched", "size": "big"})], [])
    assert arms.counts["bond"]["stretched"] == [4.0, 5.0]
    assert arms.describe().startswith("bond: relaxed ") and "; element: H " in arms.describe()


def test_builder_arms_carry_factors_through_models_restarts_and_edits():
    status = {}
    arms = BuilderArms.for_run(adaptive_builder_task, FACTORS, status)
    arms.observe([sampled({"bond": "stretched", "element": "H"}, "eligible")] * 4,
                 [sampled({"bond": "stretched", "element": "H"}, "eligible")] * 2)
    arms.new_generation()
    arms.update(status, FACTORS)
    assert status["builder_arm_counts"]["bond"]["stretched"] == [1.0, 2.0]
    restored = BuilderArms.for_run(adaptive_builder_task, FACTORS, dict(status))
    assert restored.counts == arms.counts
    for factor, levels in arms.probabilities.items():
        assert restored.probabilities[factor] == pytest.approx(levels)
    # An edit that adds a factor or a level starts it with no counts; one that removes them drops them.
    edited = dict(FACTORS, factors={"bond": FACTORS["factors"]["bond"], "spin": {"low": {}, "high": {}}})
    restored.update(status, edited)
    assert status["builder_arm_counts"] == {"bond": {"stretched": [1.0, 2.0], "relaxed": [0.0, 0.0]},
                                            "spin": {"low": [0.0, 0.0], "high": [0.0, 0.0]}}
    # Switching between arms and factors starts afresh, either way.
    assert BuilderArms.for_run(adaptive_builder_task, CONFIG, dict(status)).counts == {
        "stretched": [0.0, 0.0], "relaxed": [0.0, 0.0]}
    arm_status = {}
    BuilderArms.for_run(adaptive_builder_task, CONFIG, arm_status).observe([result("stretched")], [])
    assert all(pair == [0.0, 0.0] for levels in BuilderArms.for_run(
        adaptive_builder_task, FACTORS, dict(arm_status)).counts.values() for pair in levels.values())
    # The task keeps a factor's probabilities when they cover its levels, and uses the weights otherwise.
    current = current_probabilities(factor_settings(FACTORS), {"bond": {"stretched": 0.9, "relaxed": 0.1},
                                                               "element": {"H": 1.0}})
    assert current["bond"] == {"stretched": 0.9, "relaxed": 0.1}
    assert current["element"] == pytest.approx({"H": 1 / 3, "He": 1 / 3, "Li": 1 / 3})


@pytest.mark.integration
@pytest.mark.slow
@pytest.mark.parametrize("factored", [False, True], ids=["arms", "factors"])
def test_adaptive_builder_steers_a_run_toward_settings_that_yield_labels(tmp_path, monkeypatch, factored):
    labeled = []

    @python_app(executors=["alf_sampler_executor"])
    def sampler(molecule_object):
        if molecule_object.get_atoms().get_distance(0, 1) < 1.5:
            molecule_object.update_atoms(None)
        return molecule_object

    @python_app(executors=["alf_QM_executor"])
    def qm(molecule_object):
        labeled.append(molecule_object.get_metadata().get("builder_arm"))
        return fixed_label(molecule_object)

    config = dict(CONFIG, arms={"stretched": {"settings": {"bond": 2.0}}, "relaxed": {}})
    if factored:
        config["factors"] = {"bond": config.pop("arms"), "element": {"H": {}, "He": {"settings": {"element": "He"}}}}
        config["exclude"] = [{"bond": "stretched", "element": "He"}]
    tasks = dict(restart_tasks(tmp_path, []), builder=adaptive_builder_task, sampler=sampler, qm=qm)
    run = run_alf_driver(
        tmp_path, monkeypatch, **tasks, builder_config=config, bootstrap_set=2, parallel_samplers=4,
        target_queued_QM=4, maximum_builder_structures=2, retraining={"after": 8, "counts": "sampled"},
        gpus_per_node=0, poll_interval=0.1, stop_when=lambda status: status["current_model_id"] >= 4)
    counts, probabilities = run.status["builder_arm_counts"], run.status["builder_arm_probabilities"]
    assert run.status["lifetime_failed_sampler_tasks"] == 0
    if factored:
        # Each structure counts once in every factor.
        assert sum(pair[1] for pair in counts["bond"].values()) == pytest.approx(
            sum(pair[1] for pair in counts["element"].values()))
        assert {"bond": "stretched", "element": "H"} in labeled
        assert {"bond": "stretched", "element": "He"} not in labeled
        counts, probabilities = counts["bond"], probabilities["bond"]
    else:
        assert counts["stretched"][1] > counts["relaxed"][1], "later builds should favor the arm that yields labels"
        assert set(labeled) <= {"stretched", "relaxed"} and "stretched" in labeled
    assert counts["relaxed"][0] == 0 and counts["stretched"][0] > 0
    assert probabilities["stretched"] > 0.6 and probabilities["relaxed"] >= 0.1 - 1e-9


@pytest.mark.integration
@pytest.mark.slow
@pytest.mark.parametrize("stage", ["builder", "single_sampler", "batched_sampler"])
def test_adaptive_builder_steers_a_run_away_from_an_arm_that_fails(tmp_path, monkeypatch, stage):
    """The working arm sends one structure in three to QM, so an arm whose failures went uncounted would look better."""
    if stage == "builder":
        fail_stretched_builds(monkeypatch)
    sampled = []

    def sample(molecule_object):
        if molecule_object.get_atoms().get_distance(0, 1) > 1.5:
            raise RuntimeError("the trajectory diverged")
        sampled.append(molecule_object.get_moleculeid())
        if len(sampled) % 3:
            molecule_object.update_atoms(None)
        return molecule_object

    @python_app(executors=["alf_sampler_executor"])
    def single_sampler(molecule_object):
        return sample(molecule_object)

    @python_app(executors=["alf_sampler_executor"])
    def batched_sampler(molecule_objects):
        return [sample(molecule) for molecule in molecule_objects]

    @python_app(executors=["alf_QM_executor"])
    def qm(molecule_object):
        return fixed_label(molecule_object)

    config = dict(CONFIG, arms={"stretched": {"settings": {"bond": 2.0}}, "relaxed": {}},
                  adaptation={"exploration": 0.2, "memory": 1.0})
    tasks = dict(restart_tasks(tmp_path, []), builder=adaptive_builder_task, qm=qm,
                 sampler=batched_sampler if stage == "batched_sampler" else single_sampler)
    run = run_alf_driver(
        tmp_path, monkeypatch, **tasks, builder_config=config, bootstrap_set=2, parallel_samplers=4,
        sampler_config={"Escut": 1.0, "Fscut": 1.0}, target_queued_QM=4, maximum_builder_structures=2,
        retraining={"after": 4, "counts": "labels"},
        gpus_per_node=0, poll_interval=0.1, stop_when=lambda status: status["current_model_id"] >= 3)
    counts, probabilities = run.status["builder_arm_counts"], run.status["builder_arm_probabilities"]
    assert counts["stretched"][0] == 0 and counts["stretched"][1] > 0 and counts["relaxed"][0] > 0
    assert probabilities["stretched"] < 0.5 < probabilities["relaxed"]


@pytest.mark.integration
@pytest.mark.slow
def test_adaptive_builder_replaces_bootstrap_seeds_one_arm_fails_to_build(tmp_path, monkeypatch):
    """Only the failed seeds use spares, and the bootstrap leaves the arms at their configured weights."""
    fail_stretched_builds(monkeypatch)
    config = dict(CONFIG, arms={"stretched": {"settings": {"bond": 2.0}}, "relaxed": {}})
    arms = [draw_arm(f"mol-boot-{n:010d}", {"stretched": 0.5, "relaxed": 0.5}, seed=4) for n in range(40)]
    needed = next(n for n in range(41) if arms[:n].count("relaxed") == 6)  # seeds that give six structures
    failures = arms[:needed].count("stretched")
    # Some builder task draws both arms.
    assert any(set(arms[n:n + 3]) == {"stretched", "relaxed"} for n in range(0, needed, 3))
    tasks = dict(restart_tasks(tmp_path, []), builder=adaptive_builder_task)
    run = run_alf_driver(
        tmp_path, monkeypatch, **tasks, builder_config=config, bootstrap_set=6, finite_bootstrap=True,
        bootstrap_spares=failures, parallel_samplers=3, target_queued_QM=20, maximum_builder_structures=3,
        retraining={"after": 1000, "counts": "labels"}, gpus_per_node=0, poll_interval=0.1,
        stop_when=lambda status: status["current_model_id"] >= 0)
    assert sorted(stored_ids(tmp_path / "h5")) == [f"mol-boot-{n:010d}" for n in range(needed) if arms[n] == "relaxed"]
    assert run.status["builder_arm_counts"] == {"stretched": [0, 0], "relaxed": [0, 0]}


def test_builder_contract_preserves_requested_ids_in_order_across_draws():
    built = check_builder_task(adaptive_builder_task, builder_config=CONFIG, count=12)
    assert [item.get_moleculeid() for item in built] == [f"mol-0000-{i:010d}" for i in range(12)]


def test_adaptive_builder_rejects_unusable_inputs_in_preflight():
    with pytest.raises(ValueError, match="sampler_frames"):
        validate_adaptive_builder_config(CONFIG, {"data_by_reference": {"sampler_frames": True, "directory": "spool"}})
    with pytest.raises(ValueError, match="adaptation"):
        validate_adaptive_builder_config(dict(CONFIG, adaptation=[]))
    with pytest.raises(ValueError, match="builder"):
        validate_adaptive_builder_config(dict(CONFIG, builder="numpy.pi"))


def test_adaptive_builder_credits_new_generations_once_and_skips_a_failed_training():
    status = {"current_model_id": 2}
    arms = BuilderArms.for_run(adaptive_builder_task, CONFIG, status)
    selected = [result("stretched")] * 4
    arms.observe(selected, selected)
    arms.update(status, CONFIG)
    assert arms.counts["stretched"] == [4, 4]
    status["current_model_id"] = 4
    arms.update(status, CONFIG)
    arms.update(status, CONFIG)
    assert arms.counts["stretched"] == [2, 2]
    assert BuilderArms.for_run(adaptive_builder_task, CONFIG, status).counts == arms.counts


def test_adaptive_builder_checks_required_settings_only_for_allowed_choices():
    config = dict(FACTORS, base={}, exclude=[{"bond": "relaxed", "element": ["H", "He", "Li"]}])
    validate_adaptive_builder_config(config)
    assert len(check_builder_task(adaptive_builder_task, builder_config=config, count=2)) == 2


def test_adaptive_builder_preserves_shuffled_replay_across_model_changes(tmp_path):
    import h5py

    with h5py.File(tmp_path / "pool.h5", "w") as handle:
        group = handle.create_group("dimer")
        group["coordinates"] = [[[0, 0, 0], [d, 0, 0]] for d in (0.8, 1.0, 1.2, 1.4)]
        group["species"] = [1, 1]
    config = dict(builder="alframework.builders.external_geometry_builder.external_geometry_builder_task",
                  base={"sources": ["pool.h5"], "selection_mode": "shuffled"}, arms={"same": {}})
    options = dict(builder_config=config, master_directory=str(tmp_path) + "/")
    initial = check_builder_task(adaptive_builder_task, **options)
    later = check_builder_task(adaptive_builder_task, earlier_molecule_ids=2, **options)
    assert sorted(item.get_metadata()["geometry_index"] for item in initial + later) == [0, 1, 2, 3]


def test_adaptive_builder_keeps_trials_and_selections_together_across_model_changes():
    status = {"current_model_id": 1}
    arms = BuilderArms.for_run(adaptive_builder_task, CONFIG, status)
    early, late = result("stretched"), result("relaxed", atoms=False)
    for sample in (early, late):
        sample.update_metadata({"cohort_id": "first"})
    arms.observe([early], [], {"open": [{"cohort_id": "first"}]})
    status["current_model_id"] = 2
    arms.update(status, CONFIG)
    assert arms.counts["stretched"] == [0, 0]
    arms.observe([late], [early], {"open": []})
    assert arms.counts == {"stretched": [1, 1], "relaxed": [0, 1]}
    arms.observe([], [], {"open": []})
    assert arms.counts["stretched"] == [1, 1]


def test_adaptive_builder_bounds_configuration_checks_on_the_allowed_combinations(monkeypatch):
    from tests.helpers import fakes

    def refuse(*args):
        pytest.fail("ALF started enumerating an oversized grid")

    monkeypatch.setattr(fakes.checked_dimer_builder_task.func, "validate_config", refuse)
    factors = {str(i): many_levels(2) for i in range(25)}
    config = dict(FACTORS, builder="tests.helpers.fakes.checked_dimer_builder_task", factors=factors)
    with pytest.raises(ValueError, match="33554432"):
        validate_adaptive_builder_config(config)
    # Without a wrapped validator, independent factors are checked without enumerating their product.
    validate_adaptive_builder_config(dict(FACTORS, factors=factors))

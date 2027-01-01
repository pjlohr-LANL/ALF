"""Uncertainty a model reports of its own, besides an ensemble's spread, chooses frames in both sampler families.

Local-environment novelty, scored against reference structures, is one such score; its tests come last.
"""
import pickle

import numpy as np
import pytest
from ase import Atoms

from alframework.ml_interfaces.ensemble_inference import ASEEnsembleEvaluator, ensemble_statistics, member_uncertainty
from alframework.samplers import acquisition
from alframework.samplers.acquisition import acquisition_settings, assess_frame, require_members, uses_spread
from alframework.samplers.ASE_ensemble_constructor import MLMD_calculator
from alframework.samplers.batched_mlmd import mlmd_trajectories_task
from alframework.samplers.mlmd_sampling import simple_mlmd_sampling_task
from alframework.samplers.udd_sampling import simple_udd_sampling_task
from alframework.tools.capabilities import validate_task_config
from alframework.tools.molecules import MoleculesObject
from alframework.tools.trajectory_summary import OWN_UNCERTAINTY_PREFIX, trajectory_row
from tests.helpers.engines import DEVICE, require_engine
from tests.helpers.fakes import PairSpringCalculator
from tests.helpers.molecules import SPRING_WATER

OWN = {"terms": {"stretch": {"uncertainty": "stretch_energy", "cutoff": 0.05}}, "eligibility": ["stretch"],
       "strategy": "largest"}


class SelfUncertainSpring(PairSpringCalculator):
    """One model that reports its own uncertainty: here its spring energy, which grows away from equilibrium."""

    def calculate(self, atoms=None, properties=("energy",), system_changes=()):
        super().calculate(atoms, properties, system_changes or ["positions"])
        self.results["alf_uncertainty"] = {"stretch_energy": float(self.results["energy"])}


@pytest.mark.parametrize("term, message", [
    ({"uncertainty": "x"}, 'must be {"uncertainty"'),
    ({"uncertainty": "", "cutoff": 1.0}, "must name what the model reports"),
    ({"uncertainty": "x", "cutoff": 0}, "positive number"),
    ({"uncertainty": "x", "cutoff": True}, "positive number"),
])
def test_a_term_of_your_own_must_name_an_uncertainty_and_a_cutoff(term, message):
    with pytest.raises(ValueError, match=message):
        acquisition.custom_terms({"acquisition": {"terms": {"mine": term}}})
    with pytest.raises(ValueError, match="built-in term"):
        acquisition.custom_terms({"acquisition": {"terms": {"energy": {"uncertainty": "x", "cutoff": 1.0}}}})


def test_a_run_of_only_its_own_terms_needs_no_spread_cutoffs():
    settings = acquisition_settings({"acquisition": OWN})
    assert settings["eligibility"] == ["stretch"] and settings["strategy"] == "largest"
    with pytest.raises(ValueError, match="requires Escut"):
        acquisition_settings({})  # the default energy and force terms still need them
    with pytest.raises(ValueError, match="Unknown acquisition eligibility terms \\['mine'\\]"):
        acquisition_settings({"acquisition": dict(OWN, eligibility=["mine"])})


@pytest.mark.parametrize("config, spread", [
    ({"Escut": 1.0, "Fscut": 1.0}, True),
    ({"acquisition": OWN}, False),
    ({"acquisition": dict(OWN, strategy="uncertainty"), "Escut": 1.0, "Fscut": 1.0}, True),
    ({"acquisition": dict(OWN, strategy="summed", weights={"stretch": 1.0})}, False),
    ({"acquisition": dict(OWN, strategy="summed", weights={"stretch": 1.0, "energy": 0.5}), "Escut": 1.0}, True),
], ids=["default", "own_terms", "own_eligibility_spread_ranking", "summed_own", "summed_with_energy"])
def test_uses_spread_says_whether_a_run_needs_two_members(config, spread):
    assert uses_spread(config) is spread
    one = [PairSpringCalculator(3.5)]
    if spread:
        with pytest.raises(ValueError, match=r"has one member, so no spread.*strategy to \"largest\""):
            require_members(one, config)
    else:
        require_members(one, config)
    require_members([PairSpringCalculator(3.5)] * 2, config)


@pytest.mark.parametrize("signal", ["Es", "Fs", "Fsmax", "Fsrms", "gap_std", "ensemble_hessian", "ensemble_hvp_rms",
                                    "ensemble_hessian_E1", "ensemble_hvp_rms_half_squared_dE12",
                                    "ensemble_hessian_dE0_10", "ensemble_hvp_rms_half_squared_dE1_12"])
def test_an_alias_for_a_spread_still_needs_an_ensemble(signal):
    terms = {**OWN["terms"], "alias": {"uncertainty": signal, "cutoff": 0.1}}
    own = dict(OWN, terms=terms)
    require_members([object()], {"acquisition": own})  # An unused term does not require extra members.
    for block in (dict(own, eligibility=["alias"]), dict(own, strategy="summed", weights={"alias": 1.0})):
        with pytest.raises(ValueError, match="one member"):
            require_members([object()], {"acquisition": block})
        require_members([object(), object()], {"acquisition": block})


@pytest.mark.parametrize("task, loader, signal", [
    (simple_mlmd_sampling_task, "ase_calculator", "ensemble_hessian_feature_distance"),
    (mlmd_trajectories_task, "batched_calculator", "ensemble_hvp_rms_calibrated"),
])
def test_a_custom_score_with_a_curvature_prefix_can_come_from_one_model(task, loader, signal):
    config = {loader: "worker_only.custom_loader", "acquisition": {
        "strategy": "largest", "terms": {"custom": {"uncertainty": signal, "cutoff": 0.5}},
        "eligibility": ["custom"]}}
    validate_task_config(task, config, {})
    require_members([object()], config)
    decision = assess_frame({signal: 0.75}, 2.0, 1.0, config, acquisition_settings(config))
    assert decision["outcome"] == "eligible"
    assert decision["ranking_score"] == pytest.approx(1.5)


def test_the_default_udd_bias_needs_an_ensemble_even_when_acquisition_uses_only_model_scores():
    config = {"acquisition": OWN, "MLMD_calculator_options": {"udd_bias_weight": -0.45}}
    with pytest.raises(ValueError, match="udd_bias_weight"):
        require_members([object()], config)
    require_members([object(), object()], config)
    config["MLMD_calculator_options"]["udd_bias_weight"] = 0
    require_members([object()], config)


def test_one_model_can_drive_udd_with_an_uncertainty_of_its_own():
    options = {"udd_bias_weight": -0.45, "udd_bias_signal": "ntk_energy"}
    require_members([object()], {"acquisition": OWN, "MLMD_calculator_options": options})
    options["udd_bias_signal"] = "E1_stdev"
    require_members([object()], {"acquisition": OWN, "MLMD_calculator_options": options})
    with pytest.raises(ValueError, match="two ensemble members"):
        require_members([object()], {**STATES, "acquisition": OWN, "MLMD_calculator_options": options})
    options["udd_bias_signal"] = "Es"
    with pytest.raises(ValueError, match="two ensemble members.*udd_bias_signal"):
        require_members([object()], {"acquisition": OWN, "MLMD_calculator_options": options})


NTK_LOADER = "alframework.ml_interfaces.hippynn.ntk_basis.load_hippynn_ground_state_ntk"
MACE_NTK_LOADER = "alframework.ml_interfaces.ntk.mace.load_mace_ntk"
STATES_NTK = {
    "batched_calculator": "alframework.ml_interfaces.hippynn.ntk.load_hippynn_excited_state_ntk",
    "batched_calculator_options": {"properties_list": {
        key: [key, "system" if key[0] == "E" else "atomic", 1.0] for key in ("E0", "E1", "F0", "F1")}},
    "model_mode": "excited_state", "state_selection": {"mode": "fixed", "state": 1},
}


def _biased(signal, engine="torchsim", weight=-0.45, **settings):
    options = {"udd_bias_weight": weight, "udd_bias_signal": signal}
    return {"acquisition": OWN, "driver": {"engine": engine}, "MLMD_calculator_options": options, **settings}


ENSEMBLE_LOADER = "alframework.ml_interfaces.hippynn.load_hippynn_batched_ensemble"
STATES = dict(STATES_NTK, batched_calculator="alframework.ml_interfaces.hippynn.load_hippynn_excited_state_ensemble")
CURVATURE = {"hessian_probes": 2}
GAP_CURVATURE = dict(STATES, batched_calculator_options={
    **STATES["batched_calculator_options"], **CURVATURE, "hessian_targets": ["dE01"]})


@pytest.mark.parametrize("config", [
    _biased("ntk_energy", batched_calculator=NTK_LOADER),
    _biased("ntk_force_rms", "alchemi", batched_calculator=MACE_NTK_LOADER),
    _biased("ntk_force_max", batched_calculator=NTK_LOADER, batched_calculator_options={"force_score": "exact"}),
    _biased("ntk_hvp_rms", batched_calculator=NTK_LOADER, batched_calculator_options=CURVATURE),
    _biased("ntk_force_max_E1", **STATES_NTK),
    _biased("ntk_dE01", "ase", **STATES_NTK),
    _biased("own_score", batched_calculator="worker_only.custom_loader"),  # Only the worker can ask these models.
    _biased("own_score", "ase", ase_calculator="worker_only.custom_loader"),
    _biased("ntk_energy", "lammps", weight=0),
    _biased("Es", "lammps"),
    _biased("Fsmax", "ase"),
    _biased("Fsrms", batched_calculator=ENSEMBLE_LOADER),
    _biased("ensemble_hessian", batched_calculator=ENSEMBLE_LOADER, batched_calculator_options=CURVATURE),
    _biased("F0_stdev_rms", "ase", **STATES),
    _biased("dE01_stdev", **STATES),
    _biased("gap_std", gap_uncertainty={"pair": [0, 1]}, **STATES),
    _biased("ensemble_hvp_rms_dE01", **GAP_CURVATURE),
    _biased("local_novelty_max", batched_calculator="alframework.samplers.local_novelty.load_local_novelty_batched",
            batched_calculator_options={"base_loader": ENSEMBLE_LOADER, "reference_path": "reference.xyz"}),
], ids=lambda config: config["MLMD_calculator_options"]["udd_bias_signal"])
def test_a_bias_the_model_supplies_passes_the_startup_check(config):
    validate_task_config(mlmd_trajectories_task, config, {})


@pytest.mark.parametrize("signal, options, warned", [
    ("ntk_hvp_rms", {}, True), ("ntk_hvp_rms", {"udd_bias_max": 0.05}, False),
    ("ntk_hvp_rms", {"udd_bias_weight": 0.5}, False), ("ntk_force_rms", {}, False)])
def test_a_hessian_bias_without_a_limit_warns_at_startup(signal, options, warned):
    import warnings

    config = _biased(signal, batched_calculator=NTK_LOADER, batched_calculator_options=CURVATURE, weight=-0.5)
    config["MLMD_calculator_options"].update(options)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        validate_task_config(mlmd_trajectories_task, config, {})
    assert any("has no udd_bias_max" in str(warning.message) for warning in caught) is warned


@pytest.mark.parametrize("config, message", [
    (_biased("ntk_force_max", batched_calculator=NTK_LOADER),
     r"load_hippynn_ground_state_ntk.*\['ntk_energy', 'ntk_force_rms'\]"),
    (_biased("ntk_force_rms", batched_calculator=NTK_LOADER, batched_calculator_options={"force_score": "selected"}),
     r"\['ntk_energy'\]"),
    (_biased("ntk_energy", **STATES_NTK), "'ntk_energy_E0'.*'ntk_energy_E1'.*'ntk_dE01'"),
    (_biased("Es", batched_calculator=NTK_LOADER), "cannot bias.*udd_bias_signal='Es'"),
    (_biased("ntk_energy", batched_calculator=ENSEMBLE_LOADER),
     "load_hippynn_batched_ensemble.*'Fsrms'.*loads an NTK basis"),
    (_biased("ensemble_hessian", batched_calculator=ENSEMBLE_LOADER), "positive hessian_probes"),
    (_biased("ensemble_hessian_half_squared_dE01", **GAP_CURVATURE),
     "half_squared_dE01.*ensemble_hessian_dE01.*hessian_targets"),
    (_biased("gap_std", **STATES), "'dE01_stdev'.*Set gap_uncertainty"),
    (_biased("E1_stdev", batched_calculator=ENSEMBLE_LOADER), "cannot.*'E1_stdev'"),
    (_biased("ntk_energy"), "ase_calculator ensemble cannot.*mlmd_trajectories_task with a batched_calculator"),
    (_biased("Fs", "lammps"), "LAMMPS engine cannot.*'torchsim' or 'alchemi'"),
    (_biased("dE01_stdev", batched_calculator=STATES["batched_calculator"],
             batched_calculator_options=STATES["batched_calculator_options"]), "model_mode.*excited_state"),
    (_biased("Fs", batched_calculator=ENSEMBLE_LOADER, model_mode="excited_state"), "model_mode.*ground_state"),
    (_biased("ntk_energy", weight=None), "udd_bias_signal='ntk_energy' needs udd_bias_weight"),
    (_biased(["ntk_energy"], batched_calculator=NTK_LOADER), "must name an uncertainty"),
    (_biased("ntk_energy", batched_calculator=NTK_LOADER, sampling_windows=[
        {"until_stored_labels": 10},
        {"MLMD_calculator_options": {"udd_bias_weight": 1, "udd_bias_signal": "ntk_hessian"}}]),
     "cannot.*udd_bias_signal='ntk_hessian'"),
], ids=["score", "no-forces", "state-name", "one-model", "ensemble-loader", "no-probes", "target", "no-pair",
        "no-states", "no-loader", "lammps", "missing-mode", "wrong-mode", "no-weight", "type", "later-window"])
def test_a_bias_nothing_supplies_stops_the_run_at_startup(config, message):
    with pytest.raises(ValueError, match=message):
        validate_task_config(mlmd_trajectories_task, config, {})


def test_udd_checks_the_bias_before_master_sizing_sets_the_batch_size():
    from alframework.tools.preflight import resolve_sizing
    from alframework.tools.sampler_coordinator import driver_settings

    master = {"sizing": {"trajectories_per_sampler_task": 5, "sampler_tasks_at_once": 1}}
    config = {"driver": {"engine": "torchsim", "strategy": "batched"}, "batching": {"partial_policy": "timeout"},
              "batched_calculator": ENSEMBLE_LOADER, "MLMD_calculator_options": {"udd_bias_weight": -0.5},
              "sampling_windows": [{"until_stored_labels": 10},
                                   {"MLMD_calculator_options": {"udd_bias_weight": -0.2, "udd_bias_signal": "Fsrms"}}]}
    validate_task_config(mlmd_trajectories_task, config, master)
    resolve_sizing(master, config, {}, {})
    assert driver_settings(config)["batching"]["batch_size"] == 5


@pytest.mark.parametrize("scores, problem", [
    ("energy", "scores.*mapping"),
    ({"hessian_probes": -1}, "scores.hessian_probes.*-1"),
    ({"force_probes": True}, "scores.force_probes.*True"),
    ({"hvp_probes": "3"}, "scores.hvp_probes.*'3'"),
    ({"forces": "false"}, "scores.forces.*'false'"),
    ({"gap_pairs": [[0, 2]]}, "scores.gap_pairs.*ordered states"),
], ids=["mapping", "hessian", "force-probes", "hvp", "forces", "gap-pair"])
def test_excited_state_ntk_checks_the_score_settings_before_loading_a_basis(scores, problem):
    config = _biased("ntk_energy_E0", **STATES_NTK)
    config["batched_calculator_options"] = dict(config["batched_calculator_options"], scores=scores)
    with pytest.raises(ValueError, match=problem):
        validate_task_config(mlmd_trajectories_task, config, {})


@pytest.mark.parametrize("signal, gap", [("E1_stdev", None), ("dE01_stdev", None), ("gap_std", {"pair": [0, 1]}),
                                         ("gap_std", {"pairs": "adjacent"})],
                         ids=["state", "gap", "fixed-gap", "adjacent-gaps"])
@pytest.mark.parametrize("loader", [STATES["batched_calculator"],
                                    "alframework.ml_interfaces.hippynn.interface.HippynnExcitedStateEnsemble"],
                         ids=["factory", "class"])
def test_udd_requires_matching_property_scales_only_for_states_whose_energies_bias_dynamics(signal, gap, loader):
    properties = dict(STATES["batched_calculator_options"]["properties_list"], F1=["F1", "atomic", 2.])
    config = _biased(signal, **STATES)
    config["batched_calculator"] = loader
    config["batched_calculator_options"] = {"properties_list": properties}
    if gap:
        config["gap_uncertainty"] = gap
    with pytest.raises(ValueError, match=rf"udd_bias_signal.*{signal}.*E1.*F1.*1.0.*2.0"):
        validate_task_config(mlmd_trajectories_task, config, {})
    config["MLMD_calculator_options"]["udd_bias_signal"] = "E0_stdev"
    validate_task_config(mlmd_trajectories_task, config, {})


@pytest.mark.parametrize("policy, bias", [
    ({"mode": "fixed", "state": 1}, {"udd_bias_weight": -0.5}),
    ({"mode": "batch_cycle", "states": [0, 1]}, {"udd_bias_weight": -0.5, "udd_bias_signal": "Es"}),
])
def test_the_energy_spread_checks_every_state_a_window_can_propagate(policy, bias):
    properties = dict(STATES["batched_calculator_options"]["properties_list"], F1=["F1", "atomic", 2.])
    config = dict(STATES, batched_calculator_options={"properties_list": properties},
                  sampling_windows=[{"until_stored_labels": 5}, {"MLMD_calculator_options": bias}])
    config["state_selection"] = policy
    with pytest.raises(ValueError, match=r"Es.*E1.*F1.*1.0.*2.0"):
        validate_task_config(mlmd_trajectories_task, config, {})
    config["state_selection"] = {"mode": "fixed", "state": 0}
    validate_task_config(mlmd_trajectories_task, config, {})
    # A seed may instead supply the state, which only the worker knows.
    del config["state_selection"]
    validate_task_config(mlmd_trajectories_task, config, {})


@pytest.mark.parametrize("task", [simple_mlmd_sampling_task, mlmd_trajectories_task], ids=["single", "multi"])
@pytest.mark.parametrize("weight", [-0.45, 0.0])
def test_mlmd_tasks_refuse_a_misplaced_weight_at_startup_and_on_workers(task, weight):
    config = {"udd_bias_weight": weight}
    message = r"MLMD_calculator_options\.udd_bias_weight"
    with pytest.raises(ValueError, match=message):
        validate_task_config(task, config, {})
    molecules = _molecules(1)
    with pytest.raises(ValueError, match=message):
        error = task.func(molecules if task is mlmd_trajectories_task else molecules[0], config, "model-{:04d}", 0, 1)
        error.reraise()


@pytest.mark.parametrize("task", [simple_mlmd_sampling_task, mlmd_trajectories_task, simple_udd_sampling_task],
                         ids=["single", "multi", "legacy-weight"])
@pytest.mark.parametrize("section, key, value", [
    (None, "udd_bias_signal", "Fsrms"), (None, "udd_bias_eps", 1.0), (None, "udd_bias_max", 0.1),
    ("batched_calculator_options", "udd_bias_signal", "Fsrms"),
    ("batched_calculator_options", "udd_bias_weight", -0.5),
    ("batched_calculator_options", "udd_bias_eps", 1.0),
])
def test_misplaced_bias_settings_are_rejected_before_sampling(task, section, key, value):
    from alframework.samplers.batched_mlmd import worker_ensemble

    config = ({"udd_bias_weight": -0.5} if task is simple_udd_sampling_task
              else {"MLMD_calculator_options": {"udd_bias_weight": -0.5}})
    block = config.setdefault(section, {}) if section else config
    block[key] = value
    message = rf"{key}={value!r}.*MLMD_calculator_options\.{key}"
    with pytest.raises(ValueError, match=message):
        validate_task_config(task, config, {})
    if task is mlmd_trajectories_task:
        with pytest.raises(ValueError, match=message):
            worker_ensemble(config, "missing", "cpu")
    molecules = _molecules(1)
    with pytest.raises(ValueError, match=message):
        error = task.func(molecules if task is mlmd_trajectories_task else molecules[0], config, "model-{:04d}", 0, 1)
        error.reraise()
    config.setdefault("MLMD_calculator_options", {})[key] = block.pop(key)
    validate_task_config(task, config, {})


def test_direct_multi_trajectory_sampling_does_not_ignore_a_top_level_udd_weight():
    from alframework.samplers.batched_mlmd import sample_trajectories

    models = [PairSpringCalculator(k) for k in (3.0, 4.0)]
    with pytest.raises(ValueError, match=r"MLMD_calculator_options\.udd_bias_weight"):
        sample_trajectories(_molecules(1), models, dict(SAMPLER, Escut=1.0, Fscut=1.0, udd_bias_weight=0.2))


def test_a_frame_is_chosen_and_ranked_by_the_models_own_uncertainty():
    config = {"acquisition": OWN, "distcut": 0.5}
    settings = acquisition_settings(config)
    low = dict(Es=0.0, Fs=0.0, Fsmax=0.0, stretch_energy=0.01)
    high = dict(low, stretch_energy=0.2)
    assert assess_frame(low, 1.0, 1.0, config, settings)["outcome"] == "continue"
    decision = assess_frame(high, 1.0, 1.0, config, settings)
    assert decision["outcome"] == "eligible" and decision["ranking_score"] == pytest.approx(4.0)
    assert decision["acquisition_trigger_flags"] == {"stretch": True}
    assert decision["acquisition_cutoffs"] == {"stretch": 0.05}
    assert (decision["Ecrit"], decision["Fcrit"], decision["Fmcrit"]) == (False, False, False)
    assert assess_frame(high, 0.1, 1.0, config, settings)["outcome"] == "rejected", "distcut still applies"


def test_an_evaluators_uncertainty_joins_its_spread():
    prediction = {"energies": np.zeros((1, 2)), "forces": [np.zeros((1, 3, 3)), np.zeros((1, 2, 3))],
                  "uncertainty": [{"dropout": 0.1}, {"dropout": 0.3}]}
    rows = ensemble_statistics(prediction)
    assert [row["dropout"] for row in rows] == [0.1, 0.3] and rows[0]["Es"] == 0.0
    for bad, message in (([{"dropout": 0.1}], "for 1 structures, not 2"),
                         ([{"Es": 1.0}, {}], "name of a built-in signal"),
                         ([{"dropout": float("nan")}, {}], "not a finite number")):
        with pytest.raises(ValueError, match=message):
            ensemble_statistics(dict(prediction, uncertainty=bad))


def test_ase_ensembles_average_what_their_members_report():
    assert member_uncertainty([{"alf_uncertainty": {"a": 1.0}}, {"alf_uncertainty": {"a": 3.0, "b": 2.0}}, {}]) == \
        {"a": 2.0, "b": 2.0}
    evaluator = ASEEnsembleEvaluator([SelfUncertainSpring(3.0), SelfUncertainSpring(5.0)])
    prediction = evaluator.predict([SPRING_WATER.copy()])
    expected = np.mean(prediction["energies"][:, 0])
    assert prediction["uncertainty"][0]["stretch_energy"] == pytest.approx(expected)
    calculator = MLMD_calculator([SelfUncertainSpring(3.0)])
    atoms = SPRING_WATER.copy()
    calculator.calculate(atoms, properties=["energy", "forces", "energy_stdev", "forces_stdev_mean",
                                            "forces_stdev_max"])
    assert calculator.results["energy_stdev"] == 0.0
    assert calculator.results["alf_uncertainty"]["stretch_energy"] > 0


SAMPLER = dict(dt=0.5, maxt=0.5, Ncheck=5, distcut=0.3, min_time=0.0, random_seed=5,
               srt_temp=[3000.0, 3000.0], end_temp=[3000.0, 3000.0], amp_temp=[0.0, 0.0], per_temp=[1.0, 1.0],
               amp_dens=None, per_dens=None, end_dens=None)


def atom_scores(atoms):
    return {'position_score': np.abs(atoms.positions[:, 0]), 'species_score': atoms.numbers / 10.}


class AtomScoreSpring(PairSpringCalculator):
    def __init__(self, scale=1., names=('position_score', 'species_score')):
        super().__init__(3.5)
        self.scale, self.names = scale, names

    def calculate(self, atoms=None, properties=('energy',), system_changes=()):
        super().calculate(atoms, properties, system_changes or ['positions'])
        scores = atom_scores(atoms)
        self.results['alf_atomic_uncertainty'] = {name: self.scale * scores[name] for name in self.names}
        self.results['alf_uncertainty'] = {
            name + '_max': float(values.max()) for name, values in self.results['alf_atomic_uncertainty'].items()
        }


def test_ase_replay_preserves_two_sources_and_can_trigger_either_one():
    atoms = SPRING_WATER.copy()
    prediction = ASEEnsembleEvaluator([AtomScoreSpring()]).predict([atoms])
    scores = atom_scores(atoms)
    for name, values in scores.items():
        np.testing.assert_array_equal(prediction['atomic_uncertainty'][0][name], values)
    [signals] = ensemble_statistics(prediction)
    assert signals['Fsmax'] == 0.
    for triggered in scores:
        terms = {name: {'uncertainty': name + '_max', 'cutoff': 0.01 if name == triggered else 100.}
                 for name in scores}
        config = {'acquisition': {'terms': terms, 'eligibility': list(terms), 'strategy': 'largest'}}
        decision = assess_frame(signals, 2., 0., config, acquisition_settings(config))
        assert decision['outcome'] == 'eligible'
        assert decision['acquisition_trigger_flags'] == {name: name == triggered for name in scores}


def test_ase_averages_only_members_with_the_same_atom_score_name():
    atoms = SPRING_WATER.copy()
    models = [AtomScoreSpring(), AtomScoreSpring(scale=3., names=('position_score',))]
    scores = atom_scores(atoms)
    evaluator = ASEEnsembleEvaluator(models)
    [observed] = evaluator.predict([atoms])['atomic_uncertainty']
    calculator = MLMD_calculator(models)
    calculator.calculate(atoms, properties=['energy', 'forces'])
    for values in (observed, calculator.results['alf_atomic_uncertainty']):
        np.testing.assert_allclose(values['position_score'], 2 * scores['position_score'])
        np.testing.assert_array_equal(values['species_score'], scores['species_score'])


@pytest.mark.parametrize('mode', ['serial', 'first_trigger', 'cohort'])
def test_selected_atom_scores_round_trip_with_their_frame(tmp_path, mode):
    from alframework.samplers.batched_mlmd import sample_trajectories
    from alframework.samplers.mlmd_sampling import mlmd_sampling
    from alframework.tools.cohorts import CohortPool

    terms = {'local': {'uncertainty': 'position_score_max', 'cutoff': 0.01}}
    acquisition = {'terms': terms, 'eligibility': ['local'], 'strategy': 'largest'}
    [molecule] = _molecules(1)
    source = AtomScoreSpring()
    molecule_id = molecule.get_moleculeid()
    config = dict(SAMPLER, maxt=0.01, meta_dir=str(tmp_path), meta_dir_layout='flat', acquisition=acquisition)
    if mode == 'serial':
        sampler_keys = ('dt', 'maxt', 'Ncheck', 'distcut', 'min_time', 'meta_dir', 'acquisition')
        frame = mlmd_sampling(molecule, MLMD_calculator([source]),
                              **{key: config[key] for key in sampler_keys},
                              Tamp=0., Tper=1., Tsrt=3000., Tend=3000., Ramp=None, Rper=None, Rend=None)
    else:
        if mode == 'cohort':
            selection = {'mode': 'cohort_top_k', 'k': 2, 'cohort_size': 1}
            acquisition.update(selection=selection, trajectory_policy='continue')
            pool = CohortPool(selection)
            pool.admit(molecule, 0)
        [frame] = sample_trajectories([molecule], [source], config)
        if mode == 'cohort':
            pool.record(frame)
            frames = pool.ready()
            assert len(frames) == 2
            frame = frames[0]
    metadata = frame.get_metadata()
    assert metadata['acquisition_trigger_flags'] == {'local': True}
    assert metadata['acquisition_cutoffs'] == {'local': 0.01}
    expected = atom_scores(frame.get_atoms())
    signals = metadata['uncertainty'] if mode == 'serial' else metadata
    assert signals['position_score_max'] == pytest.approx(expected['position_score'].max())
    with (tmp_path / f'metadata-{molecule_id}.p').open('rb') as stream:
        persisted = pickle.load(stream)
    if mode == 'cohort':
        persisted = next(candidate['metadata'] for candidate in persisted['acquisition_candidates']
                         if candidate['frame_id'] == metadata['frame_id'])
    for name, values in expected.items():
        np.testing.assert_array_equal(metadata['atomic_uncertainty'][name], values)
        np.testing.assert_array_equal(persisted['atomic_uncertainty'][name], values)
    assert 'atomic_uncertainty' not in trajectory_row(molecule_id, metadata)


def test_packed_engine_keeps_atom_scores_aligned_after_retiring_a_system():
    pytest.importorskip('torch')
    from alframework.samplers.engines.packed import PackedMLMDEngine
    from alframework.testing import check_evaluator

    atoms = [SPRING_WATER.copy(), Atoms('H2', positions=[[0., 0., 0.], [1.2, 0., 0.]])]
    engine = PackedMLMDEngine(atoms, [AtomScoreSpring()], 0.5, [300., 300.],
                              [np.random.RandomState(0), np.random.RandomState(1)])
    before = engine.observe(1)['prediction']['atomic_uncertainty'][0]
    engine.finish(0)
    retained = engine.observe(1)['prediction']['atomic_uncertainty'][0]
    for name, values in before.items():
        np.testing.assert_array_equal(retained[name], values)
    engine.scale_cell(1, 1.1)
    after = engine.observe(1)['prediction']['atomic_uncertainty'][0]
    for name, values in atom_scores(engine.atoms(1)).items():
        np.testing.assert_array_equal(after[name], values)
    # The evaluator checker also reads the packed-only return path.
    assert check_evaluator(engine.evaluator, [engine.atoms(1)])[0]['species_score_max'] == 0.1
    engine.finish(1)


def _molecules(count):
    return [MoleculesObject(SPRING_WATER.copy(), f"mol-0000-{index:010d}") for index in range(count)]


@pytest.mark.parametrize("engine", ["ase", "torchsim"])
def test_one_model_chooses_frames_by_its_own_uncertainty_in_the_multi_trajectory_sampler(engine):
    from alframework.samplers.batched_mlmd import sample_trajectories
    from tests.helpers.engines import require_engine

    if engine != "ase":
        require_engine(engine)
    config = dict(SAMPLER, acquisition=OWN, driver={"engine": engine})
    results = sample_trajectories(_molecules(3), [SelfUncertainSpring(3.5)], config)
    outcomes = [molecule.get_metadata()["trajectory_outcome"] for molecule in results]
    assert "eligible" in outcomes
    for molecule in results:
        metadata = molecule.get_metadata()
        assert metadata["Es"] == 0.0, "one member has no spread"
        assert metadata["max_uncertainty"]["stretch_energy"] > 0
        row = trajectory_row(molecule.get_moleculeid(), metadata)
        assert row[OWN_UNCERTAINTY_PREFIX + "stretch_energy"] == pytest.approx(metadata["max_uncertainty"]["stretch_energy"])
        if metadata["trajectory_outcome"] == "eligible":
            assert metadata["acquisition_trigger_flags"] == {"stretch": True}
    with pytest.raises(ValueError, match="has one member, so no spread"):
        sample_trajectories(_molecules(1), [SelfUncertainSpring(3.5)], dict(SAMPLER, Escut=1.0, Fscut=1.0))


@pytest.mark.science
def test_pool_scoring_uses_a_single_models_own_signal_when_ensemble_spread_is_zero():
    from alframework.samplers.pool_sampling import score_structures

    config = {"acquisition": OWN, "ase_calculator": "tests.helpers.fakes.load_spring_ensemble", "distcut": 0.7}
    structures = [MoleculesObject(Atoms("H2", positions=[[0, 0, 0], [r, 0, 0]]), str(i))
                  for i, r in enumerate([1.2, 1.7])]
    quiet, eligible = score_structures(structures, [SelfUncertainSpring(3.5)], config)
    assert quiet.get_atoms() is None and eligible.get_atoms() is not None
    metadata = eligible.get_metadata()
    assert metadata["Es"] == 0.0
    assert metadata["max_uncertainty"]["stretch_energy"] == pytest.approx(3.5 * 0.5 ** 2)
    assert metadata["ranking_score"] == pytest.approx(3.5 * 0.5 ** 2 / 0.05)


def test_one_model_chooses_frames_by_its_own_uncertainty_in_the_one_trajectory_sampler():
    from alframework.samplers.mlmd_sampling import mlmd_sampling

    schedule = dict(Tamp=0.0, Tper=1.0, Tsrt=3000.0, Tend=3000.0, Ramp=None, Rper=None, Rend=None)
    common = {key: SAMPLER[key] for key in ("dt", "maxt", "Ncheck", "distcut", "min_time")}
    [molecule] = _molecules(1)
    result = mlmd_sampling(molecule, MLMD_calculator([SelfUncertainSpring(3.5)]), acquisition=OWN, **common,
                           **schedule)
    metadata = result.get_metadata()
    assert result.get_atoms() is not None, "the frame whose stretch passed its cutoff goes to labeling"
    assert metadata["max_uncertainty"]["stretch_energy"] > 0.05 and metadata["Es"] == 0.0
    # Without the model's own terms the same single model would never trigger: its spread is 0.
    [molecule] = _molecules(1)
    quiet = mlmd_sampling(molecule, MLMD_calculator([SelfUncertainSpring(3.5)]), Escut=1.0, Fscut=1.0, **common,
                          **schedule)
    assert quiet.get_atoms() is None and quiet.get_metadata()["Ecrit"] is False


class QuietEs(PairSpringCalculator):
    """A member that reports an uncertainty of its own named like the committee's energy spread."""

    def calculate(self, atoms=None, properties=("energy",), system_changes=()):
        super().calculate(atoms, properties, system_changes or ["positions"])
        self.results["alf_uncertainty"] = {"Es": 0.0}


def test_an_own_uncertainty_cant_replace_a_committee_signal_in_the_one_trajectory_sampler():
    """It would hide a real spread from Escut while the metadata reported it; both samplers refuse the name."""
    from alframework.samplers.mlmd_sampling import mlmd_sampling

    schedule = dict(Tamp=0.0, Tper=1.0, Tsrt=3000.0, Tend=3000.0, Ramp=None, Rper=None, Rend=None)
    common = {key: SAMPLER[key] for key in ("dt", "maxt", "Ncheck", "distcut", "min_time")}
    [molecule] = _molecules(1)
    with pytest.raises(ValueError, match="'Es' has the name of a built-in signal"):
        mlmd_sampling(molecule, MLMD_calculator([QuietEs(3.0), QuietEs(4.0)]), Escut=1.0, Fscut=100.0, **common,
                      **schedule)
    with pytest.raises(ValueError, match="'Es' has the name of a built-in signal"):
        ensemble_statistics({"energies": [[0.0], [4.0]], "forces": [np.zeros((2, 1, 3))],
                             "uncertainty": [{"Es": 0.0}]})


def test_the_one_trajectory_sampler_records_the_spread_it_decided_on():
    from alframework.samplers.mlmd_sampling import mlmd_sampling

    schedule = dict(Tamp=0.0, Tper=1.0, Tsrt=3000.0, Tend=3000.0, Ramp=None, Rper=None, Rend=None)
    common = {key: SAMPLER[key] for key in ("dt", "maxt", "Ncheck", "distcut", "min_time")}
    [molecule] = _molecules(1)
    result = mlmd_sampling(molecule, MLMD_calculator([SelfUncertainSpring(3.0), SelfUncertainSpring(4.0)]),
                           Escut=1e-9, Fscut=100.0, **common, **schedule)
    metadata = result.get_metadata()
    assert metadata["Ecrit"] and metadata["Es"] > 1e-9


def test_the_summary_reads_the_largest_own_uncertainty_back(tmp_path):
    from alframework.tools.trajectory_summary import TrajectorySummary, read_trajectory_summary

    summary = TrajectorySummary(tmp_path / "trajectories.jsonl")
    plain, own = _molecules(2)
    plain.update_metadata({"trajectory_outcome": "completed", "Es": 0.1})
    own.update_metadata({"trajectory_outcome": "eligible", "max_uncertainty": {"stretch_energy": 0.4}})
    summary.append([plain, own])
    columns = read_trajectory_summary(tmp_path / "trajectories.jsonl")
    values = list(columns[OWN_UNCERTAINTY_PREFIX + "stretch_energy"])
    assert np.isnan(values[0]) and values[1] == pytest.approx(0.4)


@pytest.mark.integration
@pytest.mark.slow
def test_the_coordinator_refuses_one_member_when_the_run_reads_the_spread(tmp_path, monkeypatch):
    from tests.helpers.driver import run_alf_driver
    from tests.helpers.driver import LOOP, restart_tasks

    with pytest.raises(ValueError, match=r"The ML configuration \(n_models 1\) has one member"):
        run_alf_driver(tmp_path, monkeypatch, **restart_tasks(tmp_path, []), **LOOP,
                       sampler_config={"Escut": 1.0, "Fscut": 1.0}, ml_config={"n_models": 1})


@pytest.mark.integration
@pytest.mark.slow
@pytest.mark.parametrize("task,settings", [
    pytest.param(mlmd_trajectories_task, {"sampling_windows": [
        {"until_stored_labels": 10}, {"MLMD_calculator_options": {"udd_bias_weight": -0.45}}]}, id="later-window"),
    pytest.param(simple_udd_sampling_task, {"udd_bias_weight": -0.45}, id="legacy-udd"),
    pytest.param(simple_mlmd_sampling_task, {"MLMD_calculator_options": {"udd_bias_weight": -0.45}}, id="single"),
])
def test_one_member_cannot_enable_udd_even_for_own_scores(tmp_path, monkeypatch, task, settings):
    from tests.helpers.driver import LOOP, restart_tasks, run_alf_driver

    tasks = restart_tasks(tmp_path, [])
    tasks["sampler"] = task
    with pytest.raises(ValueError, match="udd_bias_weight.*two ensemble members"):
        run_alf_driver(tmp_path, monkeypatch, **tasks, **LOOP, sampler_config={"acquisition": OWN, **settings},
                       ml_config={"n_models": 1}, arguments=("--check_config",))


@pytest.mark.integration
@pytest.mark.slow
def test_a_custom_sampler_does_not_inherit_the_mlmd_bias_rules(tmp_path, monkeypatch):
    from tests.helpers.driver import LOOP, restart_tasks, run_alf_driver

    with pytest.raises(SystemExit) as checked:
        run_alf_driver(tmp_path, monkeypatch, **restart_tasks(tmp_path, []), **LOOP,
                       sampler_config={"acquisition": OWN, "udd_bias_weight": -0.45},
                       ml_config={"n_models": 1}, arguments=("--check_config",))
    assert checked.value.code == 0


@pytest.mark.integration
@pytest.mark.slow
def test_a_one_member_run_that_reads_its_own_uncertainty_trains_and_retrains(tmp_path, monkeypatch):
    from tests.helpers.driver import run_alf_driver
    from tests.helpers.driver import LOOP, restart_tasks

    run = run_alf_driver(tmp_path, monkeypatch, **restart_tasks(tmp_path, []), **LOOP,
                         sampler_config={"acquisition": OWN}, ml_config={"n_models": 1})
    assert run.status["current_model_id"] >= 1


# --- Local-environment novelty ----------------------------------------------------------------------
# Distance of each atom's radial environment to the nearest same-element reference environment.

def novelty_structures(periodic=False):
    """A reference OH, and a query that adds a hydrogen the reference has never seen."""
    cell = [[7, 0, 0], [1, 7, 0], [0, 0, 7]] if periodic else None
    reference = Atoms('OH', positions=[[0.2, 0, 0], [1.4, 0, 0]], cell=cell, pbc=periodic)
    query = Atoms('OHH', positions=[[0.2, 0, 0], [1.4, 0, 0], [6 if periodic else -1, 0, 0]],
                  cell=cell, pbc=periodic)
    return reference, query


def load_test_potential(model_directory, device, *, sigma):
    from ase.calculators.lj import LennardJones
    from alframework.samplers.engines.packed import ASECalculatorBatch

    return ASECalculatorBatch([LennardJones(sigma=sigma)])


NOVELTY_CELLS = pytest.mark.parametrize('pbc', [(False, False, False), (True, True, False), (True, True, True)],
                                        ids=['molecule', 'slab', 'periodic'])


def novelty_case(pbc):
    pytest.importorskip('torch')
    from alframework.samplers.local_novelty import LocalEnvironmentNovelty

    reference, query = novelty_structures(any(pbc))
    for atoms in (reference, query):
        atoms.pbc = pbc
    return reference, query, LocalEnvironmentNovelty([reference], device=DEVICE, distance_block_size=1)


@NOVELTY_CELLS
def test_local_novelty_batch_matches_single_structures(pbc):
    require_engine('torchsim')
    reference, query, novelty = novelty_case(pbc)
    import torch
    from alframework.tools.geometry import neighbor_search

    atoms = [reference, query]
    numbers = torch.as_tensor(np.concatenate([a.numbers for a in atoms]), device=DEVICE)
    positions = torch.as_tensor(np.concatenate([a.positions for a in atoms]), device=DEVICE)
    cells = torch.as_tensor(np.stack([a.cell.array for a in atoms]), device=DEVICE)
    periodicity = torch.as_tensor(reference.pbc, device=DEVICE)
    scores, maxima = novelty.score_batch(numbers=numbers, positions=positions, cells=cells, pbc=periodicity,
                                         counts=[2, 3], search=neighbor_search('torch_linked_cell'))
    assert scores.device == numbers.device and maxima.device == numbers.device
    expected = [novelty.score_atoms(a) for a in atoms]
    np.testing.assert_allclose(scores.cpu(), np.concatenate(expected), atol=1e-6)
    np.testing.assert_allclose(maxima.cpu(), [a.max() for a in expected], atol=1e-6)
    assert expected[0].max() < 1e-6
    assert expected[1].max() > 0.05


@pytest.mark.science
@NOVELTY_CELLS
def test_local_novelty_scores_are_invariant_to_moving_the_atoms(pbc):
    """A periodic image, translation or atom permutation cannot change the local descriptor."""
    _, query, novelty = novelty_case(pbc)
    moved = query[[2, 0, 1]]
    moved.translate([2, 3, 4])
    if any(pbc):
        moved.positions[0] += query.cell[0]
    np.testing.assert_allclose(novelty.score_atoms(moved), novelty.score_atoms(query)[[2, 0, 1]], atol=1e-6)


@pytest.mark.science
@NOVELTY_CELLS
def test_local_novelty_bias_gradient_matches_finite_differences(pbc):
    _, query, novelty = novelty_case(pbc)
    from ase.calculators.lj import LennardJones
    from alframework.samplers.local_novelty import LocalNoveltyCalculator

    calculator = LocalNoveltyCalculator(LennardJones(), novelty)
    value, gradient = calculator.evaluate_signal('local_novelty_max', query)
    assert value == pytest.approx(novelty.score_atoms(query).max(), abs=1e-6)
    direction, step = np.random.default_rng(3).standard_normal(gradient.shape), 0.01
    ends = []
    for sign in (1, -1):
        moved = query.copy()
        moved.positions += sign * step * direction
        ends.append(novelty.score_atoms(moved).max())
    slope = (gradient * direction).sum()
    assert abs(slope) > 0.05
    assert slope == pytest.approx((ends[0] - ends[1]) / (2 * step), rel=0.02)


@pytest.mark.science
@pytest.mark.parametrize('periodic', [False, True])
def test_packed_local_novelty_has_no_bias_force_at_a_reference_geometry(periodic):
    """Several same-element neighbours can enter the ASE and packed sums in different orders."""
    require_engine('torchsim')
    from ase.build import bulk, molecule
    from alframework.samplers.engines.packed import ASECalculatorBatch, PackedMLMDEngine
    from alframework.samplers.local_novelty import LocalEnvironmentNovelty, LocalNoveltyEvaluator
    from tests.helpers.fakes import FixedCalculator

    reference = bulk('Si', cubic=True) if periodic else molecule('C6H6')
    moved = reference.copy()
    moved.positions[1, 1] += 0.001
    novelty = LocalEnvironmentNovelty([reference], device=DEVICE)
    potential = ASECalculatorBatch([FixedCalculator(0., np.zeros_like(reference.positions))])
    evaluator = LocalNoveltyEvaluator(potential, novelty)
    options = dict(udd_bias_signal='local_novelty_max', udd_bias_weight=-1.)
    engine = PackedMLMDEngine([reference.copy(), moved], evaluator, 0.1, [0., 0.],
                              [np.random.RandomState(i) for i in range(2)], options, device=DEVICE)
    match, displaced = engine.state.forces.split(len(reference))
    assert match.abs().max().item() < 1e-8
    assert displaced.abs().max().item() > 0.01
    np.testing.assert_allclose(-engine.state.energy.cpu(), [0., novelty.score_atoms(moved).max()], atol=1e-8)


@pytest.mark.science
@pytest.mark.parametrize('block_size', [1, 2, 3, 4])
def test_local_novelty_shares_the_gradient_of_tied_references_across_and_within_blocks(block_size):
    pytest.importorskip('torch')
    from ase.calculators.lj import LennardJones
    from alframework.samplers.local_novelty import LocalEnvironmentNovelty, LocalNoveltyCalculator

    # With one H neighbour, O's descriptor is halfway between its references with zero and two. Their
    # gradients cancel. The H atom sees only O in the reference and the query and scores zero.
    reference = Atoms('OHH', positions=[[0, 0, 0], [1.5, 0, 0], [-1.5, 0, 0]])
    for pair in ([Atoms('O'), reference], [reference, Atoms('O')]):
        novelty = LocalEnvironmentNovelty(pair * 2, cutoff=2.5, distance_block_size=block_size)
        calculator = LocalNoveltyCalculator(LennardJones(), novelty)
        value, gradient = calculator.evaluate_signal('local_novelty_max', reference[:2])
        assert value > 0.1
        np.testing.assert_allclose(gradient, 0., atol=1e-7)


def test_local_novelty_keeps_the_same_gradient_and_memory_when_reference_blocks_repeat():
    torch = pytest.importorskip('torch')
    from ase.calculators.lj import LennardJones
    from alframework.samplers.local_novelty import LocalEnvironmentNovelty, LocalNoveltyCalculator

    reference, query = novelty_structures()

    def evaluate(copies):
        novelty = LocalEnvironmentNovelty([reference] * copies, distance_block_size=2)
        calculator = LocalNoveltyCalculator(LennardJones(), novelty)
        saved = []

        def pack(tensor):
            saved.append(tensor.numel())
            return tensor

        with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
            value, gradient = calculator.evaluate_signal('local_novelty_max', query)
        return value, gradient, sum(saved)

    expected, gradient, memory = evaluate(2)
    value, repeated, larger_memory = evaluate(16)
    assert value == pytest.approx(expected) and np.abs(gradient).max() > 0.05
    np.testing.assert_allclose(repeated, gradient, atol=1e-6)
    assert 0 < larger_memory <= memory


def test_local_novelty_refuses_a_missing_element():
    _, _, novelty = novelty_case((False, False, False))
    with pytest.raises(ValueError, match='element is missing'):
        novelty.score_atoms(Atoms('He'))


class RecordingEvaluator:
    """A packed evaluator whose per-atom score is |x|, recording the structures of each scoring call."""

    n_models = 1

    def __init__(self):
        self.calls = []

    def evaluate(self, numbers, positions, cells, pbc, counts):
        return positions.new_zeros((1, len(counts))), positions[None, :, :] * 2

    def observe_uncertainty_batch(self, numbers, positions, cells, pbc, counts, energies, forces):
        import torch

        self.calls.append(list(counts))
        torch.testing.assert_close(forces[0], positions * 2)
        scores = positions[:, 0].abs().numpy()
        return [{'uncertainty': {'test_max': float(row.max())}, 'atomic_uncertainty': {'test': row}}
                for row in np.split(scores, np.cumsum(counts)[:-1])]


def recording_engine():
    pytest.importorskip('torch')
    from alframework.samplers.engines.packed import PackedMLMDEngine

    evaluator = RecordingEvaluator()
    engine = PackedMLMDEngine(list(novelty_structures()), evaluator, 0.5, [100, 100],
                              [np.random.RandomState(index) for index in range(2)])
    return engine, evaluator


def test_local_novelty_packed_hook_scores_each_frame_once():
    from alframework.testing import check_evaluator

    engine, evaluator = recording_engine()
    engine.observe_physical(0)
    assert evaluator.calls == []
    assert engine.observe(0)['prediction']['uncertainty'] == [{'test_max': 1.4}]
    engine.observe(1)
    assert evaluator.calls == [[2, 3]]
    engine.finish(0)
    engine.finish(1)
    assert check_evaluator(RecordingEvaluator(), list(novelty_structures()))[1]['test_max'] == 1.4


def test_local_novelty_packed_hook_keeps_observations_for_survivors():
    engine, evaluator = recording_engine()
    engine.observe(0)
    engine.finish(0)
    np.testing.assert_allclose(engine.observe(1)['prediction']['atomic_uncertainty'][0]['test'], [0.2, 1.4, 1.0])
    assert evaluator.calls == [[2, 3]]
    engine.scale_cell(1, 1.1)
    assert engine.observe(1)['prediction']['uncertainty'][0]['test_max'] == pytest.approx(1.54)
    assert evaluator.calls == [[2, 3], [3]]
    engine.finish(1)


def test_local_novelty_packed_hook_isolates_a_failed_structure():
    pytest.importorskip('torch')
    from alframework.samplers.engines.packed import PackedMLMDEngine

    class OneBadStructure:
        n_models = 1

        def evaluate(self, numbers, positions, cells, pbc, counts):
            return positions.new_zeros((1, len(counts))), positions.new_zeros((1, len(numbers), 3))

        def observe_uncertainty_batch(self, numbers, positions, cells, pbc, counts, energies, forces):
            if 3 in counts:
                raise ValueError('Bad structure')
            return [{'uncertainty': {'ok': 0.}}]

    engine = PackedMLMDEngine(list(novelty_structures()), OneBadStructure(), 0.5, [100, 100],
                              [np.random.RandomState(0), np.random.RandomState(1)])
    with pytest.raises(ValueError, match='Bad structure'):
        engine.observe(1)
    engine.finish(1)
    assert engine.observe(0)['prediction']['uncertainty'] == [{'ok': 0.}]
    engine.finish(0)


@pytest.mark.parametrize('engine', ['ase', 'torchsim', 'alchemi'])
def test_local_novelty_triggers_single_model_sampling(tmp_path, engine):
    pytest.importorskip('torch')
    from ase.calculators.lj import LennardJones
    from ase.io import write
    from alframework.samplers.local_novelty import LocalEnvironmentNovelty, LocalNoveltyCalculator
    from alframework.samplers.batched_mlmd import sample_trajectories, worker_ensemble

    reference, query = novelty_structures()
    reference_path = tmp_path / 'reference.xyz'
    write(reference_path, reference)
    config = dict(dt=0.5, maxt=0.002, Ncheck=5, distcut=0.3, min_time=0., random_seed=5,
                  srt_temp=[10, 10], end_temp=[10, 10], amp_temp=[0, 0], per_temp=[1, 1],
                  amp_dens=None, per_dens=None, end_dens=None, driver={'engine': engine},
                  acquisition={'terms': {'novel': {'uncertainty': 'local_novelty_max', 'cutoff': 0.1}},
                               'eligibility': ['novel'], 'strategy': 'largest'})
    novelty = LocalEnvironmentNovelty([reference])
    if engine == 'ase':
        models = [LocalNoveltyCalculator(LennardJones(sigma=1.0), novelty)]
    else:
        require_engine(engine)
        require_engine('torchsim')
        config.update(batched_calculator='alframework.samplers.local_novelty.load_local_novelty_batched',
                      batched_calculator_options={'base_loader': f'{__name__}.load_test_potential',
                                                  'reference_path': str(reference_path),
                                                  'base_options': {'sigma': 1.0}})
        models = worker_ensemble(config, tmp_path, DEVICE)
    molecules = [MoleculesObject(atoms.copy(), f'mol-0000-{index:010d}')
                 for index, atoms in enumerate([reference, query])]
    quiet, picked = sample_trajectories(molecules, models, config, device=DEVICE)
    assert quiet.get_atoms() is None and quiet.get_metadata()['trajectory_outcome'] == 'completed'
    metadata = picked.get_metadata()
    assert metadata['acquisition_trigger_flags'] == {'novel': True}
    # The frame is chosen by its atom scores, and keeps them.
    expected = novelty.score_atoms(picked.get_atoms())
    np.testing.assert_allclose(metadata['atomic_uncertainty']['local_novelty'], expected, atol=1e-6)
    assert metadata['local_novelty_max'] == pytest.approx(expected.max(), abs=1e-6)

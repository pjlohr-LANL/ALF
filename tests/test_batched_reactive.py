"""The batched reactive sampler: NEB paths of several reactions optimized together by TorchSim.

The reactions are Lennard-Jones trimers in which one atom passes between the other two. The saddle point is linear and
symmetric, so its energy is the minimum of a function of one distance. The paths need a TorchSim revision newer than
its latest release, which one CI job installs. The checks of settings run everywhere.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.lj import LennardJones
from ase.constraints import FixAtoms

from alframework.samplers.batched_reactive import TORCHSIM_COMMIT, batched_reactive_task, check_torchsim, path_settings
from alframework.tools.capabilities import validate_task_config
from alframework.tools.molecules import MoleculesObject
from tests.helpers.engines import DEVICE, require_torchsim_neb

SIGMA, EPSILONS = 2.5, (1.0, 1.1)
BOND = SIGMA * 2 ** (1 / 6)
CONFIG = {"batched_calculator": "tests.test_batched_reactive.load_trimer_ensemble", "device": DEVICE,
          "driver": {"strategy": "batched", "engine": "torchsim"}, "batching": {"batch_size": 4},
          "N_neb": 7, "neb_steps": 200, "max_iter": 3, "Escut": 100.0, "Fscut": 100.0}
# Acquisition by the ensemble's own score alone: the energy above the relaxed trimer's, in eV.
HEIGHT = {"strategy": "largest", "eligibility": ["height"],
          "terms": {"height": {"uncertainty": "height", "cutoff": 0.05}}}


def load_trimer_ensemble(model_directory, device="cpu", charge=None, report="evaluate"):
    """Two Lennard-Jones members. They also report how far the energy lies above the relaxed trimer's, in one of the
    three ways an evaluator can: with its predictions, or when asked about one structure or a batch."""
    import torch
    from torch_sim.models.lennard_jones import LennardJonesModel

    from alframework.ml_interfaces.torchsim_ensemble import TorchSimBatchedEnsemble
    from alframework.tools.geometry import neighbor_search

    def heights(energies):
        return [{"height": float(energy) + 3 * np.mean(EPSILONS)} for energy in energies.mean(0)]

    class Ensemble(TorchSimBatchedEnsemble):
        def evaluate(self, *args):
            energies, forces = super().evaluate(*args)
            if report == "evaluate":
                self.last_uncertainty = heights(energies)
            return energies, forces

    def observe_uncertainty(self, numbers, positions, cell, pbc):
        [scores] = heights(self.evaluate(numbers, positions, cell[None], pbc, [len(numbers)])[0])
        return {"uncertainty": scores}

    def observe_uncertainty_batch(self, numbers, positions, cells, pbc, counts, energies, forces):
        return [{"uncertainty": scores} for scores in heights(energies)]

    if report != "evaluate":
        setattr(Ensemble, report, locals()[report])

    models = [LennardJonesModel(sigma=SIGMA, epsilon=epsilon, cutoff=30.0, compute_forces=True, dtype=torch.float64,
                                device=torch.device(device), neighbor_list_fn=neighbor_search())
              for epsilon in EPSILONS]
    ensemble = Ensemble(models, device=device, dtype="float64")
    ensemble.charge = charge
    return ensemble


def exact_barrier():
    pair = lambda distance: 4 * np.mean(EPSILONS) * ((SIGMA / distance) ** 12 - (SIGMA / distance) ** 6)  # noqa: E731
    distance = np.linspace(0.9 * BOND, 1.1 * BOND, 20001)
    return (2 * pair(distance) + pair(2 * distance)).min() - 3 * pair(BOND)


def reaction(name, angle=0.0, cell=None, spectators=0, fixed=None):
    """A trimer whose third atom passes between the others, as ``load_reactive_task`` returns a reaction."""
    height = BOND * 3 ** 0.5 / 2
    ends = {"reactant": (0.5, height), "ts": (1.02, 0.0), "product": (0.5, -height)}
    metadata = {}
    for key, (half, y) in ends.items():
        atoms = Atoms("Ar3", [[-half * BOND, 0, 0], [half * BOND, 0, 0], [0, y, 0]])
        atoms.rotate(angle, "z")
        if fixed is not None:
            atoms.positions -= atoms.positions[fixed]
            atoms.set_constraint(FixAtoms([fixed]))
        for index in range(spectators):
            atoms.append("Ar")
            atoms.positions[-1] = [0, 0, 25.0 * (index + 1)]
        if cell is not None:
            atoms.set_cell(cell)
            atoms.pbc = True
            atoms.wrap()  # The passing atom starts and ends on opposite sides of the cell.
        metadata[key] = atoms
    molecule = MoleculesObject(metadata["reactant"].copy(), name)
    molecule.update_metadata(metadata)
    return molecule


def sample(molecules, **settings):
    result = batched_reactive_task.func(molecules, {**CONFIG, **settings}, "models/model-{:04d}", 0)
    assert isinstance(result, list), result  # Parsl's wrapper returns a failure instead of raising it.
    assert [molecule.get_moleculeid() for molecule in result] == [molecule.get_moleculeid() for molecule in molecules]
    return [molecule.get_metadata() for molecule in result]


@pytest.mark.science
@pytest.mark.slow
@pytest.mark.parametrize("cell", [None, [40.0, 41.0, 42.0]], ids=["molecule", "periodic"])
@pytest.mark.parametrize("start", [{}, {"neb_interpolation": "linear"}, {"neb_through_ts": True}],
                         ids=["idpp", "linear", "through_ts"])
def test_batched_paths_reach_the_exact_barrier(start, cell):
    require_torchsim_neb()
    molecules = [reaction("mol-0", cell=cell), reaction("mol-1", angle=50.0, cell=cell)]
    for path in sample(molecules, **start):
        energies = np.array(path["neb_energies_eV"])
        assert path["neb_converged"] and path["trajectory_outcome"] == "completed" and len(energies) == 9
        assert energies[[0, -1]] == pytest.approx(-3 * np.mean(EPSILONS), abs=1e-5)
        assert energies.argmax() == 4 and np.ptp(energies) == pytest.approx(exact_barrier(), abs=2e-3)
    assert all(molecule.get_atoms() is None for molecule in molecules)


@pytest.mark.slow
def test_rounds_continue_a_path_until_it_converges():
    require_torchsim_neb()
    [short] = sample([reaction("mol-0")], neb_steps=5, max_iter=1, neb_interpolation="linear")
    [full] = sample([reaction("mol-0")], neb_steps=5, max_iter=100, neb_interpolation="linear")
    assert (short["neb_rounds"], short["neb_converged"], short["trajectory_outcome"]) == (1, False, "completed")
    assert np.ptp(short["neb_energies_eV"]) > 1.5 * exact_barrier()
    assert 1 < full["neb_rounds"] < 100 and full["neb_converged"]
    assert np.ptp(full["neb_energies_eV"]) == pytest.approx(exact_barrier(), abs=2e-3)


@pytest.mark.slow
@pytest.mark.parametrize("report", ["evaluate", "observe_uncertainty", "observe_uncertainty_batch"])
def test_a_path_returns_its_highest_ranking_image_with_that_images_predictions(report):
    """Every image but the ends is over the cutoff. The barrier's top ranks highest, and isn't the first of them."""
    require_torchsim_neb()
    molecule = reaction("mol-0", angle=20.0)
    molecule.get_metadata()["reactant"].info.update(charge=1, mult=2)
    path, _ = sample([molecule, reaction("mol-1")], acquisition=HEIGHT, batched_calculator_options={"report": report})
    atoms = molecule.get_atoms()
    assert path["trajectory_outcome"] == "eligible" and path["neb_image"] == 4 and path["neb_rounds"] == 1
    assert atoms.info == {"charge": 1, "mult": 2}
    left, right, middle = atoms.positions
    assert middle == pytest.approx((left + right) / 2, abs=1e-2)
    # The recorded predictions belong to the returned geometry.
    energies = []
    for epsilon in EPSILONS:
        atoms.calc = LennardJones(sigma=SIGMA, epsilon=epsilon, rc=1000.0)  # ASE shifts by the energy at rc.
        energies.append(atoms.get_potential_energy())
    assert path["Es"] == pytest.approx(np.std(energies), abs=1e-6)
    assert path["energy"] == path["neb_energies_eV"][4] == pytest.approx(np.mean(energies), abs=1e-6)
    assert path["max_uncertainty"]["height"] == pytest.approx(exact_barrier(), abs=2e-3)


@pytest.mark.slow
def test_a_batch_mixes_sizes_and_constraints_and_survives_bad_reactions():
    require_torchsim_neb()
    same, broken = reaction("same"), reaction("broken")
    same.get_metadata()["product"] = same.get_metadata()["reactant"].copy()
    broken.get_metadata()["product"].positions[2, 1] = np.nan
    fixed = reaction("fixed", spectators=2, fixed=0)
    good, same, broken, held = sample([reaction("good"), same, broken, fixed], acquisition=HEIGHT)
    assert good["trajectory_outcome"] == held["trajectory_outcome"] == "eligible"
    assert same["trajectory_outcome"] == broken["trajectory_outcome"] == "failed"
    assert "same structure" in same["sampling_error"] and "not finite" in broken["sampling_error"]
    assert "product" in broken["sampling_error"], "the error names the end to correct"
    # Without the constraint, both outer atoms would move apart to let the third one through.
    atoms = fixed.get_atoms()
    assert len(atoms) == 5 and not atoms.constraints
    assert atoms.positions[0] == pytest.approx(np.zeros(3), abs=1e-12)
    assert atoms.get_distance(0, 1) > 1.8 * BOND


def test_a_task_whose_paths_all_fail_reports_the_reason():
    require_torchsim_neb()
    molecules = [reaction("mol-0"), reaction("mol-1")]
    for molecule in molecules:
        molecule.get_metadata()["product"].numbers[0] = 10
    with pytest.raises(RuntimeError, match="Every path of this task failed. mol-0: .*atom"):
        batched_reactive_task.func(molecules, CONFIG, "models/model-{:04d}", 0).reraise()


@pytest.mark.parametrize("distcut, outcome", [(1.05 * BOND, "rejected"), (0.5 * BOND, "completed")])
def test_paths_whose_images_are_all_too_close_are_rejected(distcut, outcome):
    require_torchsim_neb()
    molecule = reaction("mol-0")
    [path] = sample([molecule], distcut=distcut)
    assert path["trajectory_outcome"] == outcome and path["distcrit"] is (outcome == "rejected")
    assert molecule.get_atoms() is None


@pytest.mark.parametrize("place", ["metadata", "info"])
def test_a_reaction_in_another_charge_state_than_the_models_is_refused(place):
    require_torchsim_neb()
    molecule = reaction("mol-0")
    target = molecule.get_metadata() if place == "metadata" else molecule.get_metadata()["reactant"].info
    target["charge"] = 1
    config = {**CONFIG, "batched_calculator_options": {"charge": 0}}
    with pytest.raises(ValueError, match="records charge 1"):
        batched_reactive_task.func([molecule], config, "models/model-{:04d}", 0).reraise()


@pytest.mark.parametrize("changes, message", [
    ({"batched_calculator": None}, "requires batched_calculator"),
    ({"driver": {"strategy": "batched", "engine": "alchemi"}}, "driver.engine 'torchsim'. Received 'alchemi'"),
    ({"reactive_sampling_method": "NEB_DIMER"}, "reactive_sampling_method 'NEB_DIMER'"),
    ({"Fmmult": 2.0}, r"Remove Fmmult \(2.0\)"),
    ({"MLMD_calculator_options": {"well_params": {}}}, "does not apply MLMD_calculator_options"),
    ({"max_force_cutoff": 50.0}, "does not apply max_force_cutoff"),
    ({"acquisition": {"selection": {"mode": "final_frame"}}}, "Received selection.mode 'final_frame'"),
    ({"acquisition": {"force_atoms": {"indices": [0]}}}, "Received force_atoms"),
    ({"model_mode": "excited_state"}, "ground-state reactions"),
    ({"neb_interpolation": "spline"}, "neb_interpolation must be one of .* Received 'spline'"),
    ({"neb_through_ts": "yes"}, "neb_through_ts must be true or false"),
    ({"neb_through_ts": True, "N_neb": 2}, "N_neb must be .*3.* received 2"),
    ({"neb_steps": None}, "neb_steps must be .* received None"),
    ({"distcut": -1.0}, "distcut must be .* received -1.0"),
    ({"batched_calculator_options": {"device": "cpu"}}, "receives device from the worker"),
])
def test_settings_the_batched_reactive_sampler_cannot_use_stop_the_run(monkeypatch, changes, message):
    monkeypatch.setattr("alframework.samplers.batched_reactive.check_torchsim", lambda required=True: None)
    config = {**CONFIG, **changes}
    validate_task_config(batched_reactive_task, CONFIG, {})
    with pytest.raises(ValueError, match=message):
        validate_task_config(batched_reactive_task, config, {})


def test_the_batched_reactive_example_is_valid():
    folder = Path(__file__).resolve().parents[1] / "examples" / "reactive_sampling"
    master = json.loads((folder / "master_config_batched.json").read_text())
    assert master["sampler_task"] == "alframework.samplers.batched_reactive.batched_reactive_task"
    path_settings(json.loads((folder / master["sampler_config_path"]).read_text()))


@pytest.mark.parametrize("path", ["setup.py", "docs/source/getting_started/installation.rst"])
def test_the_neb_extra_and_its_docs_install_the_commit_the_error_names(path):
    text = (Path(__file__).resolve().parents[1] / path).read_text()
    assert re.findall(r"TorchSim/torch-sim@(\w+)", text) == [TORCHSIM_COMMIT]


@pytest.mark.parametrize("source, works", [
    ("def run_neb(bands, model, **settings): pass", True),
    ("def run_neb(initial_state, final_state, model): pass", False),
    (None, False),
])
def test_an_older_torchsim_is_refused_with_the_command_that_updates_it(tmp_path, monkeypatch, source, works):
    package = tmp_path / "torch_sim"
    (package / "workflows").mkdir(parents=True)
    # Importing it would fail: the coordinator only reads the source.
    (package / "__init__.py").write_text("raise RuntimeError")
    if source is not None:
        (package / "workflows" / "neb.py").write_text(source)
    monkeypatch.delitem(sys.modules, "torch_sim", raising=False)
    monkeypatch.syspath_prepend(str(tmp_path))
    for required in (True, False):
        if works:
            check_torchsim(required)
        else:
            with pytest.raises(ImportError, match=f"--force-reinstall.*{TORCHSIM_COMMIT}"):
                check_torchsim(required)


def test_only_the_worker_needs_torchsim(monkeypatch):
    monkeypatch.setattr("importlib.util.find_spec", lambda name: None)
    check_torchsim(required=False)
    with pytest.raises(ImportError, match='"neb" extra'):
        check_torchsim()

"""HIPPYNN training on Hessian labels: the feature check, the array forms, and short runs in both label forms.

The runs use stand-in labels from a quadratic energy and a tiny network; they check that the Hessian loss is
built and trained on, not what it learns. They need HIPPYNN's development branch, which has the Hessian-vector
product nodes, and skip where the installed HIPPYNN lacks them.
"""

import numpy as np
import pytest
from ase import Atoms

from alframework.qm_interfaces import hessian_labels
from alframework.tools.data_shards import store_current_data
from alframework.tools.molecules import MoleculesObject

torch = pytest.importorskip("torch")
pytest.importorskip("hippynn")

from alframework.ml_interfaces.hippynn import compat, hessian  # noqa: E402
from tests.helpers.hippynn import TINY_NETWORK  # noqa: E402

GROUND = {"energy": ["energy", "system", 1.0], "forces": ["forces", "atomic", 1.0]}
FULL = {**GROUND, "hessian": ["hessian", "atomic_matrix", 1.0]}
PROJECTED = {**GROUND, "hvp": ["hvp", "atomic", 1.0], "hvp_probes": ["hvp_probes", "atomic", 1.0]}


def has_hessian_nodes():
    try:
        compat.hessian_nodes()
    except ImportError:
        return False
    return True


needs_hessian_nodes = pytest.mark.skipif(not has_hessian_nodes(), reason="needs HIPPYNN with HVPNode")


def test_the_feature_check_names_the_hippynn_it_needs(monkeypatch):
    import hippynn.graphs.nodes.physics as physics

    monkeypatch.delattr(physics, "HVPNode", raising=False)
    with pytest.raises(ImportError, match="development branch"):
        compat.hessian_nodes()
    with pytest.raises(ImportError, match="HVPNode"):
        hessian.hessian_training({"force_key": "forces", "hessian_key": "hessian"})


@pytest.mark.parametrize("settings, message", [
    ({"force_key": "forces", "hessian_key": "h", "hvp_key": "hvp", "hvp_probe_key": "p"}, "one Hessian form"),
    ({"force_key": "forces", "hvp_key": "hvp"}, "both hvp_key and hvp_probe_key"),
    ({"hessian_key": "h"}, "needs force_key"),
    ({"force_key": "forces", "hessian_key": "h", "hessian_random_probes": 0}, "positive integer"),
    ({"force_key": "forces", "hessian_key": "h", "hvp_rmse_loss_weight": -1}, "nonnegative"),
])
def test_hessian_training_settings_are_checked(settings, message):
    with pytest.raises(ValueError, match=message):
        hessian.hessian_training(settings)


def test_hessian_training_is_off_without_a_hessian_key():
    assert hessian.hessian_training({"force_key": "forces"}) is None
    assert hessian.target_keys(None) == ()


def test_prepare_arrays_splits_probes_and_flattens_hessians():
    projected = {"hvp": torch.arange(2 * 3 * 4 * 3.0).reshape(2, 3, 4, 3), "hvp_probes": torch.ones(2, 3, 4, 3)}
    hessian.prepare_arrays(projected, {"form": "projected", "hvp_key": "hvp", "hvp_probe_key": "hvp_probes"}, 4)
    assert sorted(projected) == sorted([f"hvp_{j}" for j in range(4)] + [f"hvp_probes_{j}" for j in range(4)])
    torch.testing.assert_close(projected["hvp_2"], torch.arange(2 * 3 * 4 * 3.0).reshape(2, 3, 4, 3)[:, :, 2])
    full = {"hessian": torch.zeros(2, 3, 3, 3, 3)}
    hessian.prepare_arrays(full, {"form": "full", "hessian_key": "hessian"}, None)
    assert full["hessian"].shape == (2, 9, 9)


def test_projected_targets_follow_declared_roles_and_units(tmp_path, monkeypatch):
    from alframework.ml_interfaces.hippynn.interface import validate_ground_state_training_config
    monkeypatch.setattr(compat, "hessian_nodes", lambda: None)
    settings = dict(hvp_key="hvp", hvp_probe_key="hvp_probes", force_key="forces")
    master = dict(properties_list=PROJECTED)
    validate_ground_state_training_config(settings, master)
    with pytest.raises(ValueError, match="properties_list"):
        validate_ground_state_training_config(dict(settings, hvp_key="hvp_probes", hvp_probe_key="hvp"), master)
    with pytest.raises(ValueError, match="distinct"):
        validate_ground_state_training_config(dict(settings, hvp_key="hvp_probes"), master)
    for name in ("hvp", "hvp_probes"):
        with pytest.raises(ValueError, match="label_units"):
            validate_ground_state_training_config(settings, dict(master, label_units={name: "eV"}))

    write_shards(tmp_path / "data", PROJECTED)
    swapped = dict(settings, hvp_key="hvp_probes", hvp_probe_key="hvp")
    with pytest.raises(ValueError, match="properties_list"):
        hessian.validate_targets(swapped, {}, tmp_path / "data")
    import h5py
    with h5py.File(tmp_path / "data" / "data-0000.h5", "a") as handle:
        handle.attrs["alf_label_units"] = '{"hvp": "eV"}'
    with pytest.raises(ValueError, match="eV/Å²"):
        hessian.validate_targets(settings, {}, tmp_path / "data")


def quadratic_frames(count, seed=0):
    """Water and H2 frames labeled by E = ½ xᵀKx, with K their exact Hessian."""
    rng = np.random.default_rng(seed)
    frames = []
    for index in range(count):
        atoms = (Atoms("OH2", positions=[[0, 0, 0], [0.96, 0, 0], [-0.24, 0.93, 0]]) if index % 2 else
                 Atoms("H2", positions=[[0, 0, 0], [0.74, 0, 0]]))
        atoms.positions += rng.normal(scale=0.05, size=atoms.positions.shape)
        n = 3 * len(atoms)
        K = np.eye(n) * 2.0 + 0.1
        x = atoms.positions.reshape(-1)
        frames.append((atoms, 0.5 * x @ K @ x, -(K @ x).reshape(-1, 3), K))
    return frames


def write_shards(directory, properties, count=16, seed=0):
    directory.mkdir()
    molecules = []
    for index, (atoms, energy, forces, K) in enumerate(quadratic_frames(count, seed)):
        molecule = MoleculesObject(atoms, f"mol-{seed:04d}-{index:010d}")
        molecule.store_results({"energy": energy, "forces": forces, **hessian_labels.labels_from_hessian(
            K, properties, {"hessian_probes": {"count": 2, "seed": 1}}, molecule.get_moleculeid())})
        molecule.set_converged_flag(True)
        molecules.append(molecule)
    store_current_data(str(directory / "data-0000.h5"), molecules, properties)


@needs_hessian_nodes
@pytest.mark.parametrize("form", ["projected", "full"])
def test_scratch_training_adds_the_hessian_loss(tmp_path, form):
    from alframework.ml_interfaces.hippynn import interface as ml

    properties = PROJECTED if form == "projected" else FULL
    write_shards(tmp_path / "data", properties)
    keys = (dict(hvp_key="hvp", hvp_probe_key="hvp_probes") if form == "projected" else
            dict(hessian_key="hessian", hessian_random_probes=2))
    if form == "projected":
        write_shards(tmp_path / "test", properties, count=4, seed=8)
        keys["h5_test_dir"] = str(tmp_path / "test")
    member = tmp_path / "model-00"
    member.mkdir()
    ml.train_HIPNN_model(str(member), str(tmp_path / "data"), energy_key="energy", coordinates_key="coordinates",
                         species_key="species", force_key="forces", network_params=dict(TINY_NETWORK),
                         device_string="cpu", valid_size=0.25, test_size=0.25, plot_every=1000,
                         controller_options=dict(batch_size=4, eval_batch_size=4, max_epochs=2,
                                                 termination_patience=10, fraction_train_eval=1.0), **keys)
    modules = compat.checkpoints().load_saved_tensors(str(member / "experiment_structure.pt"),
                                                      str(member / "best_model.pt"),
                                                      map_location="cpu")[0]["training_modules"]
    training = hessian.hessian_training(dict(keys, force_key="forces"))
    hessian.check_checkpoint(modules, training, 2)
    if form == "full":
        with pytest.raises(ValueError, match="probe count"):
            hessian.check_checkpoint(modules, dict(training, hessian_random_probes=1), None)
    log = (member / "training_log.txt").read_text()
    assert "HVPMAE" in log and "HVPRMSE" in log


@needs_hessian_nodes
def test_fine_tuning_adds_the_hessian_loss_to_a_checkpoint_without_one(tmp_path):
    from alframework.ml_interfaces import fine_tuning
    from alframework.ml_interfaces.fine_tuning.hippynn import HippynnFineTuner
    from tests.helpers.hippynn import train_cpu_ensemble

    train_cpu_ensemble(tmp_path / "ensemble")
    write_shards(tmp_path / "data", PROJECTED)
    block = dict(adapter="alframework.ml_interfaces.fine_tuning.hippynn.HippynnFineTuner",
                 foundation_model=str(tmp_path / "ensemble"), E0s="foundation", device="cpu", learning_rate=1e-3,
                 controller_options={"max_epochs": 2, "batch_size": 4, "eval_batch_size": 4,
                                     "termination_patience": 10, "fraction_train_eval": 1.0},
                 hvp_key="hvp", hvp_probe_key="hvp_probes",
                 ntk={"sketch_dim": 8, "rows": ["energy", "forces", "hessian"], "hessian_scale": 0.5})
    tuner = HippynnFineTuner(fine_tuning.fine_tune_settings({"fine_tune": block}))
    member = tmp_path / "tuned" / "model-00"
    assert fine_tuning.fine_tune_member(tuner.settings, [str(tmp_path / "data" / "data-0000.h5")], member, 0, "cpu")
    log = (member / "training_log.txt").read_text()
    assert "HVPMAE" in log and "hvp_probe_0" in log
    modules = compat.checkpoints().load_saved_tensors(str(member / "experiment_structure.pt"),
                                                      str(member / "best_model.pt"),
                                                      map_location="cpu")[0]["training_modules"]
    training = hessian.hessian_training(tuner.settings)
    hessian.check_checkpoint(modules, training, 2)
    with pytest.raises(ValueError, match="probe count"):
        hessian.with_hessian_losses(modules, training, 3, "forces")
    with pytest.raises(ValueError, match="Hessian loss"):
        hessian.check_checkpoint(modules, None, None)
    # The basis fit adds the Hessian rows the recorded training frames supervised, and picks add them too.
    from alframework.ml_interfaces.hippynn.ntk_basis import load_hippynn_ground_state_ntk

    evaluator = load_hippynn_ground_state_ntk(member.parent, "cpu", hippynn_kernel=False, pick_hessian_probes=2)
    assert evaluator.estimator.hessian_label == {"form": "projected", "probes": 2}
    assert evaluator.ntk_pick_kinds == ("energy", "forces", "hessian")
    assert evaluator.estimator.posterior.counts["hessian"] > 0
    # MD evaluates energies and forces without the probe inputs the Hessian loss added.
    water = quadratic_frames(2)[1][0]
    energies, forces = evaluator.evaluate(torch.tensor(water.numbers), torch.tensor(water.positions),
                                          torch.zeros(1, 3, 3), torch.tensor(water.pbc), [len(water)])
    assert forces.shape == (1, 3, 3) and torch.isfinite(energies).all()


def test_hippynn_fine_tuning_allows_hessian_basis_rows_only_with_hessian_labels(tmp_path):
    from alframework.ml_interfaces import fine_tuning
    from alframework.ml_interfaces.fine_tuning.hippynn import HippynnFineTuner

    block = dict(adapter="alframework.ml_interfaces.fine_tuning.hippynn.HippynnFineTuner",
                 foundation_model=str(tmp_path), E0s="foundation",
                 ntk={"rows": ["energy", "forces", "hessian"], "hessian_scale": 0.5})
    with pytest.raises(ValueError, match="doesn't train on Hessian labels"):
        HippynnFineTuner(fine_tuning.fine_tune_settings({"fine_tune": block}))

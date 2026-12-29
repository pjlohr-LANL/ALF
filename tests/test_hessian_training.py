"""HIPPYNN Hessian labels, array preparation and loss accounting in training and checkpoint selection."""

import numpy as np
import pytest
from ase import Atoms

from alframework.qm_interfaces import hessian_labels
from alframework.tools.data_shards import store_current_data
from alframework.tools.molecules import MoleculesObject

torch = pytest.importorskip("torch")
pytest.importorskip("hippynn")

from alframework.ml_interfaces.hippynn import compat, hessian  # noqa: E402
from tests.helpers.hippynn import TINY_NETWORK, has_hessian_nodes  # noqa: E402

GROUND = {"energy": ["energy", "system", 1.0], "forces": ["forces", "atomic", 1.0]}
FULL = {**GROUND, "hessian": ["hessian", "atomic_matrix", 1.0]}
PROJECTED = {**GROUND, "hvp": ["hvp", "atomic", 1.0], "hvp_probes": ["hvp_probes", "atomic", 1.0]}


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
    ({"force_key": "forces", "hessian_key": "h", "hvp_mae_loss_weight": 0, "hvp_rmse_loss_weight": 0},
     "hvp_mae_loss_weight.*hvp_rmse_loss_weight.*positive"),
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


@pytest.mark.science
@pytest.mark.parametrize("dtype", [torch.float16, torch.int32])
def test_imported_hessians_use_the_training_precision_for_products(dtype):
    from types import SimpleNamespace
    from alframework.ml_interfaces.hippynn.interface import _prepare_ground_targets

    matrix = torch.diag(torch.arange(1, 7, dtype=dtype)).reshape(1, 2, 3, 2, 3)
    arrays = {"species": torch.tensor([[1, 6]]), "H": matrix}
    database = SimpleNamespace(arr_dict=arrays, species_key="species", stress_key=None, inputs=["H"], targets=[])
    _prepare_ground_targets(database, "energy", None, dict(form="full", hessian_key="H"), None)
    # The HIPPYNN product multiplies the matrix by a direction in the coordinates' precision.
    direction = torch.tensor([[[1.], [-1.], [2.], [-2.], [3.], [-3.]]], dtype=torch.float32)
    torch.testing.assert_close(torch.bmm(arrays["H"], direction).flatten(),
                               torch.tensor([1., -2., 6., -8., 15., -18.], dtype=torch.float32))


@pytest.mark.parametrize("key", ["hessian", "hvp", "hvp_probes"])
def test_hessian_shards_cannot_mix_complex_labels_into_training_or_test_data(tmp_path, key):
    import h5py
    settings = (dict(form="full", hessian_key="hessian", hvp_key=None, hvp_probe_key=None) if key == "hessian"
                else dict(form="projected", hessian_key=None, hvp_key="hvp", hvp_probe_key="hvp_probes"))
    directory = tmp_path / "holdout"
    write_shards(directory, FULL if key == "hessian" else PROJECTED, count=2)
    with h5py.File(directory / "data-0000.h5", "a") as handle:
        group = next(iter(handle.values()))
        values = group[key][:] + 1j
        del group[key]
        group[key] = values
    with pytest.raises(ValueError, match=f"data-0000.h5.*{key}.*real"):
        hessian.check_shards(settings, [], directory)


@pytest.mark.parametrize("key,value", [("hessian", 1e50), ("hvp", np.nan), ("hvp_probes", np.inf)])
def test_hessian_labels_must_stay_finite_in_the_training_dtype(key, value):
    from types import SimpleNamespace
    from alframework.ml_interfaces.hippynn.interface import _prepare_ground_targets

    arrays = {"species": torch.ones(2, 2), "hessian": torch.zeros(2, 2, 3, 2, 3, dtype=torch.float64),
              "hvp": torch.ones(2, 2, 2, 3, dtype=torch.float64), "hvp_probes": torch.ones(2, 2, 2, 3)}
    arrays[key][-1].flatten()[-1] = value
    settings = (dict(form="full", hessian_key="hessian") if key == "hessian"
                else dict(form="projected", hvp_key="hvp", hvp_probe_key="hvp_probes"))
    database = SimpleNamespace(arr_dict=arrays, species_key="species", stress_key=None, inputs=[], targets=[])
    with pytest.raises(ValueError, match=f"{key}.*finite"):
        _prepare_ground_targets(database, "energy", None, settings, 2)


def test_hessian_checks_apply_to_each_frame_and_probe_separately():
    matrices = torch.stack((1e10 * torch.eye(6), torch.eye(6)))
    matrices[1, 0, 1] = 0.1
    with pytest.raises(ValueError, match="H.*symmetric"):
        hessian.prepare_arrays({"H": matrices.reshape(2, 2, 3, 2, 3)}, dict(form="full", hessian_key="H"), None)
    directions = torch.ones(2, 3, 2, 3)
    directions[1, :, 1] = 0
    settings = dict(form="projected", hvp_key="Hv", hvp_probe_key="directions")
    with pytest.raises(ValueError, match="directions.*nonzero"):
        hessian.prepare_arrays({"Hv": torch.zeros_like(directions), "directions": directions}, settings, 2)


@pytest.mark.parametrize("name", ["hvp_0", "hvp_probes_1"])
def test_projected_columns_cannot_overwrite_force_labels(name):
    training = dict(form="projected", hvp_key="hvp", hvp_probe_key="hvp_probes")
    arrays = {"hvp": torch.ones(1, 2, 2, 3), "hvp_probes": torch.zeros(1, 2, 2, 3), name: torch.full((1, 2, 3), 7.)}
    with pytest.raises(ValueError, match=name):
        hessian.prepare_arrays(arrays, training, 2)
    assert set(arrays) == {"hvp", "hvp_probes", name}
    assert (arrays[name] == 7).all()


def test_projected_targets_follow_declared_roles_and_units(tmp_path, monkeypatch):
    from alframework.ml_interfaces.hippynn.interface import validate_ground_state_training_config
    monkeypatch.setattr(compat, "hessian_nodes", lambda: None)
    settings = dict(hvp_key="hvp", hvp_probe_key="hvp_probes", force_key="forces")
    master = dict(properties_list=PROJECTED)
    validate_ground_state_training_config(settings, master)
    with pytest.raises(ValueError, match="hvp_0"):
        validate_ground_state_training_config(dict(settings, force_key="hvp_0"),
                                              dict(properties_list=dict(PROJECTED, forces=["hvp_0", "atomic", 1.0])))
    with pytest.raises(ValueError, match="properties_list"):
        validate_ground_state_training_config(dict(settings, hvp_key="hvp_probes", hvp_probe_key="hvp"), master)
    with pytest.raises(ValueError, match="distinct"):
        validate_ground_state_training_config(dict(settings, hvp_key="hvp_probes"), master)
    for name in ("hvp", "hvp_probes"):
        with pytest.raises(ValueError, match="label_units"):
            validate_ground_state_training_config(settings, dict(master, label_units={name: "eV"}))

    write_shards(tmp_path / "data", PROJECTED)
    pending = dict(master, hessian_probes={"count": 3})
    with pytest.raises(ValueError, match=r"hessian_probes.count.*3.*2"):
        hessian.validate_targets(settings, pending, tmp_path / "data")
    assert hessian.validate_targets(settings, pending)[1] == 3
    with pytest.raises(ValueError, match="hvp_2"):
        hessian.validate_targets(settings, dict(pending, properties_list=dict(
            PROJECTED, forces=["hvp_2", "atomic", 1.0])))
    swapped = dict(settings, hvp_key="hvp_probes", hvp_probe_key="hvp")
    with pytest.raises(ValueError, match="properties_list"):
        hessian.validate_targets(swapped, {}, tmp_path / "data")
    import h5py
    with h5py.File(tmp_path / "data" / "data-0000.h5", "a") as handle:
        handle.attrs["alf_label_units"] = '{"hvp": "eV"}'
    with pytest.raises(ValueError, match="eV/Å²"):
        hessian.validate_targets(settings, {}, tmp_path / "data")
    write_shards(tmp_path / "conflict", dict(PROJECTED, forces=["hvp_probes_1", "atomic", 1.0]), count=2)
    with pytest.raises(ValueError, match="hvp_probes_1"):
        hessian.validate_targets(dict(settings, force_key="hvp_probes_1"), {}, tmp_path / "conflict")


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


def write_shards(directory, properties, count=16, seed=0, probes=2, *, schema=True):
    directory.mkdir()
    molecules = []
    for index, (atoms, energy, forces, K) in enumerate(quadratic_frames(count, seed)):
        molecule = MoleculesObject(atoms, f"mol-{seed:04d}-{index:010d}")
        molecule.store_results({"energy": energy, "forces": forces, **hessian_labels.labels_from_hessian(
            K, properties, {"hessian_probes": {"count": probes, "seed": 1}}, molecule.get_moleculeid())})
        molecule.set_converged_flag(True)
        molecules.append(molecule)
    store_current_data(str(directory / "data-0000.h5"), molecules, properties)
    if not schema:
        import h5py
        from alframework.tools.label_hdf5 import PROPERTY_SCHEMA
        with h5py.File(directory / "data-0000.h5", "a") as handle:
            del handle.attrs[PROPERTY_SCHEMA]


def hessian_loss_graph(training):
    """A tiny double-precision HIPPYNN model with only the Hessian loss, its data keys and its energy graph."""
    from hippynn.experiment.assembly import assemble_for_training
    from hippynn.graphs import inputs, networks, physics, targets

    torch.manual_seed(3)
    species, positions = inputs.SpeciesNode(db_name="species"), inputs.PositionsNode(db_name="coordinates")
    network = networks.Hipnn("hipnn", (species, positions), module_kwargs=dict(TINY_NETWORK))
    energy = targets.HEnergyNode("energy", network).system_energy
    force = physics.GradientNode("forces", (energy, positions), sign=-1)
    loss, validation = hessian.loss_terms(force, positions, training, 2)
    modules, info = assemble_for_training(loss, validation)
    modules.model.double()
    modules.loss.double()
    return modules, info, (species, positions, energy)


@pytest.mark.slow
@pytest.mark.real_model
@pytest.mark.hippynn_only
@pytest.mark.science
@needs_hessian_nodes
@pytest.mark.parametrize("rmse_weight", [0., 0.1])
def test_an_exact_hessian_product_has_finite_gradients_even_with_zero_rmse_weight(rmse_weight):
    training = hessian.hessian_training(dict(force_key="forces", hvp_key="hvp", hvp_probe_key="probes",
                                             hvp_rmse_loss_weight=rmse_weight))
    modules, info, _ = hessian_loss_graph(training)
    batch = dict(species=torch.tensor([[1, 1]]),
                 coordinates=torch.tensor([[[0., 0., 0.], [.7, 0., 0.]]], dtype=torch.float64))
    for i in range(2):
        batch[f"probes_{i}"] = torch.randn(1, 2, 3, dtype=torch.float64)
    predictions = modules.model(*(batch[key] for key in info["inputs"]))
    outputs = {node.name: value for node, value in zip(modules.model.nodes_to_compute, predictions, strict=True)}
    # The first product is exact. Only one of the second product's six components differs by one.
    for i in range(2):
        batch[f"hvp_{i}"] = outputs[f"node_hvp_{i}.hvp"].detach().clone()
    batch["hvp_1"][0, 0, 0] += 1.
    [loss] = modules.loss(*predictions, *(batch[key] for key in info["targets"]))
    assert loss.item() == pytest.approx((0.1 / 6 + rmse_weight / np.sqrt(6)) / 2)
    loss.backward()
    gradients = torch.cat([p.grad.flatten() for p in modules.model.parameters() if p.grad is not None])
    assert torch.isfinite(gradients).all() and gradients.abs().max() > 0


@pytest.mark.real_model
@pytest.mark.hippynn_only
@needs_hessian_nodes
def test_hessian_fine_tuning_refuses_a_checkpoint_with_unit_directions(monkeypatch):
    from hippynn.layers.physics import HVPVector
    from alframework.ml_interfaces.hippynn import hessian_directions

    training = hessian.hessian_training(dict(force_key="forces", hessian_key="hessian"))
    with monkeypatch.context() as patch:
        patch.setattr(hessian_directions, "GaussianDirections", HVPVector)
        modules, _, _ = hessian_loss_graph(training)
    with pytest.raises(ValueError, match="Gaussian.*without a Hessian loss"):
        hessian.with_hessian_losses(modules, training, None, "forces")


@pytest.mark.slow
@pytest.mark.real_model
@pytest.mark.hippynn_only
@pytest.mark.science
@needs_hessian_nodes
@pytest.mark.parametrize("form", ["projected", "full"])
def test_hessian_loss_is_zero_for_the_models_own_labels_and_has_one_scale(form):
    """Stored in either form, a model's own Hessians give no loss, and adding 2 eV/Å² to the diagonal gives errors of
    2·v along a Gaussian direction v: an RMSE of 2 and an MAE of 2·√(2/π), whatever the form and number of atoms."""
    from hippynn.graphs import GraphModule

    keys = dict(hvp_key="hvp", hvp_probe_key="hvp_probes") if form == "projected" else dict(
        hessian_key="hessian", hessian_random_probes=2)
    training = hessian.hessian_training(dict(keys, force_key="forces"))
    modules, info, (species, positions, energy) = hessian_loss_graph(training)
    graph = GraphModule((species, positions), (energy,))
    frames = [atoms for atoms, *_ in quadratic_frames(40)]
    own = [torch.autograd.functional.hessian(lambda x: graph(torch.tensor(atoms.numbers)[None], x[None])[0].sum(),
                                             torch.tensor(atoms.positions)).numpy() for atoms in frames]
    assert max(abs(matrix).max() for matrix in own) > 0.01

    def losses(shift):
        arrays = {"species": np.zeros((40, 3), dtype=int), "coordinates": np.zeros((40, 3, 3))}
        shapes = ({"hessian": (40, 3, 3, 3, 3)} if form == "full" else
                  {"hvp": (40, 3, 2, 3), "hvp_probes": (40, 3, 2, 3)})
        arrays.update({key: np.zeros(shape) for key, shape in shapes.items()})
        for index, (atoms, matrix) in enumerate(zip(frames, own, strict=True)):
            n = len(atoms)
            arrays["species"][index, :n], arrays["coordinates"][index, :n] = atoms.numbers, atoms.positions
            labels = hessian_labels.labels_from_hessian(
                matrix.reshape(3 * n, 3 * n) + shift * np.eye(3 * n), FULL if form == "full" else PROJECTED,
                {"hessian_probes": {"count": 2, "seed": 1}}, f"mol-{index}")
            for key, value in labels.items():
                arrays[key][(index, slice(n), slice(None), slice(n)) if key == "hessian" else (index, slice(n))] = value
        arrays = {key: torch.tensor(value) for key, value in arrays.items()}
        hessian.prepare_arrays(arrays, training, 2)
        predictions = modules.model(*(arrays[key] for key in info["inputs"]))
        values = modules.evaluator.loss(*(value.detach() for value in predictions),
                                        *(arrays[key] for key in info["targets"]))
        return {name: float(value) for name, value in zip(modules.evaluator.loss_names, values, strict=True)}

    assert losses(0.0) == pytest.approx({"HVPMAE": 0.0, "HVPRMSE": 0.0}, abs=1e-10)
    # About 600 Gaussian components: the sampled values lie within a few percent. Unit directions would give 0.7.
    assert losses(2.0) == pytest.approx({"HVPMAE": 2 * np.sqrt(2 / np.pi), "HVPRMSE": 2.0}, rel=0.15)


@pytest.mark.slow
@pytest.mark.real_model
@pytest.mark.hippynn_only
@needs_hessian_nodes
def test_hessian_loss_is_added_to_a_model_with_charges(trained_charge_ensemble):
    """Its two networks share the name HIPNN, as do the L2 norms its validation losses read."""
    from hippynn.graphs import get_subgraph
    from hippynn.graphs.nodes.base.base import LossPredNode

    structure, _ = compat.load_saved_tensors(str(trained_charge_ensemble / "model-00" / "experiment_structure.pt"),
                                             str(trained_charge_ensemble / "model-00" / "best_model.pt"),
                                             map_location="cpu")
    source = structure["training_modules"]

    def readers(norm):
        """The names that tell apart the network whose norm this is."""
        [network] = norm.parents
        return {child.name for child in network.children if not child.name.startswith("L^P")}

    read = [node.origin_node for node in get_subgraph(source.evaluator.loss.nodes_to_compute)
            if isinstance(node, LossPredNode)]
    norms = [node for node in read if node.name.startswith("L^P")]
    assert len(norms) == 2 and readers(norms[0]) != readers(norms[1])
    originals = hessian._originals(read, source.model)
    model_nodes = set(get_subgraph(source.model.nodes_to_compute))
    for norm in norms:
        assert originals[norm] in model_nodes and norm not in model_nodes
        assert readers(originals[norm]) >= readers(norm)

    training = hessian.hessian_training(dict(force_key="forces", hvp_key="hvp", hvp_probe_key="hvp_probes"))
    modules, info = hessian.with_hessian_losses(source, training, 2, "forces")
    assert {"HVPMAE", "HVPRMSE", "ChargeMAE", "Loss-Error"} <= set(modules.evaluator.loss_names)
    assert {"hvp_probes_0", "hvp_probes_1"} <= set(info["inputs"])


@pytest.mark.slow
@pytest.mark.real_model
@pytest.mark.hippynn_only
@needs_hessian_nodes
@pytest.mark.parametrize("form", ["projected", "full"])
def test_scratch_training_adds_the_hessian_loss(tmp_path, form):
    import json
    from alframework.ml_interfaces.fine_tuning.hippynn import HippynnFineTuner
    from alframework.ml_interfaces.hippynn import interface as ml

    # A long chain of loss additions used to hit the recursion limit while copying the validation graph.
    probes = 16
    properties = PROJECTED if form == "projected" else FULL
    write_shards(tmp_path / "data", properties, probes=probes)
    keys = (dict(hvp_key="hvp", hvp_probe_key="hvp_probes") if form == "projected" else
            dict(hessian_key="hessian", hessian_random_probes=probes))
    if form == "projected":
        write_shards(tmp_path / "test", properties, count=4, seed=8, probes=probes, schema=False)
        keys["h5_test_dir"] = str(tmp_path / "test")
    member = tmp_path / "model-00"
    member.mkdir()
    ml.train_HIPNN_model(str(member), str(tmp_path / "data"), energy_key="energy", coordinates_key="coordinates",
                         species_key="species", force_key="forces", network_params=dict(TINY_NETWORK),
                         hvp_mae_loss_weight=0.25, hvp_rmse_loss_weight=0.,
                         training_selection={"method": "random", "max_structures": 6},
                         record_ntk_training_split=True,
                         device_string="cpu", valid_size=0.25, test_size=0.25, plot_every=1000,
                         controller_options=dict(batch_size=4, eval_batch_size=4, max_epochs=2,
                                                 termination_patience=10, fraction_train_eval=1.0), **keys)
    restored = compat.load_checkpoint(str(member / "experiment_structure.pt"), str(member / "best_checkpoint.pt"),
                                      map_location="cpu", restart_db=True)["database"]
    manifest = json.loads((member / "ntk_training_split.json").read_text())
    selection = json.loads((member / "training_selection.json").read_text())
    assert manifest["files"] == selection["files"]
    assert manifest["training_structure_count"] == len(restored.splits["train"]["indices"]) == 6
    assert len(restored.splits["test"]["indices"]) == 4
    for name in ("train", "valid", "test"):
        split = restored.splits[name]
        if form == "projected":
            for i in range(probes):
                assert split[f"hvp_{i}"].shape == split[f"hvp_probes_{i}"].shape == split["coordinates"].shape
        else:
            size = 3 * split["species"].shape[1]
            assert split["hessian"].shape == (len(split["indices"]), size, size)
    modules = compat.checkpoints().load_saved_tensors(str(member / "experiment_structure.pt"),
                                                      str(member / "best_model.pt"),
                                                      map_location="cpu")[0]["training_modules"]
    training = hessian.hessian_training(dict(keys, force_key="forces"))
    hessian.check_checkpoint(modules, training, probes)
    with pytest.raises(ValueError, match=r"fine_tune\.hvp_mae_loss_weight.*0\.5.*0\.25"):
        hessian.with_hessian_losses(modules, dict(training, hvp_mae_loss_weight=0.5), probes, "forces")
    # Unspecified weights inherit the source loss, including nondefault and disabled terms.
    options = dict(keys, foundation_model=str(member), E0s="foundation")
    master = dict(properties_list=properties, h5_dir=str(tmp_path / "data"))
    HippynnFineTuner(options).validate(master)
    HippynnFineTuner(dict(options, hvp_mae_loss_weight=0.25, hvp_rmse_loss_weight=0.)).validate(master)
    for key in ("hvp_mae_loss_weight", "hvp_rmse_loss_weight"):
        with pytest.raises(ValueError, match=rf"fine_tune\.{key}.*0\.1.*checkpoint"):
            HippynnFineTuner(dict(options, **{key: 0.1})).validate(master)
    if form == "full":
        with pytest.raises(ValueError, match="probe count"):
            hessian.check_checkpoint(modules, dict(training, hessian_random_probes=1), None)
    else:
        # Legacy projected losses have no record of the weights or protection against exact-fit NaN gradients.
        from hippynn.graphs import get_subgraph

        [record] = [node for node in get_subgraph(modules.loss.nodes_to_compute) if hasattr(node, "_alf_hvp_weights")]
        del record._alf_hvp_weights
        with pytest.raises(ValueError, match="Cannot verify.*without a Hessian loss"):
            hessian.check_checkpoint(modules, training, probes)
    log = (member / "training_log.txt").read_text()
    assert "HVPMAE" in log and "HVPRMSE" in log


@pytest.mark.slow
@pytest.mark.real_model
@pytest.mark.hippynn_only
@pytest.mark.science
@needs_hessian_nodes
def test_fine_tuning_adds_the_hessian_loss_to_a_checkpoint_without_one(tmp_path):
    from alframework.ml_interfaces import fine_tuning
    from alframework.ml_interfaces.fine_tuning.hippynn import HippynnFineTuner
    from tests.helpers.hippynn import train_tiny_member

    source = train_tiny_member(tmp_path / "ensemble", epochs=1)
    write_shards(tmp_path / "data", PROJECTED)
    block = dict(adapter="alframework.ml_interfaces.fine_tuning.hippynn.HippynnFineTuner",
                 foundation_model=str(source), E0s="foundation", device="cpu", learning_rate=1e-3,
                 controller_options={"max_epochs": 2, "batch_size": 4, "eval_batch_size": 4,
                                     "termination_patience": 10, "fraction_train_eval": 1.0},
                 hvp_key="hvp", hvp_probe_key="hvp_probes",
                 ntk={"sketch_dim": 8, "rows": ["energy", "forces", "hessian"], "hessian_scale": 0.5})
    tuner = HippynnFineTuner(fine_tuning.fine_tune_settings({"fine_tune": block}))
    member = tmp_path / "tuned" / "model-00"
    assert fine_tuning.fine_tune_member(tuner.settings, [str(tmp_path / "data" / "data-0000.h5")], member, 0, "cpu")
    log = (member / "training_log.txt").read_text()
    assert "HVPMAE" in log and "hvp_probe_0" in log
    structure, _ = compat.checkpoints().load_saved_tensors(str(member / "experiment_structure.pt"),
                                                           str(member / "best_model.pt"), map_location="cpu")
    modules = structure["training_modules"]
    # Zero probes give zero predicted products. Residuals of 2 and 6 on the two directions average to 4.
    # Large residuals on the third, padded atom must not enter the losses.
    batch = dict(species=torch.tensor([[1, 1, 0]]),
                 coordinates=torch.tensor([[[0., 0., 0.], [.74, 0., 0.], [0., 0., 0.]]]),
                 energy=torch.zeros(1), energyperatom=torch.zeros(1), forces=torch.zeros(1, 3, 3))
    for index, residual in enumerate((2., 6.)):
        batch[f"hvp_probes_{index}"] = torch.zeros(1, 3, 3)
        batch[f"hvp_{index}"] = torch.full((1, 3, 3), residual)
        batch[f"hvp_{index}"][:, 2] = 100.
    info = modules.evaluator.db_info
    predictions = modules.model(*(batch[key] for key in info["inputs"]))
    args = [*predictions, *(batch[key] for key in info["targets"])]
    metrics = dict(zip(modules.evaluator.loss_names, modules.evaluator.loss(*args), strict=True))
    assert metrics["HVPMAE"].item() == pytest.approx(4.)
    assert metrics["HVPRMSE"].item() == pytest.approx(4.)
    assert structure["controller"].stopping_key == "Loss-Error"
    [objective] = modules.loss(*args)
    torch.testing.assert_close(metrics["Loss"], objective)
    torch.testing.assert_close(metrics["Loss-Error"] + metrics["Loss-Regularization"], objective)
    # Removing both HVP residuals removes 0.1 × 4 + 0.1 × 4 from the default stopping metric.
    batch["hvp_0"].zero_()
    batch["hvp_1"].zero_()
    baseline = modules.evaluator.loss(*args)[modules.evaluator.loss_names.index("Loss-Error")]
    torch.testing.assert_close(metrics["Loss-Error"], baseline + 0.8)
    training = hessian.hessian_training(tuner.settings)
    hessian.check_checkpoint(modules, training, 2)
    # No shards yet. The first QM batch must already agree with the checkpoint.
    continued = HippynnFineTuner(fine_tuning.fine_tune_settings(
        {"fine_tune": dict(block, foundation_model=str(member))}))
    continued.validate(dict(properties_list=PROJECTED, hessian_probes={"count": 2}))
    with pytest.raises(ValueError, match="2 probes.*3"):
        continued.validate(dict(properties_list=PROJECTED, hessian_probes={"count": 3}))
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
    null_scale = dict(block, hessian_key="hessian", ntk=dict(block["ntk"], force_scale=None))
    with pytest.raises(ValueError, match=r"fine_tune\.ntk\.force_scale.*positive"):
        HippynnFineTuner(fine_tuning.fine_tune_settings({"fine_tune": null_scale}))
    block.update(hvp_key="hvp", hvp_probe_key="hvp_probes", hvp_mae_loss_weight=0., hvp_rmse_loss_weight=0.)
    with pytest.raises(ValueError, match="hvp_mae_loss_weight.*hvp_rmse_loss_weight.*positive"):
        HippynnFineTuner(fine_tuning.fine_tune_settings({"fine_tune": block}))


@pytest.mark.slow
@pytest.mark.science
@needs_hessian_nodes
@pytest.mark.parametrize("projected", [True, False])
def test_selected_fine_tuning_rows_replay_their_hessian_labels_and_external_holdout(tmp_path, trained_ensemble,
                                                                                   monkeypatch, projected):
    import pickle
    import hippynn.experiment
    from alframework.ml_interfaces import fine_tuning
    from alframework.ml_interfaces.fine_tuning.hippynn import fine_tune_hippynn_member

    labels, holdout = tmp_path / "data", tmp_path / "holdout"
    # Imported shards can have different numbers of atoms and no ALF property schema.
    properties = (dict(GROUND, hvp=["Hv", "atomic", 1.0], hvp_probes=["v", "atomic", 1.0]) if projected else
                  dict(GROUND, hessian=["H", "atomic_matrix", 1.0]))
    write_shards(labels, properties, schema=False)
    write_shards(holdout, properties, count=6, seed=9, schema=False)
    keys = dict(hvp_key="Hv", hvp_probe_key="v") if projected else dict(hessian_key="H")
    config = {"fine_tune": dict(adapter="alframework.ml_interfaces.fine_tuning.hippynn.HippynnFineTuner",
                                foundation_model=str(trained_ensemble), device="cpu", E0s="foundation",
                                h5_test_dir=str(holdout), **keys)}
    config["training_selection"] = {"method": "random", "max_structures": 10}
    tuner = fine_tuning.load_adapter(fine_tuning.fine_tune_settings(config))
    member = tmp_path / "copy"
    captured = []
    monkeypatch.setattr(hippynn.experiment, "setup_and_train", lambda database, **_: captured.append(database))
    fine_tune_hippynn_member(dict(source=str(tuner.source(0)), data=tuner.prepare_data(
        [str(labels / "data-0000.h5")], member), member_dir=str(member), seed=0, device="cpu", settings=tuner.settings))
    [database] = captured
    replay = pickle.loads(pickle.dumps(database.restarter)).attempt_restart()
    for split, count in (("train", 10), ("valid", 2), ("test", 6)):
        original, restored = database.splits[split], replay.splits[split]
        assert len(original["indices"]) == count
        columns = ("Hv_0", "Hv_1", "v_0", "v_1") if projected else ("H",)
        for key in ("indices", "coordinates", *columns):
            torch.testing.assert_close(restored[key], original[key])
    test = replay.splits["test"]
    assert set((test["species"] > 0).sum(1).tolist()) == {2, 3}
    if projected:
        for index in range(2):
            direction = test[f"v_{index}"]
            correction = 0.1 * direction.sum((1, 2), keepdim=True)
            expected = 2 * direction + correction * (test["species"] > 0).unsqueeze(-1)
            torch.testing.assert_close(test[f"Hv_{index}"], expected)
    else:
        mask = (test["species"] > 0).repeat_interleave(3, dim=1)
        expected = (2 * torch.eye(9) + 0.1) * mask[:, :, None] * mask[:, None, :]
        torch.testing.assert_close(test["H"], expected)

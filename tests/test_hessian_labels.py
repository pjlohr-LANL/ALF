"""Hessian labels: the stored forms, the labelers that give them natively, and finite differences of forces.

Stand-ins check ALF's bookkeeping: a quadratic labeler, whose central differences are exact, and known matrices for
storage, projection and the conversion of PySCF's. One small real PySCF Hessian runs, for the path ALF calls; it
checks shape and the stored forms, not accuracy.
"""

import h5py
import numpy as np
import pytest
from ase import Atoms

from alframework.qm_interfaces import hessian_labels
from alframework.qm_interfaces.finite_difference_hessian import (finite_difference_hessian_task,
                                                                 label_with_finite_differences,
                                                                 validate_finite_difference_config)
from alframework.testing import check_labeler_task
from alframework.tools.data_shards import store_current_data
from alframework.tools.label_arrays import assemble_label_arrays
from alframework.tools.label_validation import check_properties_list, validate_label
from alframework.tools.molecules import MoleculesObject
from tests.helpers import quadratic_labeler
from tests.helpers.ase_qm import translation_invariant

WATER = Atoms("OH2", positions=[[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0]])
GROUND = {"energy": ["energy", "system", 1.0], "forces": ["forces", "atomic", 1.0]}
FULL = {**GROUND, "hessian": ["hessian", "atomic_matrix", 1.0]}
PROJECTED = {**GROUND, "hvp": ["hvp", "atomic", 1.0], "hvp_probes": ["hvp_probes", "atomic", 1.0]}
PROBES = {"count": 3, "seed": 5}


def symmetric(n_atoms, seed=0):
    a = np.random.default_rng(seed).normal(size=(3 * n_atoms, 3 * n_atoms))
    return (a + a.T).reshape(n_atoms, 3, n_atoms, 3)


def labeled(results, name="mol-0000-0000000000", atoms=WATER):
    molecule = MoleculesObject(atoms.copy(), name)
    molecule.store_results({"energy": -1.0, "forces": np.zeros((len(atoms), 3)), **results})
    molecule.set_converged_flag(True)
    return molecule


# --- Stored forms -------------------------------------------------------------------------------------------

@pytest.mark.parametrize("properties, message", [
    ({**GROUND, "hvp": ["hvp", "atomic", 1.0]}, "needs both"),
    ({**FULL, "hvp": ["hvp", "atomic", 1.0], "hvp_probes": ["hvp_probes", "atomic", 1.0]}, "one form"),
    ({**GROUND, "hessian": ["hessian", "atomic", 1.0]}, "atomic_matrix"),
    ({**GROUND, "hessian": ["hessian", "atomic_matrix", 2.0]}, "forces multiplier"),
    ({**PROJECTED, "hvp_probes": ["hvp_probes", "atomic", 0.5]}, "multiplier is 1"),
    ({"energy": ["energy", "system", 1.0], "hessian": ["hessian", "atomic_matrix", 1.0]}, "one force entry"),
    ({"E0": GROUND["energy"], "F1": GROUND["forces"], "hessian": FULL["hessian"]}, "F1"),
])
def test_check_properties_list_refuses_hessian_entries_it_cannot_store(properties, message):
    with pytest.raises(ValueError, match=message):
        check_properties_list(properties)


def test_validate_label_checks_hessian_shapes():
    validate_label(labeled({"hessian": symmetric(3)}), FULL)
    with pytest.raises(ValueError, match="atoms, 3, atoms, 3"):
        validate_label(labeled({"hessian": np.zeros((9, 9))}), FULL)
    with pytest.raises(ValueError, match="same shape"):
        validate_label(labeled({"hvp": np.zeros((3, 2, 3)), "hvp_probes": np.zeros((3, 3, 3))}), PROJECTED)


@pytest.mark.parametrize("key", ["hessian", "hvp", "hvp_probes"])
def test_a_custom_labeler_cannot_store_complex_hessian_labels(tmp_path, key):
    properties = FULL if key == "hessian" else PROJECTED
    labels = hessian_labels.labels_from_hessian(symmetric(3), properties, {"hessian_probes": PROBES}, "mol")
    labels[key] = labels[key] + 1j
    path = tmp_path / "data.h5"
    with pytest.raises(ValueError, match=f"{key}.*real"):
        store_current_data(str(path), [labeled(labels)], properties)
    assert not path.exists()


def test_a_zero_product_is_valid_but_a_zero_probe_is_not():
    products = np.zeros((3, 2, 3))
    directions = np.ones_like(products)
    validate_label(labeled({"hvp": products, "hvp_probes": directions}), PROJECTED)
    directions[:, 1] = 0
    with pytest.raises(ValueError, match="hvp_probes.*nonzero"):
        validate_label(labeled({"hvp": products, "hvp_probes": directions}), PROJECTED)


def test_native_hessian_symmetry_is_checked_before_projection_and_at_storage():
    matrix = symmetric(3)
    matrix[0, 1, 1, 2] += 1.
    with pytest.raises(ValueError, match="symmetric"):
        hessian_labels.labels_from_hessian(matrix, PROJECTED, {"hessian_probes": PROBES}, "mol")
    with pytest.raises(ValueError, match="symmetric"):
        validate_label(labeled({"hessian": matrix}), FULL)


@pytest.mark.science
def test_store_current_data_reorders_both_atom_axes_of_a_full_hessian(tmp_path):
    hessian = symmetric(3)
    store_current_data(str(tmp_path / "data-0000.h5"), [labeled({"hessian": hessian})], FULL)
    order = np.argsort(WATER.numbers)  # H, H, O
    with h5py.File(tmp_path / "data-0000.h5") as handle:
        stored = handle["H02_O01/hessian"][0]
    np.testing.assert_allclose(stored, hessian[order][:, :, order])


def test_assemble_label_arrays_pads_both_atom_axes():
    small, large = np.ones((1, 2, 3, 2, 3)), np.full((1, 3, 3, 3, 3), 2.0)
    batches = [{"species": np.array([[1, 1]]), "coordinates": np.zeros((1, 2, 3)), "hessian": small},
               {"species": np.array([[1, 1, 8]]), "coordinates": np.zeros((1, 3, 3)), "hessian": large}]
    arrays = assemble_label_arrays(batches, {"species": 1, "coordinates": 1, "hessian": (1, 3)}, "species",
                                   "coordinates")
    assert arrays["hessian"].shape == (2, 3, 3, 3, 3)
    assert arrays["hessian"][0, :2, :, :2].min() == 1 and not arrays["hessian"][0, 2].any()
    assert not arrays["hessian"][0, :, :, 2].any()


# --- Native Hessians in either form -------------------------------------------------------------------------

@pytest.mark.science
def test_labels_from_hessian_stores_the_matrix_or_its_exact_products():
    hessian = symmetric(3)
    full = hessian_labels.labels_from_hessian(hessian, FULL, {}, "mol-1")
    np.testing.assert_allclose(full["hessian"], hessian)
    # MACE's calculator gives [3N, N, 3].
    np.testing.assert_allclose(
        hessian_labels.labels_from_hessian(hessian.reshape(9, 3, 3), FULL, {}, "mol-1")["hessian"], hessian)
    config = {"hessian_probes": PROBES}
    projected = hessian_labels.labels_from_hessian(hessian, PROJECTED, config, "mol-1")
    probes = hessian_labels.probes(PROBES, 3, "mol-1")
    assert projected["hvp"].shape == projected["hvp_probes"].shape == (3, 3, 3)
    np.testing.assert_allclose(projected["hvp_probes"], probes.transpose(1, 0, 2))
    expected = np.einsum("ij,kj->ki", hessian.reshape(9, 9), probes.reshape(3, 9)).reshape(3, 3, 3)
    np.testing.assert_allclose(projected["hvp"], expected.transpose(1, 0, 2))
    again = hessian_labels.labels_from_hessian(hessian, PROJECTED, config, "mol-1")
    other = hessian_labels.labels_from_hessian(hessian, PROJECTED, config, "mol-2")
    np.testing.assert_array_equal(again["hvp_probes"], projected["hvp_probes"])
    assert not np.allclose(other["hvp_probes"], projected["hvp_probes"])


@pytest.mark.parametrize("bad", [np.zeros((2, 2, 3, 3)), np.zeros(36), np.full((6, 6), np.nan), np.eye(6) * 1j])
def test_hessian_shape_is_checked_before_reshaping(bad):
    with pytest.raises(ValueError, match="finite Hessian"):
        hessian_labels.labels_from_hessian(bad, FULL, {}, "mol-1")


def test_teacher_requires_one_valid_hessian_per_structure():
    from types import SimpleNamespace
    from alframework.qm_interfaces.teacher_interface import _add_hessians
    for returned in ([], [np.eye(6)], [np.eye(9), np.eye(9)], [np.triu(np.ones((9, 9)))]):
        molecule = labeled({})
        teacher = SimpleNamespace(hessians=lambda atoms: returned, supports_charge_spin=False)
        _add_hessians(teacher, [molecule], FULL, {})
        assert not molecule.check_convergence()
        assert "Hessian" in molecule.get_metadata()["qm_error"]


def test_teacher_isolates_a_bad_hessian_and_keeps_the_other_labels(monkeypatch, tmp_path):
    from alframework.qm_interfaces import teacher_interface as teacher
    from tests.helpers.teachers import ScriptedTeacher

    def hessians(self, atoms_list):
        if any(len(atoms) == 2 for atoms in atoms_list):
            raise ValueError("No Hessian for this structure")
        return [symmetric(len(atoms)) for atoms in atoms_list]

    monkeypatch.setattr(ScriptedTeacher, "hessians", hessians, raising=False)
    checkpoint = tmp_path / "weights"
    checkpoint.write_bytes(b"test")
    config = {"teacher": {"checkpoint": str(checkpoint), "loader": "tests.helpers.teachers.load_scripted_teacher",
                          "device": "cpu"}}
    molecules = [MoleculesObject(WATER.copy(), "mol-1"), MoleculesObject(WATER[1:], "mol-2")]
    valid, failed = teacher.label_with_teacher(molecules, dict(config, hessian_probes=PROBES), PROJECTED)
    assert valid.check_convergence() and valid.get_results()["hvp"].shape == (3, 3, 3)
    assert not failed.check_convergence() and "No Hessian" in failed.get_metadata()["qm_error"]
    source = valid.get_metadata()["label_source"]
    assert source["form"] == "projected" and source["probes"] == PROBES
    assert source["units"]["hvp"] == "eV/Å²" and source["units"]["hvp_probes"] == "1"
    [plain] = teacher.label_with_teacher([MoleculesObject(WATER.copy(), "mol-3")], config, GROUND)
    unprojected = plain.get_metadata()["label_source"]
    assert "probes" not in unprojected and "hvp" not in unprojected["units"]


def test_teacher_and_pyscf_keep_provenance_with_probes(tmp_path):
    from alframework.qm_interfaces import teacher_interface as teacher, pyscf
    checkpoint = tmp_path / "weights"
    checkpoint.write_bytes(b"test")
    config = {"teacher": {"checkpoint": str(checkpoint), "loader": teacher.load_mace_teacher.__module__ +
                          ".load_mace_teacher"}, "hessian_probes": PROBES}
    record, _ = teacher.teacher_label_settings(config)
    assert record["teacher"]["checkpoint_sha256"] and record["hessian_probes"] == PROBES
    with pytest.raises(ValueError, match="finite_difference"):
        teacher.validate_teacher_config(config, {"properties_list": PROJECTED})
    record, _ = pyscf.pyscf_label_settings({"backend": "cpu", "energy_offset_eV": 2, "hessian_probes": PROBES})
    assert record["pyscf_method"] and record["energy_offset_eV"] == 2 and record["hessian_probes"] == PROBES
    with pytest.raises(ValueError, match="stress requires periodic"):
        pyscf.validate_pyscf_properties(dict(E0=GROUND["energy"], F0=GROUND["forces"], hessian=FULL["hessian"],
                                             stress=["stress", "system", 1.0]), nroots=0)


def test_probe_settings_are_required_for_products_and_refused_otherwise():
    assert hessian_labels.probe_settings({"hessian_probes": {"count": 4}}, PROJECTED) == {"count": 4, "seed": 0}
    with pytest.raises(ValueError, match="need QM_config.hessian_probes"):
        hessian_labels.probe_settings({}, PROJECTED)
    with pytest.raises(ValueError, match="stores none"):
        hessian_labels.probe_settings({"hessian_probes": PROBES}, FULL)
    assert hessian_labels.label_settings({"hessian_probes": {"count": 4}}) == (
        {"hessian_probes": {"count": 4, "seed": 0}}, {"hessian_probes"})
    for key, invalid in (("count", True), ("count", 0), ("seed", -1), ("seed", 0.1)):
        with pytest.raises(ValueError, match=f"QM_config.hessian_probes.{key}.*received {invalid}"):
            hessian_labels.probe_settings({"hessian_probes": {**PROBES, key: invalid}}, PROJECTED)


@pytest.mark.science
def test_ase_teacher_hessians_follow_the_electronic_state_even_at_identical_positions():
    from ase.calculators.calculator import Calculator
    from alframework.qm_interfaces.teacher_interface import AseTeacher, _add_hessians

    class StateCalculator(Calculator):
        implemented_properties = ["hessian"]

        def calculate(self, atoms=None, properties=("hessian",), system_changes=()):
            super().calculate(atoms, properties, system_changes)
            matrix = symmetric(len(atoms), seed=atoms.info["charge"])
            self.results["hessian"] = matrix.reshape(3 * len(atoms), -1)

        def get_hessian(self, atoms):
            return self.get_property("hessian", atoms)

    neutral, ion = labeled({}), labeled({}, "mol-0000-0000000001")
    ion.update_metadata({"charge": 1, "mult": 2})
    teacher = AseTeacher(StateCalculator(), "ase", supports_charge_spin=True)
    _add_hessians(teacher, [neutral, ion], FULL, {})
    np.testing.assert_allclose(neutral.get_results()["hessian"], symmetric(3, seed=0))
    np.testing.assert_allclose(ion.get_results()["hessian"], symmetric(3, seed=1))
    plain = labeled({})
    _add_hessians(AseTeacher(object(), "stand-in"), [plain], FULL, {})
    assert not plain.check_convergence() and "finite_difference" in plain.get_metadata()["qm_error"]


# --- Choosing a derivative -----------------------------------------------------------------------------------

@pytest.mark.parametrize("requested, available, projected, expected", [
    ("auto", {"native", "native_hvp"}, True, "native_hvp"),
    ("auto", {"native", "native_hvp"}, False, "native"),
    ("auto", {"native"}, True, "native"),
    ("native", {"native", "native_hvp"}, True, "native"),
    ("native_hvp", {"native_hvp"}, True, "native_hvp"),
])
def test_a_custom_qm_task_can_declare_its_configured_derivatives(monkeypatch, requested, available,
                                                               projected, expected):
    from alframework.tools.label_settings import task_settings
    from alframework.tools.tasks import alf_task

    def capabilities(config, properties):
        assert properties == (PROJECTED if projected else FULL)
        return available if config["supported"] else set()

    @alf_task("QM", hessian_methods=capabilities)
    def custom_task(molecule_object, QM_config, properties_list):
        pytest.fail("Choosing a derivative ran the labeler.")

    monkeypatch.setattr(quadratic_labeler, "custom_task", custom_task, raising=False)
    path = "tests.helpers.quadratic_labeler.custom_task"
    config = {"hessian": {"method": requested}, "supported": True}
    if projected:
        config["hessian_probes"] = PROBES
    if requested == "auto":
        config["hessian"]["finite_difference_step"] = 0.003
    assert hessian_labels.resolve_task(path, config, PROJECTED if projected else FULL) == path
    assert config["hessian"] == {"method": expected}
    assert "inner_task" not in config and "finite_difference" not in config
    record, _ = task_settings({"properties_list": PROJECTED if projected else FULL}, custom_task, config)
    assert record["hessian_method"] == expected
    if projected:
        assert record["hessian_probes"] == PROBES


@pytest.mark.parametrize("policy, properties, message", [
    (None, FULL, "QM_config.hessian"),
    ({"method": "autoo"}, FULL, "autoo"),
    ({"method": "auto", "step": 0.01}, FULL, "finite_difference_step"),
    ({"method": "auto"}, GROUND, "properties_list"),
    ({"method": "native_hvp"}, FULL, "hvp_probes"),
    ({"method": "native"}, FULL, "unsupported"),
    ({"method": "native_hvp"}, PROJECTED, "unsupported"),
    ({"method": "native", "finite_difference_step": 0.01}, FULL, "Remove"),
    ({"method": "auto"}, FULL, "finite_difference_step"),
    ({"method": "finite_difference", "finite_difference_step": True}, FULL, "positive"),
    ({"method": "auto", "finite_difference_step": 0}, FULL, "positive"),
])
def test_hessian_method_errors_are_caught_before_the_first_force_call(policy, properties, message):
    config = {"hessian": policy}
    if properties is PROJECTED:
        config["hessian_probes"] = PROBES
    with pytest.raises(ValueError, match=message):
        hessian_labels.resolve_task("tests.helpers.quadratic_labeler.single_task", config, properties)
    assert not quadratic_labeler.REFERENCE


def test_auto_does_not_hide_an_error_in_the_adapters_capability_check(monkeypatch):
    def invalid(config, properties):
        raise ValueError("Invalid backend setting")

    monkeypatch.setattr(quadratic_labeler.single_task, "hessian_methods", invalid, raising=False)
    config = {"hessian": {"method": "auto", "finite_difference_step": 0.001}}
    with pytest.raises(ValueError, match="Invalid backend setting"):
        hessian_labels.resolve_task("tests.helpers.quadratic_labeler.single_task", config, FULL)
    assert "inner_task" not in config


@pytest.mark.parametrize("policy", ["auto", "finite_difference"])
def test_configured_force_tasks_resolve_to_the_existing_displacement_wrapper(monkeypatch, policy):
    from alframework.tools.config import load_module_from_string
    from alframework.tools.capabilities import validate_task_config

    path = "tests.helpers.quadratic_labeler.batch_task"
    if policy == "finite_difference":
        monkeypatch.setattr(quadratic_labeler.batch_task, "hessian_methods",
                            lambda config, properties: {"native", "native_hvp"}, raising=False)
    config = {"hessian": {"method": policy, "finite_difference_step": 0.002}, "hessian_probes": PROBES}
    task = load_module_from_string(hessian_labels.resolve_task(path, config, PROJECTED))
    assert task is finite_difference_hessian_task
    assert config == {"inner_task": path, "finite_difference": {"step": 0.002}, "hessian_probes": PROBES}
    validate_task_config(task, config, {"properties_list": PROJECTED})
    frame = MoleculesObject(WATER.copy(), "mol-0000-0000000002")
    frame.store_results({"hessian": np.zeros((3, 3, 3, 3))})
    [label] = check_labeler_task(task, [frame], QM_config=config, properties_list=PROJECTED)
    assert label.check_convergence(), label.get_metadata()
    assert "hessian" not in label.get_results()
    source = label.get_metadata()["label_source"]
    assert source["hessian_method"] == "finite_difference" and source["step"] == 0.002
    assert quadratic_labeler.batch_task.sizes == [7]


def test_an_explicit_displacement_wrapper_cannot_be_wrapped_again():
    path = "alframework.qm_interfaces.finite_difference_hessian.finite_difference_hessian_task"
    config = fd_config("single_task")
    assert hessian_labels.resolve_task(path, config, FULL) == path
    with pytest.raises(ValueError, match="original QM_task"):
        hessian_labels.resolve_task(path, dict(config, hessian={"method": "auto"}), FULL)


def test_auto_checks_the_teacher_loader_without_loading_its_checkpoint(monkeypatch):
    from tests.helpers.teachers import load_scripted_teacher

    task = "alframework.qm_interfaces.teacher_interface.teacher_task"
    teacher = {"loader": "tests.helpers.teachers.load_scripted_teacher", "checkpoint": "weights"}
    settings = {"method": "auto", "finite_difference_step": 0.005}
    config = {"teacher": teacher, "hessian": settings}
    monkeypatch.setattr(load_scripted_teacher, "supports_hessian", True, raising=False)
    assert hessian_labels.resolve_task(task, config, FULL) == task
    assert config["hessian"] == {"method": "native"}
    monkeypatch.setattr(load_scripted_teacher, "supports_hessian", False)
    config = {"teacher": teacher, "hessian": settings}
    assert hessian_labels.resolve_task(task, config, FULL).endswith(".finite_difference_hessian_task")
    assert config["inner_task"] == task


# --- Finite differences -------------------------------------------------------------------------------------

def fd_config(inner, **extra):
    return {"inner_task": f"tests.helpers.quadratic_labeler.{inner}", "finite_difference": {"step": 0.01}, **extra}


@pytest.fixture(autouse=True)
def fresh_quadratic():
    quadratic_labeler.REFERENCE.clear()
    quadratic_labeler.FAIL_AT["x"] = None
    quadratic_labeler.batch_task.sizes.clear()


@pytest.mark.science
@pytest.mark.parametrize("inner", ["single_task", "batch_task"])
def test_finite_differences_of_a_quadratic_give_its_hessian_exactly(inner):
    frame = MoleculesObject(WATER.copy(), "mol-0000-0000000001")
    [molecule] = check_labeler_task(finite_difference_hessian_task, [frame], QM_config=fd_config(inner),
                                   properties_list=FULL)
    assert molecule.check_convergence(), molecule.get_metadata()
    assert molecule.get_moleculeid() == "mol-0000-0000000001"
    assert molecule.get_results()["energy"] == 0.0
    K = quadratic_labeler.stiffness(3).reshape(3, 3, 3, 3)
    np.testing.assert_allclose(molecule.get_results()["hessian"], K, atol=1e-9)
    assert molecule.get_metadata()["label_source"]["form"] == "full"
    if inner == "batch_task":
        assert quadratic_labeler.batch_task.sizes == [1 + 6 * 3]


@pytest.mark.science
def test_finite_differences_average_distinct_column_errors_before_checking_symmetry(monkeypatch):
    # For E = x y³ at the origin, displacing y gives Hxy = step² while displacing x gives Hyx = 0.
    def label(molecule_object, QM_config, properties_list):
        x, y, _ = molecule_object.get_atoms().positions[0]
        molecule_object.store_results({"energy": x * y**3, "forces": np.array([[-y**3, -3 * x * y**2, 0.]])})
        molecule_object.set_converged_flag(True)
        return molecule_object

    monkeypatch.setattr(quadratic_labeler, "single_task", label)
    config = fd_config("single_task")
    molecule = label_with_finite_differences(MoleculesObject(Atoms("H"), "mol-test"), config, FULL)
    assert molecule.check_convergence(), molecule.get_metadata()
    expected = np.zeros((3, 3))
    expected[0, 1] = expected[1, 0] = config["finite_difference"]["step"]**2 / 2
    np.testing.assert_allclose(molecule.get_results()["hessian"].reshape(3, 3), expected)


@pytest.mark.science
def test_finite_differences_along_probes_give_exact_products():
    config = fd_config("batch_task", hessian_probes=PROBES)
    molecule = label_with_finite_differences(MoleculesObject(WATER.copy(), "mol-0000-0000000002"), config, PROJECTED)
    assert molecule.check_convergence(), molecule.get_metadata()
    results = molecule.get_results()
    probes = results["hvp_probes"].transpose(1, 0, 2).reshape(3, -1)
    expected = (probes @ quadratic_labeler.stiffness(3)).reshape(3, 3, 3).transpose(1, 0, 2)
    np.testing.assert_allclose(results["hvp"], expected, atol=1e-9)
    assert quadratic_labeler.batch_task.sizes == [1 + 2 * 3]
    np.testing.assert_allclose(results["forces"], 0.0, atol=1e-12)


@pytest.mark.parametrize("problem", ["ID", "geometry", "mult", "charge"])
def test_finite_differences_reject_displacements_with_the_wrong_identity(monkeypatch, problem):
    def invalid_batch(molecule_objects, QM_config, properties_list):
        labeled = quadratic_labeler.batch_task(molecule_objects, QM_config, properties_list)
        if problem == "ID":
            labeled[0] = labeled[1]
        elif problem == "geometry":
            labeled[0].get_atoms().positions[0, 0] += 0.01
        elif problem == "mult":
            labeled[0].update_metadata({"mult": 3})
        else:
            labeled[0].get_atoms().info["charge"] = 2
        return labeled

    monkeypatch.setattr(quadratic_labeler, "invalid_batch", invalid_batch, raising=False)
    frame = MoleculesObject(WATER.copy(), "mol-test")
    frame.update_metadata({"mult": 1})
    frame.get_atoms().info["charge"] = 0
    result = label_with_finite_differences(frame, fd_config("invalid_batch"), FULL)
    assert not result.check_convergence()
    assert problem in result.get_metadata()["qm_error"]
    if problem in ("charge", "mult"):
        assert result.get_metadata()["qm_failed_stage"] == "atom-2-z-"
        assert "hessian" not in result.get_results()


def test_finite_differences_refuse_complex_forces_before_taking_differences(monkeypatch):
    def complex_forces(molecule_object, QM_config, properties_list):
        label = quadratic_labeler.single_task(molecule_object, QM_config, properties_list)
        label.get_results()["forces"] = label.get_results()["forces"] * (1 + 5j)
        return label

    monkeypatch.setattr(quadratic_labeler, "complex_forces", complex_forces, raising=False)
    frame = MoleculesObject(WATER.copy(), "mol-test")
    result = label_with_finite_differences(frame, fd_config("complex_forces"), FULL)
    assert not result.check_convergence()
    assert "real forces" in result.get_metadata()["qm_error"]


@pytest.mark.science
def test_finite_differences_accept_a_batch_task_without_properties_list(monkeypatch):
    from alframework.qm_interfaces import pyseqm_interface
    from alframework.qm_interfaces.finite_difference_hessian import finite_difference_label_settings

    def batch(molecule_objects, QM_config):
        assert QM_config == {"method": "test"}
        for molecule in molecule_objects:
            assert molecule.get_metadata()["charge"] == 1
            assert "label_source" not in molecule.get_metadata()
        return quadratic_labeler.batch_task(molecule_objects, QM_config, GROUND)

    monkeypatch.setattr(pyseqm_interface, "pyseqm_task", batch)
    config = dict(fd_config("batch_task"), inner_task="alframework.qm_interfaces.pyseqm_interface.pyseqm_task",
                  method="test")
    validate_finite_difference_config(config, {"properties_list": FULL})
    record, _ = finite_difference_label_settings(config)
    assert record["finite_difference_inner_task"] == config["inner_task"]
    frame = MoleculesObject(WATER.copy(), "mol-test")
    frame.update_metadata({"label_source": {"labeler": "previous"}, "charge": 1, "mult": 2})
    result = label_with_finite_differences(frame, config, FULL)
    assert result.check_convergence(), result.get_metadata()
    assert result.get_metadata()["label_source"]["inner_label_source"] == {"labeler": "quadratic"}
    np.testing.assert_allclose(result.get_results()["hessian"].reshape(9, 9), quadratic_labeler.stiffness(3))


def test_finite_differences_reject_short_batches_and_expose_the_original_exception():
    from alframework.qm_interfaces.finite_difference_hessian import _call
    from parsl.app.errors import wrap_error

    def batch(molecule_objects):
        return []

    with pytest.raises(ValueError, match="0 results"):
        _call(batch, [object()], {}, {}, {})

    @wrap_error
    def fails(molecule_objects):
        raise ValueError("bad force calculation")

    with pytest.raises(ValueError, match="bad force calculation"):
        _call(fails, [object()], {}, {}, {})


def test_a_failed_displacement_fails_the_label_and_names_it():
    config = fd_config("single_task", hessian_probes=PROBES)
    probes = hessian_labels.probes(PROBES, 3, "mol-0000-0000000003")
    quadratic_labeler.FAIL_AT["x"] = (-0.01 * probes[1]).reshape(-1)
    molecule = label_with_finite_differences(MoleculesObject(WATER.copy(), "mol-0000-0000000003"), config, PROJECTED)
    assert not molecule.check_convergence()
    assert molecule.get_metadata()["qm_failed_stage"] == "probe-1-"
    assert "stand-in failure" in molecule.get_metadata()["qm_error"]


@pytest.mark.parametrize("properties, jumped, named", [
    (PROJECTED, "probe-1+", "probe-1"), (FULL, "atom-2-y-", "atom-2-y"), (PROJECTED, None, "probe-")])
def test_finite_differences_refuse_a_converged_calculation_on_another_electronic_state(monkeypatch, properties, jumped,
                                                                                       named):
    # Another state's forces, on one displaced calculation or on the undisplaced one. All report convergence.
    def label(molecule_object, QM_config, properties_list):
        label = quadratic_labeler.single_task(molecule_object, QM_config, properties_list)
        name = "mol-test" if jumped is None else f"mol-test__{jumped}"
        if label.get_moleculeid() == name:
            label.get_results()["forces"][1, 0] += 0.3
        return label

    monkeypatch.setattr(quadratic_labeler, "jump", label, raising=False)
    config = fd_config("jump", **({"hessian_probes": PROBES} if properties is PROJECTED else {}))
    result = label_with_finite_differences(MoleculesObject(WATER.copy(), "mol-test"), config, properties)
    assert not result.check_convergence()
    assert named in result.get_metadata()["qm_error"] and "electronic state" in result.get_metadata()["qm_error"]
    assert not {"hessian", "hvp"} & set(result.get_results())


@pytest.mark.parametrize("jumped, named", [("probe-1+", "probe-1+"), ("probe-2-", "probe-2-"), ("center", "probe-")])
@pytest.mark.parametrize("units", [1., 27.211386])
@pytest.mark.parametrize("baseline", [0., -300000.])
def test_finite_differences_refuse_an_energy_jump_too_small_to_see_in_the_forces(monkeypatch, jumped, named, units,
                                                                                baseline):
    # The other state lies 0.05 eV away and its forces differ by 0.01 eV/Å. The labeler may work in other units.
    def label(molecule_object, QM_config, properties_list):
        label = quadratic_labeler.single_task(molecule_object, QM_config, properties_list)
        results = label.get_results()
        if label.get_moleculeid() == ("mol-test" if jumped == "center" else f"mol-test__{jumped}"):
            results["energy"] += offset
            results["forces"][1, 0] += offset / 5
        results.update(energy=(results["energy"] + baseline) / units, forces=results["forces"] / units)
        return label

    monkeypatch.setattr(quadratic_labeler, "jump", label, raising=False)
    config = fd_config("jump", hessian_probes=PROBES)
    properties = {**PROJECTED, "energy": ["energy", "system", units], "forces": ["forces", "atomic", units],
                  "hvp": ["hvp", "atomic", units]}
    offset = 0.
    result = label_with_finite_differences(MoleculesObject(WATER.copy(), "mol-test"), config, properties)
    assert result.check_convergence(), result.get_metadata()
    offset = 0.05
    result = label_with_finite_differences(MoleculesObject(WATER.copy(), "mol-test"), config, properties)
    assert not result.check_convergence()
    error = result.get_metadata()["qm_error"]
    assert f"energy at {named}" in error and "electronic state" in error
    assert "negative gradient" in error


@pytest.mark.science
def test_the_energy_jump_limit_uses_ten_percent_of_the_harmonic_displacement_energy():
    from alframework.qm_interfaces.finite_difference_hessian import check_energy_changes

    # At equilibrium a spring of 100 eV/Å² stores 0.5 eV at either end of a 0.1 Å displacement.
    d = np.array([[0.1, 0., 0.]])
    moves = [("center", None), ("x+", d), ("x-", -d)]
    forces = {"center": np.zeros_like(d), "x+": -100 * d, "x-": 100 * d}
    energies = {"center": 0., "x+": 0.549, "x-": 0.5}
    check_energy_changes(energies, forces, moves)
    with pytest.raises(ValueError, match="energy at x-"):
        check_energy_changes({**energies, "x-": 0.551}, forces, moves)


@pytest.mark.parametrize("stored", ["free_energy", "energy"])
def test_finite_differences_compare_forces_with_the_free_energy_of_smeared_occupations(monkeypatch, stored):
    # Forces are the negative gradient of the free energy. Extrapolation to zero smearing changes the energy.
    def label(molecule_object, QM_config, properties_list):
        label = quadratic_labeler.single_task(molecule_object, QM_config, GROUND)
        results = label.get_results()
        results["free_energy"] = results["energy"]
        results["energy"] += 5 * label.get_atoms().positions[0, 0]
        return label

    monkeypatch.setattr(quadratic_labeler, "smeared", label, raising=False)
    properties = {"forces": GROUND["forces"], "hessian": FULL["hessian"], stored: GROUND["energy"]}
    result = label_with_finite_differences(MoleculesObject(WATER.copy(), "mol-test"), fd_config("smeared"), properties)
    assert result.check_convergence(), result.get_metadata()


@pytest.mark.parametrize("precision", [None, "float32", "float64", "numpy64"])
def test_finite_differences_need_no_energy_and_allow_for_single_precision_totals(monkeypatch, precision):
    def label(molecule_object, QM_config, properties_list):
        label = quadratic_labeler.single_task(molecule_object, QM_config, GROUND)
        results = label.get_results()
        if "energy" in properties_list:
            # Heavy elements: single precision resolves this total to 1/32 eV, and it lies halfway between two values.
            results["energy"] = float(np.float32(results["energy"] - 281206 - 1 / 64))
            if precision == "numpy64":
                results["energy"] = np.float64(results["energy"])
            elif precision:
                label.get_metadata()["label_source"]["dtype"] = precision
        else:
            del results["energy"]
        return label

    monkeypatch.setattr(quadratic_labeler, "rounded", label, raising=False)
    for properties in (FULL, {key: FULL[key] for key in ("forces", "hessian")}):
        frame = MoleculesObject(WATER.copy(), "mol-test")
        result = label_with_finite_differences(frame, fd_config("rounded"), properties)
        if precision in ("float64", "numpy64") and "energy" in properties:
            assert not result.check_convergence()
            assert "energy at" in result.get_metadata()["qm_error"]
        else:
            assert result.check_convergence(), result.get_metadata()


@pytest.mark.science
@pytest.mark.parametrize("step", [0.005, 0.02])
def test_finite_differences_accept_the_anharmonicity_of_a_stiff_bond(monkeypatch, step):
    # A Morse bond as stiff as a triple bond, compressed, where the third derivative is largest.
    depth, width, length, distance = 9.8, 2.7, 1.1, 1.0

    def label(molecule_object, QM_config, properties_list):
        bond = np.subtract(*molecule_object.get_atoms().positions[::-1])
        r = np.linalg.norm(bond)
        decay = np.exp(-width * (r - length))
        pull = 2 * depth * width * decay * (1 - decay) * bond / r
        molecule_object.store_results({"energy": depth * (1 - decay)**2, "forces": np.array([pull, -pull])})
        molecule_object.set_converged_flag(True)
        return molecule_object

    monkeypatch.setattr(quadratic_labeler, "morse", label, raising=False)
    config = dict(fd_config("morse"), finite_difference={"step": step})
    frame = MoleculesObject(Atoms("N2", positions=[[0, 0, 0], [distance, 0, 0]]), "mol-test")
    result = label_with_finite_differences(frame, config, FULL)
    assert result.check_convergence(), result.get_metadata()
    decay = np.exp(-width * (distance - length))
    stretch = 2 * depth * width**2 * decay * (2 * decay - 1)
    np.testing.assert_allclose(result.get_results()["hessian"][0, 0, :, 0], [stretch, -stretch], rtol=0.01)


def test_finite_differences_accept_force_noise_on_an_atom_that_feels_no_force(monkeypatch):
    rng = np.random.default_rng(0)

    def label(molecule_object, QM_config, properties_list):
        molecule_object.store_results({"energy": 0., "forces": rng.normal(scale=1e-3, size=(1, 3))})
        molecule_object.set_converged_flag(True)
        return molecule_object

    monkeypatch.setattr(quadratic_labeler, "noise", label, raising=False)
    result = label_with_finite_differences(MoleculesObject(Atoms("He"), "mol-test"), fd_config("noise"), FULL)
    assert result.check_convergence(), result.get_metadata()


def test_finite_difference_config_is_checked_with_the_inner_labelers():
    validate_finite_difference_config(fd_config("single_task", hessian_probes=PROBES), {"properties_list": PROJECTED})
    with pytest.raises(ValueError, match="stores none"):
        validate_finite_difference_config(fd_config("single_task"), {"properties_list": GROUND})
    result = label_with_finite_differences(MoleculesObject(WATER.copy(), "mol-test"), fd_config("single_task"), GROUND)
    assert not result.check_convergence() and "stores none" in result.get_metadata()["qm_error"]
    assert not quadratic_labeler.REFERENCE
    with pytest.raises(ValueError, match="step"):
        validate_finite_difference_config(dict(fd_config("single_task"), finite_difference={"step": 0}),
                                          {"properties_list": FULL})
    excited = {"E0": GROUND["energy"], "E1": ["E1", "system", 1.0], "F1": GROUND["forces"],
               "hessian": FULL["hessian"]}
    config = dict(fd_config("single_task"), inner_task="alframework.qm_interfaces.pyscf.pyscf_task",
                  nroots=1, density_fit=False)
    with pytest.raises(ValueError, match="F1"):
        validate_finite_difference_config(config, {"properties_list": excited})


@pytest.mark.parametrize("labeler", ["VASP", "PySEQM"])
def test_force_only_labelers_require_finite_differences_for_hessian_labels(labeler):
    from alframework.qm_interfaces.ase.vasp import VASP_ase_calculator_task
    from alframework.qm_interfaces.pyseqm_interface import pyseqm_task
    from alframework.tools.capabilities import validate_task_config

    task, config = (VASP_ase_calculator_task, {"input": {}}) if labeler == "VASP" else (pyseqm_task, {})
    with pytest.raises(ValueError, match=f"{labeler}.*finite_difference_hessian_task"):
        validate_task_config(task, config, {"properties_list": FULL})
    wrapped = dict(config, finite_difference={"step": 0.005}, inner_task=f"{task.func.__module__}.{task.func.__name__}")
    validate_finite_difference_config(wrapped, {"properties_list": FULL})


# --- PySCF: the conversion with a stand-in, and one real run -------------------------------------------------

@pytest.mark.science
@pytest.mark.parametrize("n_atoms", [2, 3])
def test_pyscf_hessians_convert_from_atom_pair_blocks_in_hartree_per_bohr_squared(n_atoms):
    from types import SimpleNamespace
    from alframework.qm_interfaces.pyscf.calculator import PySCFCalculator

    # eV/Å², [atoms, 3, atoms, 3]
    expected = translation_invariant(symmetric(n_atoms).reshape(3 * n_atoms, -1)).reshape(n_atoms, 3, n_atoms, 3)
    # PySCF's layout is [atoms, atoms, 3, 3]. With three atoms the two layouts have the same shape.
    native = np.empty((n_atoms, n_atoms, 3, 3))
    for a, i, b, j in np.ndindex(expected.shape):
        native[a, b, i, j] = expected[a, i, b, j] * 0.529177210903 ** 2 / 27.211386245988
    calculator = PySCFCalculator.__new__(PySCFCalculator)
    calculator.atoms = WATER[:n_atoms]
    constants = SimpleNamespace(HARTREE2EV=27.211386245988, BOHR=0.529177210903)
    method = SimpleNamespace(Hessian=lambda: SimpleNamespace(kernel=lambda: native))
    np.testing.assert_allclose(calculator._hessian(method, constants, None), expected, rtol=1e-12)


@pytest.mark.science
def test_pyscf_projects_the_converted_hessian_and_times_only_the_requested_derivatives(monkeypatch):
    from types import SimpleNamespace
    from alframework.qm_interfaces import pyscf as pi
    from alframework.qm_interfaces.pyscf import calculator
    from tests.helpers.ase_qm import FakeSCF, with_fake_scf

    now = 0.0
    matrix = translation_invariant(symmetric(3).reshape(9, 9)).reshape(3, 3, 3, 3)

    def kernel():
        nonlocal now
        now += 1.5
        return matrix.transpose(0, 2, 1, 3)

    monkeypatch.setattr(calculator, "time", SimpleNamespace(time=lambda: now))
    with_fake_scf(monkeypatch, FakeSCF(gradient=np.zeros((3, 3)), Hessian=lambda: SimpleNamespace(kernel=kernel)))
    properties = dict(E0=GROUND["energy"], F0=GROUND["forces"],
                      hvp=PROJECTED["hvp"], hvp_probes=PROJECTED["hvp_probes"])
    config = {"basis": "sto-3g", "hessian_probes": PROBES}
    molecule = pi.label_pyscf_molecule(MoleculesObject(WATER.copy(), "mol-test"), config, properties)
    assert molecule.check_convergence(), molecule.get_metadata()
    metadata = molecule.get_metadata()
    assert metadata["qm_hessian_seconds"] == 1.5 and metadata["qm_gradient_seconds"] == 0
    assert metadata["label_source"]["probes"] == PROBES
    products = np.einsum("aibj,bkj->aki", matrix * 27 / 0.5 ** 2, molecule.get_results()["hvp_probes"])
    np.testing.assert_allclose(molecule.get_results()["hvp"], products)


@pytest.mark.real_qm(backend="pyscf")
@pytest.mark.slow
def test_pyscf_task_labels_an_analytic_hessian_in_either_form():
    pytest.importorskip("pyscf")
    from alframework.qm_interfaces import pyscf as pi

    properties = {"E0": ["energy", "system", 1.0], "F0": ["forces", "atomic", 1.0],
                  "hessian": ["hessian", "atomic_matrix", 1.0]}
    molecule = pi.label_pyscf_molecule(MoleculesObject(WATER.copy(), "mol-0000-0000000004"),
                                       {"basis": "sto-3g", "xc": "pbe"}, properties)
    assert molecule.check_convergence(), molecule.get_metadata()
    hessian = molecule.get_results()["hessian"]
    assert hessian.shape == (3, 3, 3, 3) and np.isfinite(hessian).all()
    assert molecule.get_metadata()["qm_hessian_seconds"] >= 0
    projected = {**{key: properties[key] for key in ("E0", "F0")}, "hvp": PROJECTED["hvp"],
                 "hvp_probes": PROJECTED["hvp_probes"]}
    pi.validate_pyscf_config({"basis": "sto-3g", "hessian_probes": PROBES}, {"properties_list": projected})
    excited = {**properties, "E1": ["E1", "system", 1.0], "F1": ["F1", "atomic", 1.0]}
    with pytest.raises(ValueError, match="ground states only"):
        pi.validate_pyscf_properties(excited, nroots=1)

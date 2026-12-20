"""Hessian labels: the stored forms, the labelers that give them natively, and finite differences of forces.

Stand-ins check ALF's bookkeeping: a quadratic labeler, whose central differences are exact, and known matrices for
storage and projection. One small real PySCF Hessian runs, for the path ALF calls; it checks shape, symmetry and
the stored forms, not accuracy.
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


@pytest.mark.parametrize("bad", [np.zeros((2, 2, 3, 3)), np.zeros(36), np.full((6, 6), np.nan)])
def test_hessian_shape_is_checked_before_reshaping(bad):
    with pytest.raises(ValueError, match="finite Hessian"):
        hessian_labels.labels_from_hessian(bad, FULL, {}, "mol-1")


def test_teacher_requires_one_valid_hessian_per_structure():
    from types import SimpleNamespace
    from alframework.qm_interfaces.teacher_interface import _add_hessians
    for returned in ([], [np.eye(6)], [np.eye(9), np.eye(9)]):
        molecule = labeled({})
        _add_hessians(SimpleNamespace(hessians=lambda atoms: returned), [molecule], FULL, {})
        assert not molecule.check_convergence()
        assert "Hessian" in molecule.get_metadata()["qm_error"]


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


@pytest.mark.parametrize("problem", ["ID", "geometry"])
def test_finite_differences_reject_displacements_with_the_wrong_identity(monkeypatch, problem):
    def invalid_batch(molecule_objects, QM_config, properties_list):
        labeled = quadratic_labeler.batch_task(molecule_objects, QM_config, properties_list)
        if problem == "ID":
            labeled[0] = labeled[1]
        else:
            labeled[0].get_atoms().positions[0, 0] += 0.01
        return labeled

    monkeypatch.setattr(quadratic_labeler, "invalid_batch", invalid_batch, raising=False)
    frame = MoleculesObject(WATER.copy(), "mol-test")
    result = label_with_finite_differences(frame, fd_config("invalid_batch"), FULL)
    assert not result.check_convergence()
    assert problem in result.get_metadata()["qm_error"]


@pytest.mark.science
def test_finite_differences_accept_a_batch_task_without_properties_list(monkeypatch):
    from alframework.qm_interfaces import pyseqm_interface
    from alframework.qm_interfaces.finite_difference_hessian import finite_difference_label_settings

    def batch(molecule_objects, QM_config):
        assert QM_config == {"method": "test"}
        return quadratic_labeler.batch_task(molecule_objects, QM_config, GROUND)

    monkeypatch.setattr(pyseqm_interface, "pyseqm_task", batch)
    config = dict(fd_config("batch_task"), inner_task="alframework.qm_interfaces.pyseqm_interface.pyseqm_task",
                  method="test")
    validate_finite_difference_config(config, {"properties_list": FULL})
    record, _ = finite_difference_label_settings(config)
    assert record["finite_difference_inner_task"] == config["inner_task"]
    result = label_with_finite_differences(MoleculesObject(WATER.copy(), "mol-test"), config, FULL)
    assert result.check_convergence(), result.get_metadata()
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


def test_finite_difference_config_is_checked_with_the_inner_labelers():
    validate_finite_difference_config(fd_config("single_task", hessian_probes=PROBES), {"properties_list": PROJECTED})
    with pytest.raises(ValueError, match="stores none"):
        validate_finite_difference_config(fd_config("single_task"), {"properties_list": GROUND})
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


# --- PySCF, one real run ------------------------------------------------------------------------------------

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
    np.testing.assert_allclose(hessian.reshape(9, 9), hessian.reshape(9, 9).T, atol=1e-8)
    assert molecule.get_metadata()["qm_hessian_seconds"] >= 0
    projected = {**{key: properties[key] for key in ("E0", "F0")}, "hvp": PROJECTED["hvp"],
                 "hvp_probes": PROJECTED["hvp_probes"]}
    pi.validate_pyscf_config({"basis": "sto-3g", "hessian_probes": PROBES}, {"properties_list": projected})
    excited = {**properties, "E1": ["E1", "system", 1.0], "F1": ["F1", "atomic", 1.0]}
    with pytest.raises(ValueError, match="ground states only"):
        pi.validate_pyscf_properties(excited, nroots=1)

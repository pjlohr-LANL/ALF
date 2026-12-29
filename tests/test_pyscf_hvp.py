"""PySCF direct Hessian-vector products on molecular ground states.

Known atomic-unit outputs check probe order, sign and units. A small solver call exercises PySCF's response operator.
"""

from types import SimpleNamespace

import numpy as np
import pytest
from ase import Atoms

from alframework.qm_interfaces import pyscf
from alframework.qm_interfaces.hessian_labels import probes
from alframework.testing import check_labeler_task
from alframework.tools.molecules import MoleculesObject
from tests.helpers.ase_qm import FakeSCF, distinct_gradient, translation_invariant, with_fake_scf

GROUND = {"E0": ["energy", "system", 1.0], "F0": ["forces", "atomic", 1.0]}
FULL = {**GROUND, "hessian": ["matrix", "atomic_matrix", 1.0]}
PROJECTED = {**GROUND, "hvp": ["hvp", "atomic", 1.0], "hvp_probes": ["hvp_probes", "atomic", 1.0]}
PROBES = {"count": 4, "seed": 3}


def _label(method):
    atoms = Atoms("H2", positions=[[0, 0, 0], [0.72, 0.12, -0.08]])
    config = {"basis": "sto-3g", "xc": "pbe", "hessian_probes": PROBES, "hessian": {"method": method}}
    [result] = check_labeler_task(pyscf.pyscf_task, [MoleculesObject(atoms, "mol-0000-0000000001")],
                                   QM_config=config, properties_list=PROJECTED)
    return result


@pytest.mark.science
@pytest.mark.parametrize("method", ["auto", "native_hvp"])
def test_pyscf_reuses_one_response_operator_for_all_probes_without_a_full_hessian(monkeypatch, method):
    calls = []
    matrix = np.arange(36).reshape(6, 6)
    matrix = translation_invariant(matrix + matrix.T + np.diag(np.arange(6)))

    def gen_hop():
        calls.append("gen_hop")
        return lambda x: matrix @ x, matrix.diagonal()

    scf = FakeSCF(gradient=distinct_gradient(2), kernel=lambda: calls.append("scf"),
                  Hessian=lambda: SimpleNamespace(gen_hop=gen_hop))
    with_fake_scf(monkeypatch, scf)
    molecule = _label(method)
    assert molecule.check_convergence(), molecule.get_metadata()
    assert calls == ["scf", "gen_hop"]
    results = molecule.get_results()
    directions = probes(PROBES, 2, molecule.get_moleculeid())
    expected = np.einsum("aibj,kbj->aki", matrix.reshape(2, 3, 2, 3), directions)
    np.testing.assert_array_equal(results["hvp_probes"], directions.transpose(1, 0, 2))
    np.testing.assert_allclose(results["hvp"], expected * 27 / 0.5 ** 2)
    np.testing.assert_allclose(results["F0"], -distinct_gradient(2) * 27 / 0.5)
    assert molecule.get_metadata()["qm_hessian_seconds"] >= 0
    assert molecule.get_metadata()["label_source"]["hessian_method"] == "native_hvp"


@pytest.mark.parametrize("failure, message", [
    ("shape", "malformed"), ("nonfinite", "non-finite"), ("complex", "malformed"), ("solver", "response failed"),
])
def test_pyscf_refuses_a_failed_product_without_retrying_with_a_full_hessian(monkeypatch, failure, message):
    def action(direction):
        if failure == "solver":
            raise RuntimeError("response failed")
        if failure == "complex":
            return direction + 1j
        return direction.reshape(2, 3) if failure == "shape" else np.full_like(direction, np.nan)

    hessian = SimpleNamespace(gen_hop=lambda: (action, np.ones(6)),
                              kernel=lambda: pytest.fail("Retried with a full Hessian."))
    with_fake_scf(monkeypatch, FakeSCF(gradient=distinct_gradient(2), Hessian=lambda: hessian))
    molecule = _label("auto")
    assert not molecule.check_convergence()
    assert message in molecule.get_metadata()["qm_error"]


@pytest.mark.parametrize("settings, methods", [
    ({}, {"native", "native_hvp"}), ({"backend": "gpu"}, {"native"}), ({"periodic": {}}, set()),
    ({"xc": "pbe-d3bj"}, {"native"}), ({"xc": "B97-3c"}, {"native"}),
])
def test_pyscf_offers_only_derivatives_compatible_with_the_configured_method(settings, methods):
    assert pyscf.pyscf_hessian_methods(settings, PROJECTED) == methods


@pytest.mark.parametrize("properties", [FULL, PROJECTED])
def test_pyscf_refuses_implicit_native_hessians_for_periodic_cells_before_labeling(properties):
    from alframework.qm_interfaces.finite_difference_hessian import finite_difference_hessian_task
    from alframework.qm_interfaces.hessian_labels import resolve_task
    from alframework.tools.capabilities import validate_task_config
    from alframework.tools.config import load_module_from_string

    master = {"properties_list": properties}
    config = {"hessian_probes": PROBES} if "hvp" in properties else {}
    validate_task_config(pyscf.pyscf_task, config, master)  # Molecular default.
    config["periodic"] = {"df": "fftdf"}
    with pytest.raises(ValueError, match=r"QM_config\.periodic.*finite_difference_step"):
        validate_task_config(pyscf.pyscf_task, config, master)

    config["hessian"] = {"method": "auto", "finite_difference_step": 0.005}
    task = load_module_from_string(resolve_task("alframework.qm_interfaces.pyscf.pyscf_task", config, properties))
    assert task is finite_difference_hessian_task
    validate_task_config(task, config, master)


@pytest.mark.parametrize("correction", ["do_disp", "do_gcp"])
def test_pyscf_does_not_return_products_missing_a_solver_correction(monkeypatch, correction):
    with_fake_scf(monkeypatch, FakeSCF(gradient=distinct_gradient(2), **{correction: lambda: True}))
    molecule = _label("native_hvp")
    assert not molecule.check_convergence()
    assert "counterpoise" in molecule.get_metadata()["qm_error"]


@pytest.mark.science
@pytest.mark.parametrize("method, properties", [("native", FULL), ("native", PROJECTED), ("native_hvp", PROJECTED)])
def test_pyscf_gives_an_isolated_atom_zero_curvature_in_every_direction(monkeypatch, method, properties):
    # Every displacement is a rigid translation. A density-fitted response can violate this identity.
    scf = FakeSCF(gradient=np.zeros((1, 3)), Hessian=lambda: pytest.fail("Asked for an atomic response."))
    with_fake_scf(monkeypatch, scf)
    config = {"density_fit": True, "hessian": {"method": method}}
    if "hvp" in properties:
        config["hessian_probes"] = PROBES
    atom = MoleculesObject(Atoms("He", positions=[[0.3, -2.1, 1.4]]), "mol-0000-0000000000")
    [result] = check_labeler_task(pyscf.pyscf_task, [atom], QM_config=config, properties_list=properties)
    assert result.check_convergence(), result.get_metadata()
    values = result.get_results()
    assert values["E0"] == -54.0
    if "hvp" in properties:
        directions = probes(PROBES, 1, result.get_moleculeid())
        np.testing.assert_array_equal(values["hvp_probes"], directions.transpose(1, 0, 2))
        np.testing.assert_array_equal(values["hvp"], np.zeros((1, PROBES["count"], 3)))
    else:
        np.testing.assert_array_equal(values["hessian"], np.zeros((1, 3, 1, 3)))
    assert result.get_metadata()["label_source"]["isolated_atom_hessian"] == "zero"


def _with_hessian_response(monkeypatch, matrix):
    """Serve the same two-atom Hessian in atomic units through both PySCF interfaces."""
    hessian = SimpleNamespace(kernel=lambda: matrix.reshape(2, 3, 2, 3).transpose(0, 2, 1, 3),
                              gen_hop=lambda: (lambda v: matrix @ v, matrix.diagonal()))
    with_fake_scf(monkeypatch, FakeSCF(gradient=distinct_gradient(2), Hessian=lambda: hessian))


@pytest.mark.science
@pytest.mark.parametrize("method, properties", [("native", FULL), ("native", PROJECTED), ("native_hvp", PROJECTED)])
@pytest.mark.parametrize("scale, error, accepted", [(1., 0.005, True), (1., 0.1, False), (1e-4, 1., True)])
def test_pyscf_refuses_a_hessian_that_gives_a_rigid_translation_a_force(monkeypatch, method, properties, scale, error,
                                                                        accepted):
    # An integration grid's error sits on an atom's own block. The matrix stays symmetric and the SCF converged.
    # The last case is a molecule held together so weakly that the same relative error is negligible in eV/Å².
    matrix = np.random.default_rng(4).normal(size=(6, 6))
    matrix = translation_invariant(matrix + matrix.T)
    matrix[3:, 3:] += error * np.linalg.norm(matrix) * np.eye(3) / np.sqrt(3)
    _with_hessian_response(monkeypatch, matrix * scale)
    config = {"hessian": {"method": method}, **({"hessian_probes": PROBES} if "hvp" in properties else {})}
    molecule = pyscf.label_pyscf_molecule(MoleculesObject(Atoms("H2", positions=[[0, 0, 0], [0.7, 0, 0]]), "mol-1"),
                                          config, properties)
    assert molecule.check_convergence() == accepted, molecule.get_metadata()
    if not accepted:
        assert "translationally invariant" in molecule.get_metadata()["qm_error"]
        assert "finite_difference" in molecule.get_metadata()["qm_error"]
        assert not {"hessian", "hvp"} & set(molecule.get_results())


@pytest.mark.science
@pytest.mark.parametrize("direct", [False, True])
def test_pyscf_scales_the_absolute_translation_limit_by_the_directions(monkeypatch, direct):
    from alframework.qm_interfaces.pyscf.calculator import PySCFCalculator
    from alframework.qm_interfaces.pyscf.gpu4pyscf import GPU4PySCFOutputError

    # Each direction moves one atom. For a multiple of the identity, summing over atoms gives a norm of
    # 5 times the diagonal entry for these products and √6 times it for the full matrix.
    directions = np.zeros((2, 2, 3))
    directions[0, 0, 0], directions[1, 1, 2] = 3., 4.
    request = {"hvp_directions": directions} if direct else {"properties": ["hessian"]}
    atoms = Atoms("H2", positions=[[0, 0, 0], [0.7, 0, 0]])
    unit = np.eye(6) * 0.5 ** 2 / 27  # 1 eV/Å² in the stand-in's atomic units.
    _with_hessian_response(monkeypatch, 0.099 * unit)
    calc = PySCFCalculator()
    calc.calculate(atoms, **request)
    assert ("hvp" if direct else "hessian") in calc.results
    _with_hessian_response(monkeypatch, 0.101 * unit)
    with pytest.raises(GPU4PySCFOutputError, match=r"0\.101 eV/Å²"):
        calc.calculate(atoms, **request)


def test_pyscf_recomputes_a_cached_hessian_after_products_at_another_geometry(monkeypatch):
    from alframework.qm_interfaces.pyscf.calculator import PySCFCalculator

    atoms = Atoms("H2", positions=[[0, 0, 0], [0.7, 0, 0]])
    pair = np.array([[1., -1.], [-1., 1.]])[:, :, None, None] * np.ones((3, 3))
    hessian = SimpleNamespace(kernel=lambda: pair, gen_hop=lambda: (np.zeros_like, np.ones(6)))
    with_fake_scf(monkeypatch, FakeSCF(gradient=distinct_gradient(2), Hessian=lambda: hessian))
    calc = PySCFCalculator()
    calc.calculate(atoms, ["forces", "hessian"])
    assert calc.results["hessian"][0, 0, 0, 0] == 108.0
    atoms.positions[1, 0] = 1.0
    hessian.kernel = lambda: np.zeros((2, 2, 3, 3))
    calc.calculate(atoms, hvp_directions=np.ones((1, 2, 3)))
    assert calc.get_property("forces", atoms, allow_calculation=False) is None
    np.testing.assert_array_equal(calc.get_property("hessian", atoms), np.zeros((2, 3, 2, 3)))
    assert "hvp" not in calc.results


def test_a_failed_pyscf_request_cannot_reuse_products_from_other_directions(monkeypatch):
    from alframework.qm_interfaces.pyscf.calculator import PySCFCalculator
    from alframework.qm_interfaces.pyscf.gpu4pyscf import GPU4PySCFDependencyError

    atoms = Atoms("H2", positions=[[0, 0, 0], [0.7, 0, 0]])
    hessian = SimpleNamespace(gen_hop=lambda: (np.zeros_like, np.ones(6)))
    with_fake_scf(monkeypatch, FakeSCF(Hessian=lambda: hessian))
    calc = PySCFCalculator()
    calc.calculate(atoms, hvp_directions=np.ones((1, 2, 3)))
    assert "hvp" in calc.results
    del hessian.gen_hop
    with pytest.raises(GPU4PySCFDependencyError, match="gen_hop"):
        calc.calculate(atoms, hvp_directions=-np.ones((1, 2, 3)))
    assert not calc.results and not calc.metadata


@pytest.mark.parametrize("properties, key", [(FULL, "matrix"), (PROJECTED, "hvp")])
def test_pyscf_checks_legacy_isolated_atom_curvature_before_appending(tmp_path, properties, key):
    import json
    import h5py
    from alframework.tools import label_settings

    master = {"properties_list": properties, "h5_path": str(tmp_path / "data-{:04d}.h5")}
    config = {"hessian_probes": PROBES} if "hvp" in properties else {}
    old, _ = label_settings.task_settings(master, pyscf.pyscf_task, config)
    del old["isolated_atom_hessian"]
    record = label_settings.record_path(master)
    record.write_text(json.dumps(old))
    shard = tmp_path / "data-0000.h5"
    with h5py.File(shard, "w") as h:
        for name, n in (("atom", 1), ("molecule", 2)):
            shape = (1, n, 3, n, 3) if "hessian" in properties else (1, n, PROBES["count"], 3)
            h.create_group(name)[key] = np.ones(shape)
    with pytest.raises(ValueError, match="isolated atom.*[Rr]elabel"):
        pyscf.validate_pyscf_config(config, master)
    assert json.loads(record.read_text()) == old
    with h5py.File(shard, "r+") as h:
        h["atom"][key][:] = 0.0
    pyscf.validate_pyscf_config(config, master)
    label_settings.record_task(master, pyscf.pyscf_task, config)
    assert json.loads(record.read_text())["isolated_atom_hessian"] == "zero"


@pytest.mark.real_qm(backend="pyscf")
@pytest.mark.slow
def test_pyscf_labels_a_molecule_with_native_hessian_products():
    pytest.importorskip("pyscf")
    molecule = _label("native_hvp")
    assert molecule.check_convergence(), molecule.get_metadata()
    products = molecule.get_results()["hvp"]
    assert products.shape == (2, PROBES["count"], 3) and np.isfinite(products).all()

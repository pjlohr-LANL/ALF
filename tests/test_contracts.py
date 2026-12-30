"""The contract checks plug-in authors run, run here on ALF's own built-ins, so the contracts match the code."""
from pathlib import Path

import numpy as np
import pytest
from parsl import python_app

from alframework.testing import ContractError, check_builder_task, check_engine, check_evaluator, check_labeler_task
from alframework.tools.config import load_config_file
from alframework.tools.molecules import MoleculesObject
from tests.helpers.fakes import spring_ensemble
from tests.helpers.labels import PROPERTIES
from tests.helpers.molecules import SPRING_WATER, WATER

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def _water_builder_config():
    folder = EXAMPLES / "simple_water"
    return load_config_file(str(folder / "builder_config.json"), str(folder) + "/")


@pytest.mark.parametrize("task", ["simple_condensed_phase_builder_task", "simple_multi_condensed_phase_builder_task"])
def test_the_built_in_builders_keep_the_contract(task):
    from alframework.builders import builders
    structures = check_builder_task(getattr(builders, task), builder_config=_water_builder_config(), count=2)
    assert [s.get_moleculeid() for s in structures] == ['mol-0000-0000000000', 'mol-0000-0000000001']


def test_a_builder_that_renames_its_structures_is_named():
    @python_app(executors=['alf_sampler_executor'])
    def renaming(moleculeid, builder_config):
        return MoleculesObject(WATER.copy(), 'my-own-id')

    with pytest.raises(ContractError, match="returned ID 'my-own-id', which wasn't asked for"):
        check_builder_task(renaming, builder_config={})


def test_the_ase_labeler_keeps_the_contract(tmp_path):
    from alframework.qm_interfaces.ase.generic import ase_calculator_task
    structures = [MoleculesObject(WATER.copy(), f'mol-0000-{index:010d}') for index in range(2)]
    labeled = check_labeler_task(ase_calculator_task, structures, QM_config={"ASE_calculator": "ase.calculators.emt.EMT"},
                                 properties_list=PROPERTIES, QM_scratch_dir=str(tmp_path))
    assert all(label.check_convergence() for label in labeled)


def test_a_labeler_whose_converged_labels_cant_be_stored_is_named():
    @python_app(executors=['alf_QM_executor'])
    def no_forces(molecule_objects, QM_config, properties_list):
        for molecule in molecule_objects:
            molecule.store_results({"energy": -1.0})
            molecule.set_converged_flag(True)
        return molecule_objects

    with pytest.raises(ContractError, match="converged label ALF can't store.*'forces'"):
        check_labeler_task(no_forces, [MoleculesObject(WATER.copy(), 'mol-0000-0000000000')], QM_config={},
                           properties_list=PROPERTIES)

    @python_app(executors=['alf_QM_executor'])
    def silent_failure(molecule_object, QM_config):
        molecule_object.set_converged_flag(False)
        return molecule_object

    with pytest.raises(ContractError, match="a failed label should say why"):
        check_labeler_task(silent_failure, [MoleculesObject(WATER.copy(), 'mol-0000-0000000000')], QM_config={},
                           properties_list=PROPERTIES)


def test_the_ase_ensemble_evaluator_keeps_the_contract():
    from alframework.ml_interfaces.ensemble_inference import ASEEnsembleEvaluator
    rows = check_evaluator(ASEEnsembleEvaluator(spring_ensemble()), [SPRING_WATER, WATER])
    assert len(rows) == 2 and rows[0]["Es"] > 0


@pytest.mark.slow
def test_the_hippynn_batched_evaluator_keeps_the_contract(trained_ensemble):
    from alframework.ml_interfaces.hippynn.interface import load_hippynn_batched_ensemble
    rows = check_evaluator(load_hippynn_batched_ensemble(str(trained_ensemble), device="cpu"), [WATER, WATER])
    assert all(np.isfinite(row["Es"]) for row in rows)


class _Evaluator:
    n_models = 2

    def __init__(self, **changes):
        self.changes = changes

    def predict(self, atoms_list):
        prediction = {"energies": np.zeros((2, len(atoms_list))),
                      "forces": [np.zeros((2, len(atoms), 3)) for atoms in atoms_list]}
        prediction.update(self.changes)
        return prediction


@pytest.mark.parametrize("changes, message", [
    ({"energies": np.zeros((1, 2))}, r"not \(n_models, structures\)"),
    ({"forces": [np.zeros((2, 3, 3))]}, "one array per structure"),
    ({"energies": np.full((2, 2), np.nan)}, "nonfinite energies"),
    ({"force_std": np.zeros((3, 3))}, r"one \[atoms, 3\] array per structure"),
    ({"force_std": [np.zeros((3, 3)), np.ones((3, 3))]}, "population standard deviation"),
    ({"force_std": np.full((2, 3, 3), -1e-8)}, "finite and nonnegative"),
    ({"force_std": np.full((2, 3, 3), np.nan)}, "finite and nonnegative"),
    ({"force_std": np.zeros((2, 3, 3), dtype=complex)}, "real array"),
    ({"uncertainty": [{"Es": 1.0}, {"Es": 1.0}]}, r"\['Es'\] are taken by built-in signals"),
    ({"uncertainty": [{"x": 1.0}]}, "one dict of named numbers per structure"),
    ({"atomic_uncertainty": [{}]}, "one mapping per structure"),
    ({"atomic_uncertainty": [{"local": [0., 1.]}, {}]}, "array of shape"),
    ({"atomic_uncertainty": [{"local": [0., -1., 2.]}, {}]}, "finite and nonnegative"),
    ({"atomic_uncertainty": [{"local": [0., np.nan, 2.]}, {}]}, "finite and nonnegative"),
])
def test_an_evaluator_that_breaks_the_layout_is_named(changes, message):
    with pytest.raises(ContractError, match=message):
        check_evaluator(_Evaluator(**changes), [WATER, WATER])


@pytest.mark.science
def test_an_evaluator_can_stack_the_force_spread_of_equal_sized_structures():
    spread = np.arange(18).reshape(2, 3, 3) / 2
    forces = [np.stack([-std, std]) for std in spread]
    rows = check_evaluator(_Evaluator(forces=forces, force_std=spread), [WATER, WATER])
    assert [(row["Fs"], row["Fsmax"]) for row in rows] == [(2., 4.), (6.5, 8.5)]


@pytest.mark.parametrize("mistake, message", [
    (None, None), ("sign", "without a force's minus sign"), ("order", "the values change by"),
    ("zero", "the values change by"), ("shape", "returned shapes"), ("name", "One name must mean one quantity"),
    ("array values", "must return tensors"), ("array gradients", "must return tensors"),
    ("nan", "non-finite"), ("moved", "non-finite"),
])
def test_check_evaluator_verifies_the_value_and_gradient_of_a_bias_signal(mistake, message):
    torch = pytest.importorskip("torch")

    class OwnBias:
        """No forces, and the uncertainty s = sum of c_i |r_i|^2 with a different c_i for each atom of a structure."""
        n_models, bias_signals = 1, ("radius",)

        @staticmethod
        def scores(positions, counts):
            weights = torch.cat([torch.arange(1.0, count + 1) for count in counts]).to(positions)
            system = torch.repeat_interleave(torch.arange(len(counts)), torch.as_tensor(counts))
            atoms = weights * positions.square().sum(1)
            return atoms.new_zeros(len(counts)).index_add_(0, system, atoms), 2 * weights[:, None] * positions

        def evaluate(self, numbers, positions, cells, pbc, counts):
            self.start = positions
            scale = 2.0 if mistake == "name" else 1.0
            self.last_uncertainty = [{"radius": scale * float(value)} for value in self.scores(positions, counts)[0]]
            return positions.new_zeros(1, len(counts)), positions.new_zeros(1, len(positions), 3)

        def evaluate_signal(self, name, numbers, positions, cells, pbc, counts):
            values, gradients = self.scores(positions, counts)
            if mistake == "array values":
                return values.numpy(), gradients
            if mistake == "array gradients":
                return values, gradients.numpy()
            if mistake == "moved" and not torch.equal(positions, self.start):
                values[0] = float("nan")
            changed = {"sign": -gradients, "order": gradients.flip(0), "zero": 0 * gradients,
                       "shape": gradients.T, "nan": gradients * float("nan")}
            return values, changed.get(mistake, gradients)

    structures = [WATER, SPRING_WATER[:2]]
    if mistake is None:
        assert {"radius"} < set(check_evaluator(OwnBias(), structures)[0])
        return
    with pytest.raises(ContractError, match=message):
        check_evaluator(OwnBias(), structures)


@pytest.mark.science
def test_check_evaluator_accepts_the_gradient_when_a_nearby_atom_takes_over_the_maximum():
    torch = pytest.importorskip("torch")

    class Maximum:
        n_models, bias_signals = 1, ("rightmost",)

        def evaluate(self, numbers, positions, cells, pbc, counts):
            self.last_uncertainty = [{"rightmost": float(positions[:, 0].max())}]
            return positions.new_zeros(1, 1), torch.zeros_like(positions)[None]

        def evaluate_signal(self, name, numbers, positions, cells, pbc, counts):
            value, atom = positions[:, 0].max(0)
            gradient = torch.zeros_like(positions)
            gradient[atom, 0] = 1
            return value[None], gradient

    pair = WATER[:2]
    pair.positions[:] = [[1., 0., 0.], [1.0006, 1., 0.]]
    [row] = check_evaluator(Maximum(), [pair])
    assert row["rightmost"] == 1.0006


@pytest.mark.parametrize("mistake, message", [
    (None, None), ("member", "member_forces.0"), ("sign", "force_response.*gradient of"), ("shape", "force_response"),
    ("nan", "force_response.*non-finite"), ("moved", "force_response.*non-finite"),
])
def test_check_evaluator_verifies_member_forces_and_their_response(mistake, message):
    torch = pytest.importorskip("torch")
    stiffness = [1.0, 1.5]

    class Tethers:
        """Members with E = k sum |r|^4 / 4, so that F = -k |r|^2 r."""
        n_models = 2

        def member_forces(self, member, numbers, positions, cells, pbc, counts):
            return -stiffness[member] * positions * positions.square().sum(1, keepdim=True)

        def evaluate(self, numbers, positions, cells, pbc, counts):
            order = (1, 0) if mistake == "member" else (0, 1)
            forces = [self.member_forces(member, numbers, positions, cells, pbc, counts) for member in order]
            if mistake == "moved" and hasattr(self, "start") and not torch.equal(positions, self.start):
                forces[0][0, 0] = float("nan")
            return positions.new_zeros(2, len(counts)), torch.stack(forces)

        def force_response(self, slopes, numbers, positions, cells, pbc, counts):
            self.start = positions
            weighted = (slopes * slopes.new_tensor(stiffness)[:, None, None]).sum(0)
            square, along = positions.square().sum(1, keepdim=True), (weighted * positions).sum(1, keepdim=True)
            response = -(square * weighted + 2 * along * positions)
            return {"sign": -response, "shape": response.T, "nan": response * float("nan")}.get(mistake, response)

    if mistake is None:
        assert len(check_evaluator(Tethers(), [WATER, SPRING_WATER[:2]])) == 2
        return
    with pytest.raises(ContractError, match=message):
        check_evaluator(Tethers(), [WATER, SPRING_WATER[:2]])


@pytest.mark.parametrize("wrong", ["value", "moved", "dropped", "negative infinity", "array"])
def test_an_evaluator_with_wrong_minimum_distances_is_named(wrong):
    """A wrong distance, and distances that ignore that the atoms moved or that a structure left."""
    torch = pytest.importorskip("torch")
    from alframework.samplers.engines.packed import ASECalculatorBatch
    boxed = WATER.copy()
    boxed.set_cell([10.0, 11.0, 12.0])
    boxed.pbc = True
    shortest = boxed.get_all_distances(mic=True)[np.triu_indices(3, 1)].min()
    evaluated = torch.as_tensor(boxed.positions).repeat(2, 1)

    def minimum_distances(numbers, positions, cells, counts):
        if wrong == "negative infinity":
            return torch.full((len(counts),), -float("inf"))
        if wrong == "array":
            return np.full(len(counts), np.inf)
        if wrong == "value":
            return torch.tensor([float("inf"), 1.5])
        if wrong == "dropped" and len(counts) == 2 and not torch.equal(positions, evaluated):
            return None
        return torch.tensor([shortest, shortest])

    evaluator = ASECalculatorBatch(spring_ensemble())
    evaluator.minimum_distances = minimum_distances
    with pytest.raises(ContractError, match=r"minimum_distances\(\) returned"):
        check_evaluator(evaluator, [boxed, boxed])


@pytest.mark.parametrize("wrapper", ["selected state", "ground state NTK", "local novelty"])
def test_packed_wrappers_preserve_the_optional_distance_screen(wrapper):
    from types import SimpleNamespace
    torch = pytest.importorskip("torch")
    from alframework.ml_interfaces.ensemble_inference import SelectedStateEvaluator
    from alframework.ml_interfaces.ntk.estimator import GroundStateNTKPackedEvaluator
    from alframework.samplers.local_novelty import LocalNoveltyEvaluator
    from alframework.samplers.engines.packed import ASECalculatorBatch
    from tests.helpers.fakes import QuadraticStateEnsemble

    if wrapper == "local novelty":
        pytest.importorskip("torch_sim")
    base = QuadraticStateEnsemble() if wrapper == "selected state" else ASECalculatorBatch(spring_ensemble()[:1])
    estimator = SimpleNamespace(state_names=("energy",), pick_kinds=("energy",))
    wrap = {"selected state": lambda: SelectedStateEvaluator(base, 0),
            "ground state NTK": lambda: GroundStateNTKPackedEvaluator(estimator, base),
            "local novelty": lambda: LocalNoveltyEvaluator(base, None)}[wrapper]
    assert not callable(getattr(wrap(), "minimum_distances", None))

    def minimum_distances(numbers, positions, cells, counts):
        return (positions[1::2] - positions[::2]).norm(dim=1) if counts == [2, 2] else None

    base.minimum_distances = minimum_distances
    wrapped = wrap()
    positions = torch.tensor([[0., 0., 0.], [0.7, 0., 0.], [1., 0., 0.], [1., 1.3, 0.]])
    numbers, cells = torch.ones(4, dtype=torch.long), torch.eye(3).repeat(2, 1, 1) * 10
    torch.testing.assert_close(wrapped.minimum_distances(numbers, positions, cells, [2, 2]), torch.tensor([0.7, 1.3]))
    assert wrapped.minimum_distances(numbers[:2], positions[:2], cells[:1], [2]) is None


def test_an_evaluator_with_its_own_uncertainty_passes():
    rows = check_evaluator(_Evaluator(uncertainty=[{"dropout_std": 0.1}, {"dropout_std": 0.2}]), [WATER, WATER])
    assert [row["dropout_std"] for row in rows] == [0.1, 0.2]


def test_check_evaluator_keeps_prediction_and_packed_observation_scores_in_order():
    torch = pytest.importorskip("torch")

    class DualEvaluator(_Evaluator):
        def evaluate(self, numbers, positions, cells, pbc, counts):
            self.last_uncertainty = [{"dropout_std": 0.5}, {"dropout_std": 0.6}]
            return torch.zeros((2, len(counts))), torch.zeros((2, sum(counts), 3))

        def observe_uncertainty_batch(self, numbers, positions, cells, pbc, counts, energies, forces):
            return [{"uncertainty": {"novelty": 0.4}}, {"uncertainty": {"novelty": 0.3}}]

    model = DualEvaluator(uncertainty=[{"dropout_std": 0.1}, {"dropout_std": 0.2}])
    rows = check_evaluator(model, [SPRING_WATER, WATER])
    assert [(row["dropout_std"], row["novelty"]) for row in rows] == [(0.1, 0.4), (0.2, 0.3)]


@pytest.mark.parametrize("engine", ["ase", "torchsim", "tests.helpers.engines.CountingASEEngine"])
def test_the_built_in_engines_keep_the_contract(engine):
    from tests.helpers.engines import require_engine
    if engine == "torchsim":
        require_engine(engine)
    check_engine(engine, [SPRING_WATER, SPRING_WATER], spring_ensemble(), steps=3)


def test_an_engine_missing_methods_is_named():
    class Incomplete:
        def __init__(self, *args, **kwargs):
            pass

        def step(self, indices, n):
            return {}

    import sys
    sys.modules[__name__].Incomplete = Incomplete
    Incomplete.__qualname__ = "Incomplete"
    try:
        with pytest.raises(ContractError, match="The engine has no observe, atoms, finish"):
            check_engine(Incomplete, [SPRING_WATER], spring_ensemble())
    finally:
        del sys.modules[__name__].Incomplete


def test_a_label_that_fails_validation_with_a_type_error_is_named():
    @python_app(executors=['alf_QM_executor'])
    def no_results(molecule_objects, QM_config, properties_list):
        for molecule in molecule_objects:
            molecule.qm_results = None
            molecule.set_converged_flag(True)
        return molecule_objects

    with pytest.raises(ContractError, match="converged label ALF can't store"):
        check_labeler_task(no_results, [MoleculesObject(WATER.copy(), 'mol-0000-0000000000')], QM_config={},
                           properties_list=PROPERTIES)

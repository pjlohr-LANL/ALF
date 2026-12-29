"""Generic ASE calculators that provide Cartesian Hessians or their products on the labeling geometry."""
import numpy as np
import pytest
from ase.calculators.calculator import BaseCalculator

from alframework.qm_interfaces.ase import generic
from alframework.testing import check_labeler_task
from tests.helpers.labels import PROPERTIES, unlabeled_h2
from tests.helpers.quadratic_labeler import stiffness

FULL = dict(PROPERTIES, hessian=['H', 'atomic_matrix', 1.0])
PROJECTED = dict(PROPERTIES, hvp=['Hv', 'atomic', 1.0], hvp_probes=['v', 'atomic', 1.0])
PROBES = {'count': 4, 'seed': 42}


class MatrixCalculator(BaseCalculator):
    """An ASE calculator that also supplies a matrix as a regular ASE property."""
    implemented_properties = ['energy', 'forces', 'hessian']

    def __init__(self, *, directory):
        super().__init__()

    def calculate(self, atoms, properties, system_changes):
        assert set(properties) <= set(self.implemented_properties)
        self.results = {'energy': -2., 'forces': np.arange(6.).reshape(2, 3)}
        self.metadata = {'charge': atoms.info.get('charge', 0)}
        if 'hessian' in properties:
            self.results['hessian'] = stiffness(len(atoms))


class HessianCalculator(MatrixCalculator):
    """A separate derivative call may replace the calculator's cached values."""
    implemented_properties = ['energy', 'forces']

    def calculate(self, atoms, properties, system_changes):
        super().calculate(atoms, properties, system_changes)
        # Only the getter exposes the Cartesian matrix in ASE units.
        self.results['hessian'] = np.zeros((6, 6))

    def get_hessian(self, atoms):
        self.results.clear()
        self.metadata.clear()
        return stiffness(len(atoms))


class ProductCalculator(HessianCalculator):
    def get_hessian(self, atoms):
        raise AssertionError('A direct product must not request a full Hessian.')

    def get_hessian_vector_products(self, atoms, directions):
        assert atoms.info['charge'] == 1 and atoms.info['mult'] == 2
        assert directions.shape == (4, 2, 3)
        self.results['energy'] = 5.
        self.metadata['charge'] = 0
        products = np.einsum('abcd,kcd->kab', stiffness(2).reshape(2, 3, 2, 3), directions)
        directions.fill(0)
        return products


class FlatOptionsCalculator(MatrixCalculator):
    """Calculator whose own options share names with ALF's derivative settings."""

    def __init__(self, *, directory, hessian, hessian_probes):
        super().__init__(directory=directory)
        assert hessian == 'initial' and hessian_probes == 7


def test_ase_keeps_flat_calculator_options_when_the_run_labels_only_energy_and_forces(tmp_path):
    from alframework.qm_interfaces.hessian_labels import resolve_task
    from alframework.tools.label_settings import task_settings

    path = 'alframework.qm_interfaces.ase.generic.ase_calculator_task'
    options = dict(hessian='initial', hessian_probes=7)
    config = dict(ASE_calculator=f'{__name__}.FlatOptionsCalculator', **options)
    assert resolve_task(path, config, PROPERTIES) == path
    task = generic.ase_calculator_task
    master = {'properties_list': PROPERTIES}
    saved, _ = task_settings(master, task, config)
    assert saved['ase_method']['input'] == options
    assert 'hessian_method' not in saved and 'hessian_probes' not in saved
    nested = dict(ASE_calculator=config['ASE_calculator'], input=options)
    assert task_settings(master, task, nested)[0] == saved
    with_derivatives = dict(nested, hessian={'method': 'auto'})
    for settings, properties in ((config, PROPERTIES), (with_derivatives, FULL)):
        label = generic.label_one(unlabeled_h2(), settings, str(tmp_path), properties)
        assert label.check_convergence(), label.get_metadata()
        assert ('hessian' in label.get_results()) == (properties == FULL)
        assert label.metadata['label_source']['input'] == options


def config(calculator, properties, method='auto'):
    settings = {'ASE_calculator': f'{__name__}.{calculator.__name__}', 'input': {}, 'hessian': {'method': method}}
    if 'hvp' in properties:
        settings['hessian_probes'] = PROBES
    return settings


@pytest.mark.science
@pytest.mark.parametrize('calculator,properties', [
    (MatrixCalculator, FULL), (HessianCalculator, FULL), (MatrixCalculator, PROJECTED),
    (HessianCalculator, PROJECTED), (ProductCalculator, PROJECTED),
])
def test_ase_stores_the_native_derivative_and_keeps_the_original_labels(tmp_path, calculator, properties):
    settings = config(calculator, properties)
    generic.validate_ase_config(settings, {'properties_list': properties})
    molecule = unlabeled_h2()
    molecule.atoms.info['charge'] = 0
    molecule.update_metadata({'charge': 1, 'mult': 2})
    if 'hvp' in properties:
        molecule.store_results({'hessian': np.zeros((2, 3, 2, 3))})
    label, = check_labeler_task(generic.ase_calculator_task, [molecule], QM_config=settings,
                                QM_scratch_dir=str(tmp_path), properties_list=properties)
    assert label.check_convergence(), label.metadata
    assert label.atoms.info['charge'] == 0
    assert label.metadata['charge'] == 1
    results = label.get_results()
    assert results['energy'] == -2.
    np.testing.assert_array_equal(results['forces'], np.arange(6.).reshape(2, 3))
    source = label.metadata['label_source']
    assert source['input'] == {}
    assert source['hessian_method'] == ('native_hvp' if calculator is ProductCalculator else 'native')
    if 'hvp' in properties:
        assert 'hessian' not in results
        assert source['probes'] == PROBES
        directions = results['hvp_probes']
        assert directions.shape == (2, 4, 3) and directions.any()
        expected = np.stack([(stiffness(2) @ v.ravel()).reshape(2, 3) for v in directions.swapaxes(0, 1)], axis=1)
        np.testing.assert_allclose(results['hvp'], expected)
    else:
        np.testing.assert_allclose(results['hessian'], stiffness(2).reshape(2, 3, 2, 3))


@pytest.mark.parametrize('issue,reason', [
    ('error', 'derivative failed'), ('convergence', 'convergence'), ('geometry', 'geometry'),
    ('shape', 'shape'), ('complex', 'real'), ('nonfinite', 'finite'),
])
def test_ase_rejects_a_failed_native_product_without_retrying_another_method(tmp_path, monkeypatch, issue, reason):
    def fail(self, atoms, directions):
        if issue == 'error':
            raise RuntimeError('derivative failed')
        if issue == 'convergence':
            self.converged = False
        if issue == 'geometry':
            atoms.positions[0, 0] += 1
        if issue == 'shape':
            return directions[:1]
        if issue == 'complex':
            return directions + 1j
        if issue == 'nonfinite':
            return directions * np.nan
        return directions

    monkeypatch.setattr(ProductCalculator, 'get_hessian_vector_products', fail)
    molecule = unlabeled_h2()
    molecule.store_results({'hvp': np.zeros((2, 4, 3))})
    label = generic.label_one(molecule, config(ProductCalculator, PROJECTED), str(tmp_path), PROJECTED)
    assert not label.check_convergence()
    assert reason in label.metadata['qm_error']
    assert label.atoms.positions[0, 0] == 0
    assert 'label_source' not in label.metadata


def test_ase_requires_an_explicit_hessian_request_and_a_compatible_native_method():
    settings = config(MatrixCalculator, PROJECTED, 'native_hvp')
    with pytest.raises(ValueError, match='native_hvp'):
        generic.validate_ase_config(settings, {'properties_list': PROJECTED})
    settings.pop('hessian')
    with pytest.raises(ValueError, match='hessian'):
        generic.validate_ase_config(settings, {'properties_list': PROJECTED})
    with pytest.raises(ValueError, match='hessian_probes'):
        generic.validate_ase_config(settings, {'properties_list': PROPERTIES})


def test_ase_rejects_a_grossly_asymmetric_native_hessian_before_projection(tmp_path, monkeypatch):
    def asymmetric(self, atoms):
        matrix = stiffness(2)
        matrix[0, 1] += 1
        return matrix

    monkeypatch.setattr(HessianCalculator, 'get_hessian', asymmetric)
    label = generic.label_one(unlabeled_h2(), config(HessianCalculator, PROJECTED), str(tmp_path), PROJECTED)
    assert not label.check_convergence()
    assert 'symmetric' in label.metadata['qm_error']

"""Check with QM whether the new species that sampling keeps forming hold together (``species_tracking.confirm``).

The record of :mod:`alframework.tools.species` says that a model formed a molecule. Here ALF asks whether QM agrees.
Once for each new model, :class:`SpeciesChecks` takes the most common new species that aren't confirmed, and

1. relaxes each alone with that model (:func:`alframework.samplers.species_relaxation.relax_species`);
2. compares its bonds. A species that splits or rearranges ends its check here;
3. labels the relaxed geometry with one QM calculation. Small QM forces confirm the species.

Usable labels enter training even if the forces are large. The coordinator waits for each QM task to finish before
another model can check the species, subject to the configured limits.

Small forces are consistent with a stationary point. Distinguishing a minimum from a saddle takes second derivatives.
"""
import contextlib
import json
import re

import numpy as np

from alframework.tools.config import build_input_dict, finite_float, integer
from alframework.tools.files import replaced_atomically, write_json_atomic
from alframework.tools.label_hdf5 import require_ev_labels
from alframework.tools.label_validation import reject_label
from alframework.tools.molecules import MoleculesObject, checked_state
from alframework.tools.sampled_frames import data_by_reference_settings
from alframework.tools.species import has_cell_flags
from alframework.tools.tasks import WithResourceSpecification, role_app

#: Defaults of ``species_tracking.confirm``. Forces are in eV/Å and lengths in Å.
DEFAULTS = {'max_force_eV_A': 0.1, 'max_checks_per_model': 50, 'max_checks_per_species': 3, 'states': {},
            'vacuum_A': 15.0}
#: The model relaxes a species until its forces are below this fraction of ``max_force_eV_A``, so that what remains
#: at the relaxed geometry is mostly the difference between the model and QM.
RELAXED_FRACTION = 0.5
#: Names of the ground state's energy and forces in ``properties_list``.
ENERGY_KEYS, FORCE_KEYS = ('energy', 'E0'), ('forces', 'F0')


def confirm_settings(block):
    """Return the validated ``species_tracking.confirm`` settings, with ``states`` as ``{name or formula: (charge,
    multiplicity)}``."""
    name = 'species_tracking.confirm'
    if not isinstance(block, dict):
        raise ValueError(f'{name} must be a dictionary, such as {{}} for the defaults; received {block!r}.')
    unknown = set(block) - set(DEFAULTS)
    if unknown:
        raise ValueError(f'Unknown {name} settings {sorted(unknown)}; available: {sorted(DEFAULTS)}.')
    settings = {**DEFAULTS, **block}
    for key in ('max_force_eV_A', 'vacuum_A'):
        settings[key] = finite_float(settings[key], f'{name}.{key}', positive=True)
    for key in ('max_checks_per_model', 'max_checks_per_species'):
        settings[key] = integer(settings[key], f'{name}.{key}', minimum=1)
    if not isinstance(settings['states'], dict):
        raise ValueError(f'{name}.states must map species names or formulas to their charge and mult; received '
                         f'{settings["states"]!r}.')
    states, written = {}, {}
    for key, value in settings['states'].items():
        species, state = _listed_state(f'{name}.states', key, value)
        if species in states:
            raise ValueError(f'{name}.states lists {written[species]!r} and {key!r} for the same species. '
                             'Keep just one entry.')
        states[species], written[species] = state, key
    settings['states'] = states
    return settings


def _listed_state(setting, species, state):
    """One entry of ``states``, with its formula as species names spell it and its electrons counted."""
    from ase.formula import Formula

    if not isinstance(state, dict) or not state or set(state) - {'charge', 'mult'}:
        raise ValueError(f'{setting}[{species!r}] must give charge, mult or both; received {state!r}.')
    try:
        if not isinstance(species, str):
            raise ValueError
        written, *code = species.split('-', 1)
        if code and not re.fullmatch('[0-9a-f]{10}', code[0]):
            raise ValueError
        formula = Formula(written)
        numbers = _numbers(formula)
    except (ValueError, KeyError) as exc:
        raise ValueError(f'{setting} has {species!r}, which is neither a formula such as "O2" nor a species name from '
                         'species.json. Give charge and mult in the value.') from exc
    try:
        checked = checked_state(numbers, state.get('charge', 0), state.get('mult', 1))
    except ValueError as exc:
        raise ValueError(f'{setting}[{species!r}]: {exc}') from exc
    return '-'.join([formula.format('hill'), *code]), checked


def _numbers(formula):
    from ase.data import atomic_numbers

    numbers = [atomic_numbers[symbol] for symbol, count in formula.count().items() for _ in range(count)]
    if not numbers:
        raise ValueError('an empty formula')
    return numbers


def _stored_property(properties, keys, what):
    for key in keys:
        if key in properties:
            return key, float(properties[key][2]), properties[key][0]
    raise ValueError(f'species_tracking.confirm compares QM {what}, but properties_list has none. Add one of '
                     f'{list(keys)}.')


def _require_state(name, state, values, source, *, optional=False):
    """Compare a returned or archived label with the requested electronic state."""
    for key, expected in zip(('charge', 'mult'), state):
        if optional and key not in values:
            continue
        value = integer(values.get(key), f'{source} for {name}, {key}')
        if value != expected:
            raise ValueError(f'{source} for {name} has {key} {value}, expected {expected}.')


class SpeciesChecks:
    """Relax and label the common new species of a :class:`~alframework.tools.species.SpeciesRecord`.

    ``species_checks.json`` beside the record lists every finished check, and ``confirmed_species.xyz`` holds the
    relaxed geometry and QM energy of each confirmed species. A compatible restart keeps finished checks and
    reconsiders unfinished ones. A label with missing or inconsistent electronic state information is rejected before
    storage. A failure to write the record prints one warning and leaves valid labels available for training.
    """

    def __init__(self, settings, record, sampler_task, sampler_config, master_config):
        self.settings = settings = confirm_settings(settings)
        if (data_by_reference_settings(master_config) or {}).get('labels'):
            raise ValueError('species_tracking.confirm reads the QM forces, which data_by_reference labels keeps away '
                             'from the coordinator. Remove one of them.')
        if not (sampler_config.get('ase_calculator') or sampler_config.get('batched_calculator')):
            raise ValueError('species_tracking.confirm relaxes species with the ensemble that ase_calculator or '
                             'batched_calculator loads. Add one to the sampler configuration.')
        if sampler_config.get('model_mode', 'ground_state') != 'ground_state':
            raise ValueError(f"species_tracking.confirm relaxes on the ground state. Remove it, or replace model_mode "
                             f"{sampler_config['model_mode']!r} with 'ground_state'.")
        properties = master_config['properties_list']
        self._energy = _stored_property(properties, ENERGY_KEYS, 'energies')
        self._forces = _stored_property(properties, FORCE_KEYS, 'forces')
        require_ev_labels(master_config, self._energy[2], self._forces[2], 'species_tracking.confirm')
        self.record = record
        self.path = record.path.with_name('species_checks.json')
        self.confirmed_path = record.path.with_name('confirmed_species.xyz')
        self.checks = {}  # each species' finished checks, oldest first
        self._confirmed = {}  # the relaxed geometry of each confirmed species
        self._load()
        from alframework.samplers.species_relaxation import relax_species

        self._relax = role_app(relax_species, sampler_task.executors)
        if isinstance(sampler_task, WithResourceSpecification):
            self._relax = WithResourceSpecification(self._relax, sampler_task.specification)
        self._relaxing = {}  # model -> (task, names of its species)
        self._labeling = {}  # molecule ID -> (species, model, requested state) for pending QM calculations
        self._harvested = []  # IDs whose QM task has just finished, successfully or otherwise
        self._model = None  # the model that last had its species chosen
        self._warned = False

    def _load(self):
        from ase.io import read

        path = self.path
        try:
            if path.exists():
                self.checks = json.loads(path.read_text())
                for name, checks in self.checks.items():
                    for check in checks:
                        self._check_settings(name, check)
            path = self.confirmed_path
            if path.exists():
                for atoms in read(path, ':'):
                    name = atoms.info['species']
                    _require_state(name, self._state(name), atoms.info, 'Saved geometry')
                    self._confirmed[name] = atoms
            confirmed = {name for name, checks in self.checks.items()
                         if any(check['outcome'] == 'confirmed' for check in checks)}
            if confirmed != self._confirmed.keys():
                raise ValueError('the two files disagree on which species are confirmed')
        except Exception as exc:
            raise ValueError(f'species_tracking.confirm cannot read {path} ({type(exc).__name__}: {exc}). Move '
                             f'{self.path.name} and {self.confirmed_path.name} away to check every species '
                             'again.') from exc

    def _state(self, name):
        states = self.settings['states']
        return states.get(name, states.get(name.split('-')[0], (0, 1)))

    def _check_settings(self, name, check):
        """A different state or force limit would change the meaning of earlier checks and their budgets."""
        if not {'model', 'outcome'} <= check.keys():
            raise ValueError('a check without its model or outcome')
        saved = check.get('charge'), check.get('mult')
        state = self._state(name)
        if state != saved:
            raise ValueError(f'species_tracking.confirm.states requests (charge, mult) {state} for {name}, '
                             f'previously checked with {saved}. Restore the previous state.')
        limit = self.settings['max_force_eV_A']
        if 'max_force_eV_A' not in check:
            raise ValueError(f'An earlier check of {name} did not save its max_force_eV_A. '
                             'ALF cannot verify that its force limit matches.')
        if limit != check['max_force_eV_A']:
            raise ValueError(f"species_tracking.confirm.max_force_eV_A is {limit}, but {name} was checked with "
                             f"{check['max_force_eV_A']}. Restore the previous limit.")

    @contextlib.contextmanager
    def _only_warn(self):
        try:
            yield
        except Exception as exc:
            if not self._warned:
                print(f'Could not check species for {self.path}: {type(exc).__name__}: {exc}', flush=True)
                self._warned = True

    def advance(self, model, input_dicts):
        """Start the checks of a new ``model`` and return the relaxed structures that need a QM calculation.

        The coordinator calls this on every pass. ``input_dicts`` are what the sampler's tasks take their arguments
        from.
        """
        structures = []
        with self._only_warn():
            if model != self._model:
                self._model = model  # First, so that a failure here isn't repeated on every pass.
                self._start(model, input_dicts)
            for started, (task, _) in list(self._relaxing.items()):
                if not task.done():
                    continue
                del self._relaxing[started]
                try:
                    relaxed = task.result()
                except Exception as exc:
                    print(f'Species checks: relaxing with model {started:04d} failed ({type(exc).__name__}: {exc}). '
                          'The next model tries these species again.', flush=True)
                else:
                    structures += self._to_label(started, relaxed)
        return structures

    def _start(self, model, input_dicts):
        chosen, odd, missing = self._due(model)
        if missing:
            print(f'Species checks: {len(missing)} examples lack cell information ({_listing(missing)}). '
                  'ALF will wait for new observations before checking them.', flush=True)
        if odd:
            print(f'Species checks: left out {len(odd)} common species with an odd number of electrons '
                  f'({_listing(odd)}). To check one, give its charge or mult in species_tracking.confirm.states.',
                  flush=True)
        if not chosen:
            return
        print(f'Species checks: relaxing {len(chosen)} new species with model {model:04d} ({_listing(chosen)}).',
              flush=True)
        structures = [self._structure(name, model, *chosen[name]) for name in chosen]
        inputs = {'molecule_objects': structures, 'bonding': self.record.bonding,
                  'force_tolerance': RELAXED_FRACTION * self.settings['max_force_eV_A']}
        task = self._relax(**build_input_dict(self._relax.func, [inputs, *input_dicts], raise_on_fail=True))
        self._relaxing[model] = task, list(chosen)

    def _due(self, model):
        """The species to check with ``model``, as ``{name: (example, state)}`` with the most common first, and the
        names of those left out for an odd number of electrons or missing cell information."""
        room = self.settings['max_checks_per_model'] - sum(check['model'] == model for checks in self.checks.values()
                                                           for check in checks)
        # A slow QM calculation can span several model generations. Only its own task can settle it.
        running = {name for _, names in self._relaxing.values() for name in names}
        running.update(name for name, _, _ in self._labeling.values())
        chosen, odd, missing = {}, [], []
        for name, example in self.record.common():
            if len(chosen) >= room:
                break
            checks = self.checks.get(name, [])
            if (len(example) < 2 or name in running or len(checks) >= self.settings['max_checks_per_species']
                    or any(check['outcome'] == 'confirmed' or check['model'] == model for check in checks)):
                continue  # A single atom has nothing to relax.
            state = self._state(name)
            if state == (0, 1) and example.numbers.sum() % 2:
                odd.append(name)
            elif not has_cell_flags(example):
                missing.append(name)
            else:
                chosen[name] = example, state
        return chosen, odd, missing

    def _structure(self, name, model, example, state):
        """The species on its own. One from a frame with a cell gets a box of its own, periodic if the frame was. Its
        label then fits the run's others, and codes that need a cell have one."""
        from ase import Atoms

        charge, mult = state
        # A model that reads the state from the structure finds it in info, and the labeler in the metadata.
        atoms = Atoms(numbers=example.numbers, positions=example.positions, info={'charge': charge, 'mult': mult})
        if example.info['boxed']:
            edges = np.ptp(atoms.positions, axis=0) + self.settings['vacuum_A']
            if charge:
                edges[:] = edges.max()  # Corrections for a charged cell assume a cube.
            atoms.set_cell(edges)
            atoms.center()
            atoms.pbc = example.info['periodic']
        molecule = MoleculesObject(atoms, f'mol-{model:04d}-species-{name}')
        # One k-point along every axis, if the labeler sets a k-point spacing.
        molecule.update_metadata({'charge': charge, 'mult': mult, 'vacuum_axes': ['a', 'b', 'c']})
        return molecule

    def _to_label(self, model, relaxed):
        """Finish the checks that relaxation settled, and return the structures that kept their bonds."""
        structures = []
        for molecule, report in relaxed:
            name = molecule.get_moleculeid().split('-species-', 1)[1]
            state = self._state(name)
            if 'error' in report:
                self._finish(name, model, state, 'failed', error=report['error'])
            elif report['species'] != [name]:
                self._finish(name, model, state, 'changed', became=report['species'])
            elif not report['converged']:
                self._finish(name, model, state, 'not_relaxed')
            else:
                self._labeling[molecule.get_moleculeid()] = name, model, state
                structures.append(molecule)
        with self._only_warn():
            self._write()
        return structures

    def harvested(self, frames):
        """Remember the checks whose QM task finished, even if it returned only part of a batch."""
        if self._labeling:
            for frame in frames:
                key = frame.get_moleculeid()
                if key in self._labeling:
                    self._harvested.append(key)

    def labeled(self, results):
        """Finish checks one at a time. A bad state invalidates only that label, including for training."""
        if not self._labeling:
            return
        confirmed, finished = [], 0
        for molecule in results:
            check = self._labeling.pop(molecule.get_moleculeid(), None)
            if check is None:
                continue
            finished += 1
            try:
                if self._judge(*check, molecule):
                    confirmed.append(check[0])
            except Exception as exc:
                error = f'{type(exc).__name__}: {exc}'
                reject_label(molecule, error)
                self._finish(*check, 'failed', error=error)
        for key in self._harvested:
            check = self._labeling.pop(key, None)
            if check is not None:
                self._finish(*check, 'failed', error='The QM task failed or returned no label for this species.')
                finished += 1
        self._harvested.clear()
        if finished:
            with self._only_warn():
                self._write()
                print(f'Species checks: QM confirmed {len(confirmed)} of {finished} species'
                      f'{" (" + _listing(confirmed) + ")" if confirmed else ""}.', flush=True)

    def _judge(self, name, model, state, molecule):
        metadata = molecule.get_metadata()
        if not molecule.check_convergence():
            self._finish(name, model, state, 'failed', error=str(
                metadata.get('qm_error') or metadata.get('labeling_error') or 'The QM calculation did not converge.'))
            return False
        atoms = molecule.get_atoms()
        _require_state(name, state, metadata, 'QM label')
        _require_state(name, state, atoms.info, 'QM geometry', optional=True)
        results = molecule.get_results()
        (energy, energy_unit, _), (forces, force_unit, _) = self._energy, self._forces
        largest = float(np.linalg.norm(np.asarray(results[forces]) * force_unit, axis=1).max())
        confirmed = largest <= self.settings['max_force_eV_A']
        measured = {'qm_energy_eV': float(results[energy]) * energy_unit, 'qm_max_force_eV_A': largest}
        if confirmed:
            atoms = atoms.copy()
            atoms.info = {'species': name, 'molecule_id': molecule.get_moleculeid(), 'charge': state[0],
                          'mult': state[1], **measured}
            self._confirmed[name] = atoms
        self._finish(name, model, state, 'confirmed' if confirmed else 'large_force', **measured)
        return confirmed

    def _finish(self, name, model, state, outcome, **details):
        self.checks.setdefault(name, []).append({'model': model, 'outcome': outcome, 'charge': state[0],
                                                'mult': state[1], 'max_force_eV_A': self.settings['max_force_eV_A'],
                                                **details})

    def _write(self):
        from ase.io import write

        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self._confirmed:
            with replaced_atomically(self.confirmed_path) as temporary:
                write(temporary, list(self._confirmed.values()), format='extxyz')
        write_json_atomic(self.path, self.checks)


def _listing(names, limit=5):
    names = list(names)
    return ', '.join(names[:limit]) + (', ...' if len(names) > limit else '')

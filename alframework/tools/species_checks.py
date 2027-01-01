"""Check with QM whether the new species that sampling keeps forming hold together (``species_tracking.confirm``).

The record of :mod:`alframework.tools.species` says that a model formed a molecule. Here ALF asks whether QM agrees.
Once for each new model, :class:`SpeciesChecks` takes the most common new species that aren't confirmed, and

1. relaxes each alone with that model (:func:`alframework.samplers.species_relaxation.relax_species`);
2. compares its bonds. A species that splits or rearranges ends its check here;
3. labels the relaxed geometry with QM and follows the QM forces downhill (:mod:`alframework.tools.qm_descent`), one
   calculation at a time. Small QM forces confirm the species, and a broken or new bond ends the check.

A young model's relaxed geometry can be far from QM's, and the next models often miss it in other ways. Following the
QM forces makes the answer depend on QM, with the model saving calculations. Usable labels enter training along the
way. A check that reaches its limit leaves its last geometry for the next model to continue from.

A species without a listed state is neutral with its electrons paired, or a doublet if their number is odd. If the
singlet's calculation doesn't converge, as in many diradicals, the check goes on with the triplet.

Small forces are consistent with a stationary point. Distinguishing a minimum from a saddle takes second derivatives.
"""
import contextlib
import json
import re

import numpy as np

from alframework.tools.config import build_input_dict, finite_float, integer
from alframework.tools.files import replaced_atomically, write_json_atomic
from alframework.tools.label_hdf5 import require_ev_labels
from alframework.tools.label_validation import reject_label, validate_geometry
from alframework.tools.molecules import MoleculesObject, checked_state
from alframework.tools.qm_descent import Descent
from alframework.tools.sampled_frames import data_by_reference_settings
from alframework.tools.species import has_cell_flags, molecules
from alframework.tools.tasks import WithResourceSpecification, role_app

#: Defaults of ``species_tracking.confirm``. Forces are in eV/Å and lengths in Å.
DEFAULTS = {'max_force_eV_A': 0.1, 'max_checks_per_model': 10, 'max_checks_per_species': 3, 'max_qm_per_check': 20,
            'states': {}, 'vacuum_A': 15.0}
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
    for key in ('max_checks_per_model', 'max_checks_per_species', 'max_qm_per_check'):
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
            multiplier = finite_float(properties[key][2], f"properties_list[{key!r}] multiplier")
            if multiplier == 0:
                raise ValueError(f"species_tracking.confirm needs a nonzero properties_list[{key!r}] multiplier. "
                                 f"Received {properties[key][2]!r}. Set the conversion to eV or eV/Å.")
            return key, multiplier, properties[key][0]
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


class _Run:
    """A check in progress: a species, the model that started it and where QM has it.

    ``record`` is its entry in ``species_checks.json``, once QM has returned forces. ``atoms`` is the geometry to
    label, or the one QM is labeling.
    """

    def __init__(self, name, model, state, atoms, record=None, forces=None):
        self.name, self.model, self.state, self.atoms, self.record = name, model, state, atoms, record
        self.forces = forces  # QM forces at ``atoms``, in eV/Å, when the check continues from an earlier geometry
        self.calls = 0 if record is None else record['qm_calls']  # QM calculations so far
        self.descent = None


class SpeciesChecks:
    """Relax and label the common new species of a :class:`~alframework.tools.species.SpeciesRecord`.

    ``species_checks.json`` beside the record lists every finished check, and ``confirmed_species.xyz`` holds the
    relaxed geometry and QM energy of each confirmed species. A compatible restart keeps finished checks and
    reconsiders unfinished ones. A label with missing or inconsistent electronic state information is rejected before
    storage, as is one with a changed geometry. Only held labels can confirm a species. JSON keeps the geometry
    needed to regenerate the XYZ export, and the last geometry and forces of a check that can continue. ALF retries a
    failed result write before publishing the label shard.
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
        self.checks = {}  # each species' checks, oldest first
        self._confirmed = {}  # the relaxed geometry of each confirmed species
        self._pending = {}  # molecule ID -> (species, measured check) until storage accepts or rejects the label
        self._next = []  # structures that wait for the coordinator to send them to QM
        self._export_due = self._unsaved = False
        self._held_ids = set()
        self._load()
        from alframework.samplers.species_relaxation import relax_species

        self._relax = role_app(relax_species, sampler_task.executors)
        if isinstance(sampler_task, WithResourceSpecification):
            self._relax = WithResourceSpecification(self._relax, sampler_task.specification)
        self._relaxing = {}  # model -> (task, {molecule ID: run})
        self._labeling = {}  # molecule ID -> run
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
                        if check['outcome'] in ('pending', 'running') or 'forces' in check:
                            finite_float(check['qm_max_force_eV_A'], 'qm_max_force_eV_A', minimum=0)
                            finite_float(check['qm_energy_eV'], 'qm_energy_eV')
                            integer(check['qm_calls'], 'qm_calls', minimum=1)
                            forces = np.asarray(check['forces'], dtype=float)
                            if forces.shape != (len(self._geometry(name, check)), 3) or not np.isfinite(forces).all():
                                raise ValueError(f'the saved forces of {name} do not fit its geometry')
                        if check['outcome'] == 'pending':
                            self._pending[check['molecule_id']] = name, check
            path = self.confirmed_path
            if path.exists():
                for atoms in read(path, ':'):
                    name = atoms.info['species']
                    if (atoms.info.get('charge'), atoms.info.get('mult')) not in self._states(name):
                        _require_state(name, self._states(name)[0], atoms.info, 'Saved geometry')
                    self._confirmed[name] = atoms
            confirmed = {name: check for name, checks in self.checks.items() for check in checks
                         if check['outcome'] == 'confirmed'}
            # Earlier records kept the geometry only in the XYZ file. Never guess a missing legacy geometry.
            path = self.path
            for name, check in confirmed.items():
                if 'geometry' in check:
                    self._confirmed[name] = self._geometry(name, check)
                    self._export_due = True
            if confirmed.keys() != self._confirmed.keys():
                raise ValueError('the two files disagree on which species are confirmed')
        except Exception as exc:
            raise ValueError(f'species_tracking.confirm cannot read {path} ({type(exc).__name__}: {exc}). Move '
                             f'{self.path.name} and {self.confirmed_path.name} away to check every species '
                             'again.') from exc

    def _states(self, name):
        """The electronic states to check a species in, as ``(charge, multiplicity)``. The second, if there is one,
        is for when the first doesn't converge in QM."""
        from ase.formula import Formula

        states, formula = self.settings['states'], name.split('-')[0]
        listed = states.get(name, states.get(formula))
        if listed is not None:
            return [listed]
        return [(0, 2)] if sum(_numbers(Formula(formula))) % 2 else [(0, 1), (0, 3)]

    def _check_settings(self, name, check):
        """A different state or force limit would change the meaning of earlier checks and their budgets."""
        if not {'model', 'outcome'} <= check.keys():
            raise ValueError('a check without its model or outcome')
        saved, states = (check.get('charge'), check.get('mult')), self._states(name)
        if saved not in states:
            raise ValueError(f'species_tracking.confirm.states requests (charge, mult) '
                             f'{" or ".join(str(state) for state in states)} for {name}, previously checked with '
                             f'{saved}. Restore the previous state.')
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
        """Start the checks of a new ``model`` and return the structures that need a QM calculation.

        The coordinator calls this on every pass. ``input_dicts`` are what the sampler's tasks take their arguments
        from.
        """
        with self._only_warn():
            if model != self._model:
                self._model = model  # First, so that a failure here isn't repeated on every pass.
                self._start(model, input_dicts)
            for started, (task, runs) in list(self._relaxing.items()):
                if not task.done():
                    continue
                del self._relaxing[started]
                try:
                    relaxed = task.result()
                except Exception as exc:
                    print(f'Species checks: relaxing with model {started:04d} failed ({type(exc).__name__}: {exc}). '
                          'The next model tries these species again.', flush=True)
                else:
                    self._relaxed(relaxed, runs)
        structures, self._next = self._next, []
        return structures

    def _start(self, model, input_dicts):
        chosen, missing = self._due(model)
        if missing:
            print(f'Species checks: {len(missing)} examples lack cell information ({_listing(missing)}). '
                  'ALF will wait for new observations before checking them.', flush=True)
        if not chosen:
            return
        print(f'Species checks: relaxing {len(chosen)} new species with model {model:04d} '
              f'({_listing(run.name for run in chosen)}).', flush=True)
        structures = [self._structure(run) for run in chosen]
        inputs = {'molecule_objects': structures, 'bonding': self.record.bonding,
                  'force_tolerance': RELAXED_FRACTION * self.settings['max_force_eV_A'],
                  'labeled': [structure.get_moleculeid() for structure, run in zip(structures, chosen)
                              if run.forces is not None]}
        task = self._relax(**build_input_dict(self._relax.func, [inputs, *input_dicts], raise_on_fail=True))
        self._relaxing[model] = task, {structure.get_moleculeid(): run for structure, run in zip(structures, chosen)}

    def _due(self, model):
        """A run for each species to check with ``model``, the most common first, and the names of those left out for
        missing cell information."""
        # A check that a stop interrupted is 'running' and has no run. Any model can take it up again.
        finished = {name: [check for check in checks if check['outcome'] != 'running']
                    for name, checks in self.checks.items()}
        room = self.settings['max_checks_per_model'] - sum(check['model'] == model for checks in finished.values()
                                                           for check in checks)
        # A slow QM calculation can span several model generations. Only its own task can settle it.
        busy = {run.name for _, runs in self._relaxing.values() for run in runs.values()}
        busy.update(run.name for run in self._labeling.values())
        chosen, missing = [], []
        for name, example in self.record.common():
            if len(chosen) >= room:
                break
            checks = finished.get(name, [])
            if (len(example) < 2 or name in busy or len(checks) >= self.settings['max_checks_per_species']
                    or any(check['outcome'] == 'confirmed' or check['model'] == model for check in checks)):
                continue  # A single atom has nothing to relax.
            last = self.checks[name][-1] if self.checks.get(name) else {}
            if 'forces' in last:  # QM left off here.
                running = last['outcome'] == 'running'
                run = _Run(name, model, (last['charge'], last['mult']), self._geometry(name, last),
                           last if running else None, np.asarray(last['forces'], dtype=float))
                chosen.append(run)
            elif has_cell_flags(example):
                chosen.append(_Run(name, model, self._states(name)[0], self._alone(example, self._states(name)[0][0])))
            else:
                missing.append(name)
        return chosen, missing

    def _alone(self, example, charge):
        """The species on its own. One from a frame with a cell gets a box of its own, periodic if the frame was. Its
        label then fits the run's others, and codes that need a cell have one."""
        from ase import Atoms

        atoms = Atoms(numbers=example.numbers, positions=example.positions)
        if example.info['boxed']:
            edges = np.ptp(atoms.positions, axis=0) + self.settings['vacuum_A']
            if charge:
                edges[:] = edges.max()  # Corrections for a charged cell assume a cube.
            atoms.set_cell(edges)
            atoms.center()
            atoms.pbc = example.info['periodic']
        return atoms

    def _structure(self, run):
        """The structure of a run's next calculation."""
        charge, mult = run.state
        atoms = run.atoms.copy()
        # A model that reads the state from the structure finds it in info, and the labeler in the metadata.
        atoms.info = {'charge': charge, 'mult': mult}
        # A user can reset checks for a new electronic state while the old label is still held.
        place = f'mol-{run.model:04d}' + (f'-step-{run.calls + 1}' if run.calls else '')
        key = f'{place}-species-{run.name}'
        attempt = 0
        while key in self._held_ids:
            attempt += 1
            key = f'{place}-retry-{attempt}-species-{run.name}'
        molecule = MoleculesObject(atoms, key)
        # One k-point along every axis, if the labeler sets a k-point spacing.
        molecule.update_metadata({'charge': charge, 'mult': mult, 'vacuum_axes': ['a', 'b', 'c']})
        return molecule

    def _relaxed(self, relaxed, runs):
        """Finish the checks that relaxation settled, and send the species that kept their bonds to QM."""
        for molecule, report in relaxed:
            run = runs[molecule.get_moleculeid()]
            if 'error' in report:
                self._finish(run, 'failed', error=report['error'])
            elif report['species'] != [run.name]:
                self._finish(run, 'changed', became=report['species'])
            elif not report['converged']:
                self._finish(run, 'not_relaxed')
            else:
                run.atoms, run.descent = molecule.get_atoms().copy(), Descent(report.get('curvature'))
                self._label(run)
        with self._only_warn():
            self._write()

    def _label(self, run):
        """Send the run's next geometry to QM: one step down from where its forces are, if QM gave any."""
        if run.forces is not None and _largest(run.forces) > self.settings['max_force_eV_A']:
            run.atoms.positions += run.descent.step(run.atoms.positions, run.forces)
            became = [name for name, _ in molecules(run.atoms, **self.record.bonding)]
            if became != [run.name]:
                self._finish(run, 'changed', became=became)
                return
        structure = self._structure(run)
        run.atoms, run.forces = structure.get_atoms().copy(), None
        self._labeling[structure.get_moleculeid()] = run
        self._next.append(structure)

    def harvested(self, frames):
        """Remember the checks whose QM task finished, even if it returned only part of a batch."""
        if self._labeling:
            for frame in frames:
                key = frame.get_moleculeid()
                if key in self._labeling:
                    self._harvested.append(key)

    def resume(self, held):
        """Resolve a stop during a harvest against the pieces on disk, only after the run owns its files."""
        self._held_ids = {key for key in held.molecule_ids() if '-species-' in key}
        if self._pending:
            accepted = held.converged_ids()
            for key, (name, check) in self._pending.items():
                if key in self._held_ids:
                    self._settle(name, check, key in accepted)
                else:  # Stopped before holding this label. The check repeats it or goes on from its forces.
                    check['outcome'] = 'running'
            self._pending.clear()
            self._write()
        elif self._export_due:
            with self._only_warn():
                self._export()

    @contextlib.contextmanager
    def holding(self, results):
        """Reject mismatches before storage, then count only the labels storage accepts.

        A stop may leave just part of a harvest on disk. Save measurements as pending so a restart can recover
        each accepted label without running QM again.
        """
        if not self._labeling:
            yield
            return
        measured, finished = [], 0
        for molecule in results:
            run = self._labeling.pop(molecule.get_moleculeid(), None)
            if run is None:
                continue
            run.calls += 1
            try:
                if molecule.check_convergence():
                    self._measure(run, molecule)
                    measured.append((run, molecule))
                else:
                    metadata = molecule.get_metadata()
                    finished += self._unconverged(run, metadata.get('qm_error') or metadata.get('labeling_error'))
            except (ValueError, KeyError, TypeError, OverflowError) as exc:
                reject_label(molecule, str(exc))
                self._finish(run, 'failed', error=str(exc))
                finished += 1
        for key in self._harvested:
            run = self._labeling.pop(key, None)
            if run is not None:
                self._finish(run, 'failed', error='The QM task failed or returned no label for this species.')
                finished += 1
        self._harvested.clear()
        if self._pending:
            with self._only_warn():
                write_json_atomic(self.path, self.checks)
        yield
        confirmed = []
        for run, molecule in measured:
            del self._pending[molecule.get_moleculeid()]
            self._settle(run.name, run.record, molecule.check_convergence())
            if run.record['outcome'] == 'running':
                try:
                    self._label(run)
                except Exception as exc:
                    self._finish(run, 'failed', error=f'{type(exc).__name__}: {exc}')
            finished += run.record['outcome'] != 'running'
            if run.record['outcome'] == 'confirmed':
                confirmed.append(run.name)
        if measured or finished:
            self._unsaved = True
            with self._only_warn():
                self._write()
                if finished:
                    print(f'Species checks: QM confirmed {len(confirmed)} of {finished} species'
                          f'{" (" + _listing(confirmed) + ")" if confirmed else ""}.', flush=True)

    def _unconverged(self, run, reason):
        """Go on with the species' other state, if it has one. Returns whether the check is over instead."""
        others = self._states(run.name)[1:]
        if run.state in others or not others or run.calls >= self.settings['max_qm_per_check']:
            self._finish(run, 'failed', error=str(reason or 'The QM calculation did not converge.'))
            return True
        run.state = others[0]
        run.descent.forget()
        self._label(run)
        return False

    def _measure(self, run, molecule):
        atoms, name = molecule.get_atoms(), run.name
        _require_state(name, run.state, molecule.get_metadata(), 'QM label')
        _require_state(name, run.state, atoms.info, 'QM geometry', optional=True)
        if atoms != run.atoms:
            raise ValueError(f'QM changed the geometry of {name}. Return the submitted atoms in order, with their '
                             'original positions, cell and periodicity.')
        results = molecule.get_results()
        (energy, energy_unit, _), (forces, force_unit, _) = self._energy, self._forces
        # Squaring small force components in the labeler's precision can round their norm to zero.
        values = np.asarray(results[forces])
        run.forces = values.astype(np.result_type(values.dtype, np.float64), copy=False) * force_unit
        key = molecule.get_moleculeid()
        self._record(run, 'pending', molecule_id=key, qm_energy_eV=float(results[energy]) * energy_unit,
                     qm_max_force_eV_A=_largest(run.forces), forces=run.forces.tolist(),
                     geometry=dict(numbers=atoms.numbers.tolist(), positions=atoms.positions.tolist(),
                                   cell=atoms.cell.array.tolist(), pbc=atoms.pbc.tolist()))
        self._pending[key] = name, run.record

    def _settle(self, name, check, accepted):
        """Set the outcome of a measured check. ``running`` means that QM still has to go on."""
        if not accepted:
            _forget_geometry(check)
            check.update(outcome='failed', error='Label storage rejected the QM result.')
        elif check['qm_max_force_eV_A'] <= check['max_force_eV_A']:
            self._confirmed[name] = self._geometry(name, check)
            self._export_due = True
            check['outcome'] = 'confirmed'
            check.pop('forces')
        elif check['qm_calls'] < self.settings['max_qm_per_check']:
            check['outcome'] = 'running'
        else:
            check['outcome'] = 'large_force'

    @staticmethod
    def _geometry(name, check):
        from ase import Atoms

        keys = ('molecule_id', 'charge', 'mult', 'qm_energy_eV', 'qm_max_force_eV_A')
        info = {'species': name, **{key: check[key] for key in keys}}
        atoms = Atoms(**check['geometry'], info=info)
        validate_geometry(atoms)
        return atoms

    def _record(self, run, outcome, **details):
        """Write the run's entry, adding it after the species' earlier checks the first time."""
        if run.record is None:
            checks = self.checks.setdefault(run.name, [])
            if checks and checks[-1]['outcome'] == 'large_force':
                _forget_geometry(checks[-1])  # This check has gone on from there.
            run.record = {}
            checks.append(run.record)
        run.record.update({'model': run.model, 'outcome': outcome, 'charge': run.state[0], 'mult': run.state[1],
                           'max_force_eV_A': self.settings['max_force_eV_A'], 'qm_calls': run.calls, **details})

    def _finish(self, run, outcome, **details):
        """End a check that no stationary point settled."""
        self._record(run, outcome, **details)
        _forget_geometry(run.record)

    def before_store(self):
        """Retry a failed result write before the shard replaces the held pieces needed to recover it."""
        if self._unsaved:
            try:
                self._write()
            except OSError as exc:
                raise OSError(f'Cannot save species checks to {self.path}. Restore write access and restart '
                              'with the held labels intact.') from exc

    def _write(self):
        write_json_atomic(self.path, self.checks)
        self._unsaved = False
        if self._export_due:
            with self._only_warn():
                self._export()

    def _export(self):
        from ase.io import write

        with replaced_atomically(self.confirmed_path) as temporary:
            write(temporary, list(self._confirmed.values()), format='extxyz')
        self._export_due = False


def _largest(forces):
    """The largest force on an atom."""
    return float(np.hypot.reduce(np.abs(forces), axis=1).max())


def _forget_geometry(check):
    """Drop the geometry a check could have gone on from."""
    check.pop('geometry', None)
    check.pop('forces', None)


def _listing(names, limit=5):
    names = list(names)
    return ', '.join(names[:limit]) + (', ...' if len(names) > limit else '')

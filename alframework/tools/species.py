"""A record of the molecules that sampling forms, for spotting products and intermediates no input structure has.

The coordinator splits one frame of every trajectory into molecules by the distances between atoms, and names each
molecule by its formula and connectivity (:func:`molecules`). The builder's structures and the files in
``species_tracking.known`` give the known species. :class:`SpeciesRecord` writes every other one to a file with an
example structure. Hot chemistry forms many fragments that appear once, and their number grows with the run, so the
species in at least ``common_fraction`` of the frames also go to a short file of their own. A fraction keeps that file
short in a long run, where a fixed number of frames would not. The record only reads what samplers return, so sampling
and labeling are the same with or without it.

A name depends on which atoms are bonded. Conformers, stereoisomers, charges and spin states share one.
"""
import contextlib
import glob
import hashlib
import json
import time
from functools import lru_cache
from pathlib import Path

import numpy as np

from alframework.tools.config import finite_float, integer
from alframework.tools.files import replaced_atomically, resolve_path, write_json_atomic
from alframework.tools.label_validation import validate_geometry
from alframework.tools.trajectory_summary import MODEL_IN_ID

#: Bonds are this many times the sum of two covalent radii or shorter, and other distances at least the second value.
#: Equilibrium bonds stay below about 1.15, and atoms two bonds apart above about 1.35.
BOND_SCALES = (1.25, 1.35)
#: New species in at least this fraction of the recorded frames are common.
COMMON_FRACTION = 0.01
#: Larger connected groups, such as polymers, surfaces and crystals, aren't named. The cost grows with the square.
MAX_ATOMS = 1000
#: At most this many new species are recorded, which bounds the coordinator's memory and the size of the files.
MAX_NEW_SPECIES = 100_000
#: ``species.json`` and ``common_species.xyz`` are written whole. The next write waits this many times as long as the
#: last one took, so that a long record takes about 1% of the coordinator's time.
WRITE_SPACING = 100
#: Metadata a tracked structure takes through sampling: its species and its periodic directions.
START = 'species_tracking'


def _digest(*parts):
    return hashlib.blake2b(b'|'.join(parts), digest_size=8).digest()


@lru_cache(maxsize=4096)
def _species_name(numbers, bonds):
    """Name a molecule from the bytes of its atomic numbers and bonded pairs. Atom order doesn't matter.

    Each atom starts from its element and every bond in the molecule, described by the elements at its two ends and how
    many bonds away they are. It then takes in its neighbors' labels until no more atoms can be told apart
    (Weisfeiler-Lehman refinement). Refinement alone confuses some ring systems, such as decalin and bicyclopentyl.
    """
    from ase.formula import Formula
    from ase.symbols import Symbols
    from scipy.sparse import coo_array
    from scipy.sparse.csgraph import shortest_path

    numbers = np.frombuffer(numbers, dtype=np.int64)
    first, second = np.frombuffer(bonds, dtype=np.int64).reshape(2, -1)
    count = len(numbers)
    graph = coo_array((np.ones(len(first)), (first, second)), shape=(count, count)).tocsr()
    apart = shortest_path(graph, directed=False, unweighted=True).astype(np.int64)
    ends = np.sort(np.stack([apart[:, end] * 1000 + numbers[end] for end in (first, second)]), axis=0)
    seen = np.sort(ends[0] * 10**7 + ends[1], axis=1)
    labels = [_digest(number.tobytes(), row.tobytes()) for number, row in zip(numbers, seen)]
    neighbors = [np.flatnonzero(row == 1) for row in apart]
    distinct = 0
    while len(set(labels)) > distinct:
        distinct = len(set(labels))
        labels = [_digest(label, *sorted(labels[atom] for atom in near)) for label, near in zip(labels, neighbors)]
    formula = Formula(str(Symbols(numbers))).format('hill')
    return f'{formula}-{_digest(*sorted(labels)).hex()[:10]}'


def molecules(atoms, bond_scales=BOND_SCALES, unbonded_elements=()):
    """Split a structure into its molecules.

    Args:
        atoms (ase.Atoms): The structure. Molecules can cross its periodic boundaries.
        bond_scales (tuple): Pairs up to the first multiple of their summed covalent radii are bonded, and pairs from
            the second on are not. Between them, the bond is unclear.
        unbonded_elements (list): Symbols of elements that never bond, such as metal ions in a solvent.

    Returns:
        (list): ``(name, molecule)`` for each connected group of atoms. ``molecule`` is an ``ase.Atoms`` in one piece.
        ``name`` is ``None`` for a group with an unclear bond, more than ``MAX_ATOMS`` atoms, or bonds to its own
        periodic images.
    """
    from ase import Atoms
    from ase.data import atomic_numbers, covalent_radii
    from ase.neighborlist import neighbor_list
    from scipy.sparse import coo_array
    from scipy.sparse.csgraph import breadth_first_order, connected_components

    bonded, separate = bond_scales
    radii = covalent_radii[atoms.numbers]
    first, second, distance, shift = neighbor_list('ijdS', atoms, separate * radii)
    if unbonded_elements:
        ions = np.isin(atoms.numbers, [atomic_numbers[symbol] for symbol in unbonded_elements])
        keep = ~(ions[first] | ions[second])
        first, second, distance, shift = first[keep], second[keep], distance[keep], shift[keep]
    clear = distance <= bonded * (radii[first] + radii[second])
    graph = coo_array((np.ones(len(first)), (first, second)), shape=(len(atoms), len(atoms))).tocsr()
    count, group = connected_components(graph, directed=False)
    named = np.ones(count, dtype=bool)
    named[group[first[~clear]]] = False
    named[np.bincount(group, minlength=count) > MAX_ATOMS] = False

    # Follow the bonds from one atom of each molecule, adding up the cells they cross. An extra node joined to those
    # atoms lets one search visit every molecule, so the time stays proportional to the number of atoms.
    cells = np.zeros((len(atoms), 3), dtype=np.int64)
    if shift.any():
        extra, starts = len(atoms), np.unique(group, return_index=True)[1]
        rooted = coo_array((np.ones(len(first) + count), (np.concatenate([first, np.full(count, extra)]),
                                                          np.concatenate([second, starts]))),
                           shape=(extra + 1, extra + 1)).tocsr()
        order, previous = breadth_first_order(rooted, extra)
        crossed = dict(zip(zip(first.tolist(), second.tolist()), shift))
        for atom, before in zip(order[1 + count:].tolist(), previous[order[1 + count:]].tolist()):
            cells[atom] = cells[before] + crossed[before, atom]
        # A group that comes back to an atom in another cell never ends.
        named[group[first[(cells[first] + shift != cells[second]).any(axis=1)]]] = False
    positions = atoms.positions + cells @ np.asarray(atoms.cell)

    # One pass over the atoms and one over the bonds, each sorted by molecule.
    place = np.zeros(len(atoms), dtype=np.int64)
    members = np.split(np.argsort(group, kind='stable'), np.cumsum(np.bincount(group, minlength=count))[:-1])
    for atoms_of_one in members:
        place[atoms_of_one] = np.arange(len(atoms_of_one))
    once = np.flatnonzero(first < second)
    once = once[np.argsort(group[first[once]], kind='stable')]
    ends = np.cumsum(np.bincount(group[first[once]], minlength=count))[:-1]
    bonds = np.split(np.stack([place[first[once]], place[second[once]]]), ends, axis=1)
    found = []
    for index, atoms_of_one in enumerate(members):
        numbers = atoms.numbers[atoms_of_one]
        name = _species_name(numbers.astype(np.int64).tobytes(), bonds[index].tobytes()) if named[index] else None
        found.append((name, Atoms(numbers=numbers, positions=positions[atoms_of_one])))
    return found


def has_cell_flags(example):
    """Older examples have no record of the cell or periodicity of the original frame."""
    return all(isinstance(example.info.get(key), (bool, np.bool_)) for key in ('boxed', 'periodic'))


def species_settings(master_config):
    """Return the validated ``species_tracking`` settings of a master configuration, or ``None`` when it has none."""
    from ase.data import atomic_numbers

    block = (master_config or {}).get('species_tracking')
    if block is None:
        return None
    if not isinstance(block, dict):
        raise ValueError(f'species_tracking must be a dictionary with a directory; received {block!r}.')
    settings = {'directory': None, 'known': [], 'common_fraction': COMMON_FRACTION, 'bond_scales': list(BOND_SCALES),
                'unbonded_elements': [], 'confirm': None}
    unknown = set(block) - set(settings)
    if unknown:
        raise ValueError(f'Unknown species_tracking settings {sorted(unknown)}; available: {sorted(settings)}.')
    settings.update(block)
    if not isinstance(settings['directory'], str) or not settings['directory']:
        raise ValueError(f"species_tracking.directory must name a directory; received {settings['directory']!r}.")
    for key, meaning in (('known', 'structure files'), ('unbonded_elements', 'element symbols')):
        if not isinstance(settings[key], (list, tuple)) or any(not isinstance(item, str) for item in settings[key]):
            raise ValueError(f'species_tracking.{key} must be a list of {meaning}; received {settings[key]!r}.')
    wrong = [symbol for symbol in settings['unbonded_elements'] if symbol not in atomic_numbers]
    if wrong:
        raise ValueError(f'species_tracking.unbonded_elements must be element symbols; received {wrong!r}.')
    settings['unbonded_elements'] = sorted(settings['unbonded_elements'])
    scales = settings['bond_scales']
    if not isinstance(scales, (list, tuple)) or len(scales) != 2:
        raise ValueError(f'species_tracking.bond_scales must be two numbers; received {scales!r}.')
    scales = [finite_float(scale, 'species_tracking.bond_scales', positive=True) for scale in scales]
    if scales[0] > scales[1]:
        raise ValueError(f'species_tracking.bond_scales must not decrease; received {scales!r}.')
    fraction = finite_float(settings['common_fraction'], 'species_tracking.common_fraction', maximum=1, positive=True)
    return dict(settings, bond_scales=scales, common_fraction=fraction)


class SpeciesRecord:
    """The species a run has seen, in ``species.json``, with an example of each new one in ``new_species.xyz`` and of
    each common new one in ``common_species.xyz``.

    During sampling a species can only become common in a frame that has it, and that frame gives its example. Only
    common examples stay in memory. Lowering ``common_fraction`` on restart can also make a species common. The first
    write then retrieves its example from ``new_species.xyz``.

    Opening the record writes nothing, so ``--check_config`` can check it. A failure while recording prints one warning
    and never stops the run. :meth:`write` spaces out the writes of a long record, so the coordinator calls it on
    every pass, and once more when it exits.
    """

    def __init__(self, settings, master_directory=None):
        self.bonding = {key: settings[key] for key in ('bond_scales', 'unbonded_elements')}
        self.path = Path(resolve_path(settings['directory'], master_directory)) / 'species.json'
        self.examples = self.path.with_name('new_species.xyz')
        self.common_path = self.path.with_name('common_species.xyz')
        self.common_fraction = settings['common_fraction']
        self.frames = self.unnamed = 0
        self.species = {}
        self._examples_to_write = []
        self._common = {}  # an example of each common new species
        self._warned = self._full = False
        self._next_write = 0.0
        if self.path.exists():
            self._load()
        for pattern in settings['known']:
            self._read_known(str(resolve_path(pattern, master_directory)))
        self._new_species = sum(entry['source'] == 'sampled' for entry in self.species.values())
        common = {name for name in self.species if self._is_common(name)}
        self._missing_examples = common.difference(self._common)
        self._changed = common != self._common.keys()

    def _load(self):
        from ase.io import read

        try:
            saved = json.loads(self.path.read_text())
            bonding = {key: saved[key] for key in self.bonding}
            self.frames, self.unnamed, self.species = saved['frames'], saved['frames_with_unnamed'], saved['species']
        except (ValueError, KeyError, TypeError) as exc:
            raise ValueError(f'species_tracking cannot read {self.path} ({type(exc).__name__}: {exc}). Move it away to '
                             'start a new record.') from exc
        for key, value in self.bonding.items():
            if bonding[key] != value:
                raise ValueError(f'species_tracking.{key} is {value}, but {self.path} was recorded with '
                                 f'{bonding[key]}. Restore the setting or choose another species_tracking.directory.')
        if self.common_path.exists():
            try:
                self._common = {atoms.info['species']: atoms for atoms in read(self.common_path, ':')}
            except Exception as exc:
                raise ValueError(f'species_tracking cannot read {self.common_path} ({type(exc).__name__}: {exc}). Move '
                                 'it away so ALF can rebuild it from new_species.xyz.') from exc

    def common(self):
        """``(name, example)`` of each species on the short list, most common first."""
        names = sorted(filter(self._is_common, self._common), key=lambda name: -self.species[name]['frames'])
        return [(name, self._common[name]) for name in names]

    def _is_common(self, name):
        entry = self.species.get(name)
        return (entry is not None and entry['source'] == 'sampled'
                and entry['frames'] >= self.common_fraction * self.frames)

    def _read_known(self, pattern):
        from ase.io import iread

        paths = sorted(glob.glob(pattern))
        if not paths:
            raise ValueError(f'species_tracking.known {pattern!r} matches no file.')
        for path in paths:
            try:
                structures = list(iread(path, index=':'))
            except Exception as exc:
                raise ValueError(f'species_tracking.known names {path}, which ASE cannot read '
                                 f'({type(exc).__name__}: {exc}).') from exc
            for atoms in structures:
                for name in self._names(atoms):
                    self._entry(name, 'known')['source'] = 'known'

    def _names(self, atoms):
        return sorted({name for name, _ in molecules(atoms, **self.bonding) if name is not None})

    def _entry(self, name, source):
        return self.species.setdefault(name, {'source': source, 'frames': 0})

    @contextlib.contextmanager
    def _only_warn(self):
        try:
            yield
        except Exception as exc:
            if not self._warned:
                print(f'Could not update the species record {self.path}: {type(exc).__name__}: {exc}', flush=True)
                self._warned = True

    def start(self, molecule):
        """Learn the species of a structure from the builder, before it is sampled."""
        with self._only_warn():
            metadata, atoms = molecule.get_metadata(), molecule.get_atoms()
            # A reaction's transition state isn't a species. Its two ends are.
            ends = [metadata[key] for key in ('reactant', 'product') if key in metadata]
            names = sorted({name for structure in ends or [atoms] for name in self._names(structure)})
            for name in names:
                entry = self._entry(name, 'builder')
                if entry['source'] == 'sampled':  # formed before the builder first made it
                    entry['source'] = 'builder'
                    self._new_species -= 1
            molecule.update_metadata({START: {'species': names, 'pbc': atoms.pbc.tolist()}})

    def record(self, results):
        """Record the species in one frame of each sampler result."""
        new = []
        for molecule in results:
            with self._only_warn():
                atoms = _frame(molecule)
                if atoms is not None:
                    new += self._record_frame(molecule, atoms)
                    self._changed = True
        self._examples_to_write += new
        if new:
            with self._only_warn():
                names = ', '.join(example.info['species'] for example in new[:5]) + (', ...' if len(new) > 5 else '')
                print(f'Species tracking: {len(new)} new species ({names}). Examples are in {self.examples}.',
                      flush=True)
        self.write()

    def write(self, final=False):
        """Write what changed since the last write, if enough time has passed or this is the final write."""
        from ase.io import write

        if not self._changed or (time.monotonic() < self._next_write and not final):
            return
        if self._missing_examples:
            with self._only_warn():
                self._restore_examples()
            self._missing_examples.clear()  # Don't rescan a damaged archive on every pass.
        with self._only_warn():
            self.path.parent.mkdir(parents=True, exist_ok=True)
            if self._examples_to_write:
                write(self.examples, self._examples_to_write, format='extxyz', append=True)
                self._examples_to_write = []
            started = time.monotonic()
            common_first = dict(sorted(self.species.items(), key=lambda item: -item[1]['frames']))
            write_json_atomic(self.path, {**self.bonding, 'frames': self.frames, 'frames_with_unnamed': self.unnamed,
                                          'species': common_first})
            self._write_common(name for name in common_first if self._is_common(name))
            finished = time.monotonic()
            self._changed, self._next_write = False, finished + WRITE_SPACING * (finished - started)

    def _restore_examples(self):
        """On restart, stream the archive once and keep only missing examples for the short list."""
        from ase.io import iread

        self._missing_examples.difference_update(self._common)
        if not self._missing_examples:
            return
        for example in iread(self.examples, index=':', format='extxyz'):
            name = example.info.get('species')
            if name in self._missing_examples:
                self._common[name] = example
                self._missing_examples.remove(name)
                if not self._missing_examples:
                    return
        raise ValueError(f'{self.examples} lacks examples of {len(self._missing_examples)} common species. '
                         'ALF will add them to the short list when they appear again.')

    def _write_common(self, names):
        from ase.io import write

        self._common = {name: self._common[name] for name in names if name in self._common}
        for name, example in self._common.items():
            example.info['frames'] = self.species[name]['frames']
        if self._common:
            with replaced_atomically(self.common_path) as temporary:
                write(temporary, list(self._common.values()), format='extxyz')
        else:
            self.common_path.unlink(missing_ok=True)  # ASE can't read an empty file

    def _record_frame(self, molecule, atoms):
        """Count the species in one frame and return an example of each new one."""
        # Read the entire frame before updating any counts. A malformed result can then be skipped on its own.
        validate_geometry(atoms)
        moleculeid, metadata = molecule.get_moleculeid(), molecule.get_metadata()
        if not isinstance(moleculeid, str):
            raise ValueError(f'The molecule ID must be a string, received {moleculeid!r}.')
        started_from = metadata.get(START, {}).get('species', [])
        if not isinstance(started_from, list) or not all(isinstance(name, str) for name in started_from):
            raise ValueError(f'{START}.species must be a list of names, received {started_from!r}.')
        model = metadata.get('sampling_model_id')
        if model is None:
            match = MODEL_IN_ID.match(moleculeid)
            model = int(match.group(1)) if match else None
        else:
            model = integer(model, 'sampling_model_id')
        found = molecules(atoms, **self.bonding)
        self.frames += 1
        self.unnamed += any(name is None for name, _ in found)
        new = []
        for name, example in {name: example for name, example in found if name is not None}.items():
            if name not in self.species:
                if self._new_species >= MAX_NEW_SPECIES:
                    self._stop_adding()
                    continue
                self._new_species += 1
                self._entry(name, 'sampled').update(first_molecule_id=moleculeid, first_model=model,
                                                    started_from=started_from)
                new.append(example)
            self.species[name]['frames'] += 1
            self.species[name]['last_molecule_id'] = moleculeid
            example.info.update(species=name, molecule_id=moleculeid, periodic=bool(atoms.pbc.any()),
                                boxed=bool(atoms.cell.rank))
            if (name not in self._common or not has_cell_flags(self._common[name])) and self._is_common(name):
                self._common[name] = example
        return new

    def _stop_adding(self):
        if not self._full:
            print(f'Species tracking: {self.path} has {self._new_species:,} new species, the most it keeps. Their '
                  'counts still grow, but further new species are left out.', flush=True)
            self._full = True


def _frame(molecule):
    """The frame a sampler returns for labeling, or else its trajectory's last one, from full metadata."""
    from ase import Atoms

    atoms, metadata = molecule.get_atoms(), molecule.get_metadata()
    if metadata.get('distcrit'):
        return None  # Atoms closer than distcut would look bonded.
    if atoms is not None:
        return atoms
    if (START not in metadata or not {'chemical_symbols', 'positions', 'cell'} <= metadata.keys()
            or metadata.get('trajectory_outcome', 'completed') not in ('completed', 'eligible')):
        return None  # Compact metadata has no positions, and a failed trajectory's last frame isn't chemistry.
    return Atoms(metadata['chemical_symbols'], positions=metadata['positions'], cell=metadata['cell'],
                 pbc=metadata[START]['pbc'])

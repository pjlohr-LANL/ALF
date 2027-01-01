"""Geometry builders: condensed-phase and salt builders, external geometry import, and RDKit seed
preparation.

Tests that call RDKit skip without it.
"""

import concurrent.futures
import hashlib
import itertools
import json
import os
import random
import re
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from ase.data import atomic_numbers
from ase.io import write

from alframework.builders import rdkit_molecules_builder as seed
from alframework.builders.builders import simple_condensed_phase_builder_task, simple_multi_condensed_phase_builder_task
from alframework.builders.moltensalt_builder import (
    atomic_system_builder,
    construct_simulation_box,
    create_atomic_system,
    to_mic,
)
from alframework.builders.external_geometry_builder import (
    build_external_geometries,
    external_geometry_builder_task,
    geometry_manifest,
)
from alframework.tools.molecules import MoleculesObject


@pytest.mark.parametrize(
    "atom_charges,target_num_atoms",
    [
        ({"Na": 1, "Cl": -1}, 8),
        ({"Mg": 2, "Cl": -1}, 9),
        ({"Ca": 2, "F": -1, "O": -2}, 10),
    ],
    ids=["NaCl", "MgCl2", "CaFO"],
)
def test_atomic_system_is_charge_neutral(atom_charges, target_num_atoms):
    random.seed(1)

    system = create_atomic_system(atom_charges, target_num_atoms)

    total_charge = sum(atom_charges[atom] * count for atom, count in system.items())
    assert total_charge == 0
    assert sum(system.values()) >= target_num_atoms - 1
    assert set(system).issubset(atom_charges)


def test_distances_wrap_to_minimum_image():
    distances = np.array([[5.5, -5.5, 0.0], [1.0, 2.0, -6.0]])

    np.testing.assert_allclose(to_mic(distances, box_length=10.0), [[-4.5, 4.5, 0.0], [1.0, 2.0, 4.0]])


def test_box_respects_minimum_distance():
    np.random.seed(5)
    coords = construct_simulation_box(
        {"Na": 2, "Cl": 2},
        min_distance=1.0,
        box_length=8.0,
        scale_coords=False,
        max_iter=20,
        max_tries=5,
    )

    assert coords.shape == (4, 3)
    assert np.all(coords >= 0.0)
    assert np.all(coords < 8.0)
    for first, second in itertools.combinations(coords, 2):
        assert np.linalg.norm(to_mic(first - second, 8.0)) > 1.0


def test_box_can_return_scaled_coordinates():
    np.random.seed(5)
    coords = construct_simulation_box(
        {"Na": 1, "Cl": 1},
        min_distance=1.0,
        box_length=8.0,
        scale_coords=True,
    )

    assert coords.shape == (2, 3)
    assert np.all(coords >= 0.0)
    assert np.all(coords <= 1.0)


def test_overfull_box_is_rejected():
    with pytest.raises(ValueError, match="Density is too high"):
        construct_simulation_box({"Na": 10}, min_distance=2.0, box_length=3.0)


def test_salt_builder_returns_periodic_neutral_atoms():
    random.seed(2)
    np.random.seed(2)

    atom_charges = {"Na": 1, "Cl": -1}
    target_num_atoms = 4
    atoms = atomic_system_builder(atom_charges, target_num_atoms=target_num_atoms, min_distance=0.8, box_length=8.0)
    molecule = MoleculesObject(atoms, "salt")

    assert atoms.pbc.all()
    np.testing.assert_allclose(atoms.cell.lengths(), [8.0, 8.0, 8.0])
    assert len(atoms) >= target_num_atoms - 1
    assert len(molecule) == len(atoms)
    assert set(atoms.get_chemical_symbols()).issubset(atom_charges)
    assert sum(atom_charges[symbol] for symbol in atoms.get_chemical_symbols()) == 0


def test_condensed_phase_builders_keep_main_s_periodicity():
    """The single-structure task builds periodic boxes, and the multi-structure task clusters, as on ALF main."""

    library = (
        str(Path(__file__).resolve().parents[1] / "examples" / "simple_water_multi_builder" / "fragment_library") + "/"
    )
    settings = {
        "molecule_library_dir": library,
        "cell_range": [[6.0, 6.0]] * 3,
        "solute_molecule_options": [["water.xyz"]],
        "Rrange": [0.5, 0.5],
    }
    builder_config = {"solvent_molecules": {"water.xyz": 1.0}, "min_dist": 1.25, "max_patience": 50}
    random.seed(3)
    np.random.seed(3)

    single = simple_condensed_phase_builder_task.func("single-0", builder_config, **settings)
    multi = simple_multi_condensed_phase_builder_task.func(["multi-0", "multi-1"], builder_config, **settings)

    assert single.get_atoms().pbc.all()
    assert [system.get_moleculeid() for system in multi] == ["multi-0", "multi-1"]
    for system in multi:
        assert not system.get_atoms().pbc.any()
    periodic = simple_multi_condensed_phase_builder_task.func(["multi-0"], builder_config, periodic=True, **settings)
    assert periodic[0].get_atoms().pbc.all()


def _water_library_settings():
    library = (
        str(Path(__file__).resolve().parents[1] / "examples" / "simple_water_multi_builder" / "fragment_library") + "/"
    )
    return {"molecule_library_dir": library, "cell_range": [[6.0, 7.0]] * 3,
            "solute_molecule_options": [["water.xyz"]], "Rrange": [0.4, 0.6]}


def _positions(build):
    atoms = build.get_atoms() if hasattr(build, "get_atoms") else build[0].get_atoms()
    return np.concatenate([atoms.cell.array.ravel(), atoms.positions.ravel()])


@pytest.mark.base_only
@pytest.mark.slow
def test_molten_salt_composition_is_the_same_in_every_process_for_the_same_seed():
    """Python randomizes string hashing per process; the composition must not depend on it."""
    script = (
        "from alframework.builders.moltensalt_builder import create_atomic_system\n"
        "from alframework.builders.rng import builder_rng\n"
        "charges = {'Li': 1, 'Na': 1, 'K': 1, 'F': -1, 'Cl': -1}\n"
        "print(create_atomic_system(charges, 40, rng=builder_rng({'seed': 0}, 'mol-1')))\n"
    )
    root = str(Path(__file__).resolve().parents[1])
    outputs = set()
    for hash_seed in ("1", "2", "3"):
        env = {**os.environ, "PYTHONHASHSEED": hash_seed,
               "PYTHONPATH": os.pathsep.join(filter(None, [root, os.environ.get("PYTHONPATH")]))}
        result = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, check=True)
        outputs.add(result.stdout)

    assert len(outputs) == 1


@pytest.mark.base_only
@pytest.mark.slow
@pytest.mark.parametrize("module,call", [
    ("reactive_builder", "load_reactive_task.func('mol-0', dict(N_reactions=1, molecule_library_dir='.', "
                         "r_files='structure.xyz', ts_files='structure.xyz', p_files='structure.xyz'))"),
    ("defect_crystal_builder", "defect_cell_builder_task.func('mol-0', './', maxAt=64)"),
])
def test_a_file_reading_builder_runs_in_a_process_that_imported_only_its_module(tmp_path, module, call):
    """A Parsl worker starts this way: nothing else has loaded the ASE submodules the builder uses."""
    crystal = Atoms("NaCl", positions=[[0, 0, 0], [2.8, 0, 0]], cell=[5.6, 4, 4], pbc=True)
    write(tmp_path / "structure.xyz", crystal)
    write(tmp_path / "structure.cfg", crystal)
    script = (f"from alframework.builders import {module} as builder\n"
              f"result = builder.{call}\n"
              "getattr(result, 'reraise', lambda: None)()\n"
              "print(len(result.get_atoms()))\n")
    root = str(Path(__file__).resolve().parents[1])
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, [root, os.environ.get("PYTHONPATH")]))}
    result = subprocess.run([sys.executable, "-c", script], cwd=tmp_path, env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert int(result.stdout.split()[-1]) >= len(crystal)


def test_molten_salt_builder_adds_neutral_species_without_balancing_with_them():
    system = create_atomic_system({"Na": 1, "Cl": -1, "Ar": 0}, 30, rng=np.random.default_rng(0))

    assert system["Na"] == system["Cl"]
    assert sum(system.values()) >= 29
    assert create_atomic_system({"Ti": 0, "Al": 0}, 10, rng=np.random.default_rng(0))


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"atom_charges": {"Na": 1}}, "both a positive and a negative"),
        ({"atom_charges": {"Na": 1.5, "Cl": -1}}, "integer formal charge"),
        ({"atom_charges": {"Xx": 1, "Cl": -1}}, "not an element symbol"),
        ({"target_num_atoms": 0}, "target_num_atoms"),
        ({"min_distance": -1.0}, "min_distance"),
        ({"box_length_range": [8.5]}, "box_length_range"),
        ({"box_length_range": [5.0, 13.0]}, "too small"),
    ],
)
def test_molten_salt_builder_rejects_unbuildable_settings_at_startup(change, message):
    from alframework.builders.moltensalt_builder import validate_atomic_system_config

    example = Path(__file__).resolve().parents[1] / "examples" / "molten_salt" / "builder_config.json"
    config = json.loads(example.read_text())
    validate_atomic_system_config(config)

    with pytest.raises(ValueError, match=message):
        validate_atomic_system_config({**config, **change})


def test_molten_salt_builder_places_the_same_atoms_with_fractional_or_cartesian_coordinates():
    def build(scale_coords):
        return atomic_system_builder({"Na": 1, "Cl": -1}, 20, min_distance=1.8, box_length=10.0,
                                     scale_coords=scale_coords, rng=np.random.default_rng(3))

    cartesian, fractional = build(False), build(True)
    np.testing.assert_allclose(fractional.positions, cartesian.positions, atol=1e-10)
    for atoms in (cartesian, fractional):
        distances = atoms.get_all_distances(mic=True)
        assert distances[np.triu_indices(len(atoms), 1)].min() >= 1.8


def test_molten_salt_builder_task_keeps_its_import_path_in_builders():
    """Configurations that name alframework.builders.builders.atomic_system_task get the molten salt builder's task."""
    from alframework.builders import builders, moltensalt_builder

    assert builders.atomic_system_task is moltensalt_builder.atomic_system_task


@pytest.mark.parametrize("builder", ["simple", "multi", "atomic", "TiAl"])
def test_older_builders_give_the_same_structure_for_the_same_id_and_seed(builder):
    from alframework.builders.builders import TiAl_builder_task
    from alframework.builders.moltensalt_builder import atomic_system_task

    config = {"solvent_molecules": {"water.xyz": 1.0}, "min_dist": 1.25, "max_patience": 50, "seed": 4}
    build = {
        "simple": lambda i, c: simple_condensed_phase_builder_task.func(i, c, **_water_library_settings()),
        "multi": lambda i, c: simple_multi_condensed_phase_builder_task.func([i], c, **_water_library_settings()),
        "atomic": lambda i, c: atomic_system_task.func(i, {"Na": 1, "Cl": -1}, 8, 1.5, [8.0, 9.0], builder_config=c),
        "TiAl": lambda i, c: TiAl_builder_task.func(i, 8, 1.5, [8.0, 9.0], builder_config=c),
    }[builder]
    random.seed(0)
    np.random.seed(0)
    first = _positions(build("mol-0000-0000000001", config))
    random.seed(1)  # The global generators no longer matter.
    np.random.seed(1)
    np.testing.assert_array_equal(_positions(build("mol-0000-0000000001", config)), first)
    other = _positions(build("mol-0000-0000000002", config))
    assert other.shape != first.shape or not np.array_equal(other, first)
    reseeded = _positions(build("mol-0000-0000000001", dict(config, seed=5)))
    assert reseeded.shape != first.shape or not np.array_equal(reseeded, first)


def test_condensed_phase_builders_can_build_clusters(tmp_path):
    """``"periodic": false`` in the builder configuration gives a cluster that is stored, and read back, as one."""
    from alframework.ml_interfaces.fine_tuning import shard_atoms
    from alframework.tools.config import build_input_dict
    from alframework.tools.data_shards import store_current_data

    library = str(Path(__file__).resolve().parents[1] / "examples" / "simple_water" / "fragment_library") + "/"
    builder_config = {"molecule_library_dir": library, "cell_range": [[6.0, 6.0]] * 3,
                      "solute_molecule_options": [["water.xyz"]], "Rrange": [0.9, 0.9],
                      "solvent_molecules": {"water.xyz": 1.0}, "min_dist": 1.25, "max_patience": 50,
                      "periodic": False}
    random.seed(4)
    np.random.seed(4)
    systems = []
    for task, ids in ((simple_condensed_phase_builder_task, {"moleculeid": "mol-0000-0000000000"}),
                      (simple_multi_condensed_phase_builder_task, {"moleculeids": ["mol-0000-0000000001"]})):
        built = task.func(**build_input_dict(task.func, [dict(ids, builder_config=builder_config), builder_config],
                                             raise_on_fail=True))
        systems.extend(built if isinstance(built, list) else [built])
    for system in systems:
        atoms = system.get_atoms()
        assert not atoms.pbc.any() and np.allclose(atoms.cell.lengths(), 6.0) and len(atoms) > 3
        distances = atoms.get_all_distances()
        molecule = np.arange(len(atoms)) // 3  # Waters, three atoms each, in order.
        assert distances[molecule[:, None] != molecule[None, :]].min() >= 1.25
        system.store_results({"energy": -1.0, "forces": np.zeros((len(atoms), 3))})
        system.set_converged_flag(True)

    shard = tmp_path / "data-0000.h5"
    store_current_data(str(shard), systems, {"energy": ["energy", "system", 1.0], "forces": ["forces", "atomic", 1.0]})
    with h5py.File(shard) as h:
        assert all("cell" not in h[name] for name in h)
    assert [atoms.pbc.any() for atoms in shard_atoms([shard])] == [False, False]


@pytest.fixture
def geometry_sources(tmp_path):
    atoms = Atoms("OHH", positions=[[0, 0, 0], [0.95, 0, 0], [0, 0.95, 0]], cell=np.eye(3) * 8, pbc=[True, False, True])
    atoms.set_array("topology_atom_ids", np.arange(3))
    atoms.calc = SinglePointCalculator(atoms, energy=-42.0, forces=np.ones((3, 3)))
    write(tmp_path / "source.xyz", atoms, format="extxyz")
    permutation = [0, 2, 1]
    with h5py.File(tmp_path / "source.h5", "w") as h:
        g = h.create_group("water")
        g["coordinates"] = [atoms.positions[permutation]]
        g["species"] = np.array(["O", "H", "H"], dtype="S")
        g["topology_atom_ids"] = [permutation]
        g["_id"] = np.array(["source-water"], dtype="S")
        g["energy"] = [-123.0]
        g["forces"] = np.ones((1, 3, 3))
    return tmp_path


def test_external_geometry_drops_old_labels(geometry_sources):
    config = dict(sources=["source.xyz", "source.h5"], selection_mode="sequential")
    items = external_geometry_builder_task.func(
        moleculeid="ignored",
        moleculeids=["new-0", "new-1"],
        builder_config=config,
        master_directory=str(geometry_sources),
    )
    assert [m.get_moleculeid() for m in items] == ["new-0", "new-1"]
    for item in items:
        assert item.get_results() == {} and item.converged is None
        assert item.atoms.calc is None and item.atoms.info == {}
        assert len(item.get_metadata()["geometry_source_sha256"]) == 64
    np.testing.assert_array_equal(items[0].atoms.pbc, [True, False, True])
    np.testing.assert_allclose(items[0].atoms.cell, np.eye(3) * 8)
    np.testing.assert_array_equal(items[1].atoms.arrays["topology_atom_ids"], [0, 2, 1])
    assert items[1].get_metadata()["geometry_source_id"] == "source-water"
    single = external_geometry_builder_task.func("new-1", builder_config=config, master_directory=str(geometry_sources))
    np.testing.assert_allclose(single.atoms.positions, items[1].atoms.positions)


def test_external_geometry_hash_selection_depends_only_on_id(geometry_sources):
    config = dict(sources=["source.xyz", "source.h5"], selection_seed=19)
    a = build_external_geometries(["a", "b", "c"], config, str(geometry_sources))
    b = build_external_geometries(["c", "a"], config, str(geometry_sources))
    for x, y in [(a[2], b[0]), (a[0], b[1])]:
        assert x.get_metadata() == y.get_metadata()
        np.testing.assert_array_equal(x.atoms.positions, y.atoms.positions)


def numbered_frames(path, count):
    """An extended XYZ file whose frame ``n`` holds one He atom at x = n angstroms."""
    write(path, [Atoms("He", positions=[[float(n), 0, 0]]) for n in range(count)], format="extxyz")


def picked_frames(directory, ids, config, **options):
    built = build_external_geometries(ids, dict(config, sources=["a.xyz", "b.xyz"]), str(directory), **options)
    return [(Path(m.get_metadata()["geometry_source"]).name, int(m.atoms.positions[0, 0])) for m in built], built


def test_shuffled_external_geometries_use_every_frame_once_before_repeating_one(tmp_path):
    numbered_frames(tmp_path / "a.xyz", 12)
    numbered_frames(tmp_path / "b.xyz", 8)
    every_frame = {("a.xyz", n) for n in range(12)} | {("b.xyz", n) for n in range(8)}
    config = dict(selection_mode="shuffled", selection_seed=3)
    first, built = picked_frames(tmp_path, [f"mol-boot-{n:010d}" for n in range(20)], config)
    assert len(first) == 20 and set(first) == every_frame
    assert first != sorted(first) and {m.get_metadata()["geometry_repeat"] for m in built} == {0}

    # The run counts from 0 again for a new model; the 20 IDs used before that move it to the second pass.
    second, built = picked_frames(tmp_path, [f"mol-0001-{n:010d}" for n in range(20)], config,
                                  earlier_molecule_ids=20)
    assert set(second) == every_frame and second != first
    assert {m.get_metadata()["geometry_repeat"] for m in built} == {1}

    # An ID gives the same frame whichever task builds it, and another seed gives another order.
    alone, _ = picked_frames(tmp_path, ["mol-0001-0000000007"], config, earlier_molecule_ids=20)
    assert alone == [second[7]]
    other, _ = picked_frames(tmp_path, [f"mol-boot-{n:010d}" for n in range(20)], dict(config, selection_seed=4))
    assert set(other) == every_frame and other != first


@pytest.mark.parametrize(
    "ids,mode,error,reason",
    [
        (["new-2"], "sequential", IndexError, "exhausted"),
        (["new"], "sequential", ValueError, "trailing integer"),
        (["new"], "shuffled", ValueError, "trailing integer"),
        (["a", "a"], "deterministic_hash", ValueError, "Duplicate"),
        (["a"], "bad", ValueError, "selection_mode"),
    ],
    ids=["past_the_end", "id_without_number", "shuffled_id_without_number", "duplicate_ids", "unknown_mode"],
)
def test_external_geometry_rejects_invalid_selection(geometry_sources, ids, mode, error, reason):
    with pytest.raises(error, match=reason):
        build_external_geometries(
            ids, dict(sources=["source.xyz", "source.h5"], selection_mode=mode), str(geometry_sources)
        )


@pytest.mark.parametrize("bad_ids", [[0, 0, 2], [0.0, 1.0, 2.0]], ids=["duplicate_id", "float_ids"])
def test_external_geometry_rejects_invalid_topology(geometry_sources, bad_ids):
    with h5py.File(geometry_sources / "source.h5", "a") as h:
        del h["water/topology_atom_ids"]
        h["water/topology_atom_ids"] = [bad_ids]
    with pytest.raises(ValueError, match="integer permutation"):
        build_external_geometries(["a"], dict(sources=["source.h5"]), str(geometry_sources))


def test_plain_xyz_gets_no_invented_topology(tmp_path):
    (tmp_path / "plain.xyz").write_text("2\nplain molecule\nH 0 0 0\nH 0 0 .74\n")
    m = build_external_geometries(["a"], dict(sources=["plain.xyz"]), str(tmp_path))[0]
    assert "topology_atom_ids" not in m.atoms.arrays
    assert not m.atoms.pbc.any()


def test_external_geometry_rejects_empty_or_malformed_sources(tmp_path):
    with pytest.raises(ValueError, match="nonempty"):
        geometry_manifest({})
    with h5py.File(tmp_path / "bad.h5", "w") as h:
        h["species"] = [1, 1]
        h["coordinates"] = np.zeros((2, 3))
    with pytest.raises(ValueError, match="frames, atoms, 3"):
        geometry_manifest(dict(sources=["bad.h5"]), str(tmp_path))


# ---- Reading replay sources once per worker ----


def write_frames(path, counts, offset=0.0):
    """Write a shard with a root group and nested groups holding ``counts`` frames of H2."""
    with h5py.File(path, "w") as handle:
        for name, frames in counts.items():
            group = handle if name == "/" else handle.require_group(name)
            group["coordinates"] = np.full((frames, 2, 3), offset) + [[0, 0, 0], [0.74, 0, 0]]
            group["species"] = np.array(["H", "H"], dtype="S")


@pytest.fixture
def fresh_caches(monkeypatch):
    from alframework.builders import external_geometry_builder
    from alframework.tools import files

    monkeypatch.setattr(files, "_HASHES", {})
    monkeypatch.setattr(external_geometry_builder, "_SOURCE_INDEX", {})


@pytest.fixture
def counted(monkeypatch, fresh_caches):
    """Count hashes, HDF5 opens and XYZ reads made by the replay code."""
    from alframework.builders import external_geometry_builder
    from alframework.tools import files

    counts = SimpleNamespace(hashes=0, opens=0, reads=0)
    real_sha256, real_file, real_read = hashlib.sha256, h5py.File, external_geometry_builder.read

    def sha256(*args):
        counts.hashes += 1
        return real_sha256(*args)

    def open_file(*args, **kwargs):
        counts.opens += 1
        return real_file(*args, **kwargs)

    def read(*args, **kwargs):
        counts.reads += 1
        return real_read(*args, **kwargs)

    monkeypatch.setattr(files, "hashlib", SimpleNamespace(sha256=sha256))
    monkeypatch.setattr(external_geometry_builder.h5py, "File", open_file)
    monkeypatch.setattr(external_geometry_builder, "read", read)
    return counts


def test_geometry_manifest_lists_every_frame_in_order(tmp_path, fresh_caches):
    write(tmp_path / "frames.xyz", [Atoms("H2", positions=[[0, 0, 0], [0, 0, d]]) for d in (0.7, 0.8)])
    write_frames(tmp_path / "data.h5", {"/": 1, "b": 2, "a": 1, "a/c": 3, "a/empty": 0, "z": 0})
    manifest = geometry_manifest(dict(sources=["frames.xyz", "data.h5"]), str(tmp_path))
    xyz, h5 = str((tmp_path / "frames.xyz").resolve()), str((tmp_path / "data.h5").resolve())
    xyz_hash, h5_hash = (hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in (xyz, h5))
    expected = ([(xyz, None, i, xyz_hash) for i in range(2)] + [(h5, "/", 0, h5_hash)]
                + [(h5, "a", 0, h5_hash)] + [(h5, "a/c", i, h5_hash) for i in range(3)]
                + [(h5, "b", i, h5_hash) for i in range(2)])
    assert len(manifest) == len(expected) and list(manifest) == expected
    assert manifest[-1] == expected[-1] and manifest[2:4] == expected[2:4]
    with pytest.raises(IndexError):
        manifest[len(expected)]


def test_geometry_manifest_reads_each_source_once_per_worker(tmp_path, counted):
    write(tmp_path / "frames.xyz", Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.7]]))
    write_frames(tmp_path / "data.h5", {"a": 2})
    config = dict(sources=["frames.xyz", "data.h5"])
    counted.hashes = counted.opens = counted.reads = 0
    first = list(geometry_manifest(config, str(tmp_path)))
    assert (counted.hashes, counted.opens, counted.reads) == (2, 1, 1)
    assert list(geometry_manifest(config, str(tmp_path))) == first
    assert (counted.hashes, counted.opens, counted.reads) == (2, 1, 1)


def test_geometry_manifest_notices_a_changed_source(tmp_path, fresh_caches):
    path = tmp_path / "data-0000.h5"
    write_frames(path, {"a": 2})
    config = dict(sources=[path.name])
    before = list(geometry_manifest(config, str(tmp_path)))

    write_frames(tmp_path / "new.h5", {"a": 3})
    os.replace(tmp_path / "new.h5", path)
    replaced = list(geometry_manifest(config, str(tmp_path)))
    assert len(replaced) == 3 and replaced[0][3] != before[0][3]

    # An edit in place that keeps the size still changes the modified time.
    data = bytearray(path.read_bytes())
    stat = path.stat()
    with h5py.File(path, "r+") as handle:
        handle["a/coordinates"][0, 0, 0] = 0.25
    assert path.stat().st_size == stat.st_size and path.read_bytes() != bytes(data)
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000))
    assert list(geometry_manifest(config, str(tmp_path)))[0][3] == hashlib.sha256(path.read_bytes()).hexdigest()


def test_external_geometry_opens_each_source_once_per_task(tmp_path, counted):
    write_frames(tmp_path / "data.h5", {"a": 3})
    config = dict(sources=["data.h5"], selection_mode="sequential")
    build_external_geometries(["m-0"], config, str(tmp_path))  # Indexes the source.
    counted.opens = 0
    molecules = build_external_geometries(["m-0", "m-1", "m-2"], config, str(tmp_path))
    assert counted.opens == 1
    assert [m.get_metadata()["geometry_frame"] for m in molecules] == [0, 1, 2]


def test_rdkit_builder_rejects_a_changed_seed_after_caching_it(prepared_seed, tmp_path, fresh_caches):
    copy = tmp_path / "prepared"
    shutil.copytree(prepared_seed.output, copy)
    builder = dict(json.loads((copy / "builder_config.json").read_text()),
                   seed_manifest_path=str(copy / "seed_manifest.json"))
    seed.build_rdkit_molecules(["mol-boot-0000000000"], builder)
    with h5py.File(copy / "seed.h5", "a") as handle:
        handle.attrs["edited"] = 1
    with pytest.raises(ValueError, match="Prepared RDKit input changed: seed.h5"):
        seed.build_rdkit_molecules(["mol-boot-0000000001"], builder)


def seed_opens(monkeypatch, seed_path):
    """Record each time any code opens ``seed_path`` with h5py."""
    real_file, opened, target = h5py.File, [], Path(seed_path).resolve()

    def open_file(*args, **kwargs):
        opened.append(Path(args[0]).resolve() == target)
        return real_file(*args, **kwargs)

    monkeypatch.setattr(h5py, "File", open_file)
    return opened


def test_rdkit_builder_opens_the_seed_twice_per_task(prepared_seed, monkeypatch, fresh_caches):
    builder = json.loads((prepared_seed.output / "builder_config.json").read_text())
    seed.build_rdkit_molecules(["mol-boot-0000000000"], builder)  # Indexes the seed.
    opened = seed_opens(monkeypatch, prepared_seed.output / "seed.h5")
    molecules = seed.build_rdkit_molecules([f"mol-boot-{i:010d}" for i in range(4)], builder)
    # On a shared file system each open costs every builder task; it mustn't grow with the molecules per task.
    assert sum(opened) == 2  # Once for the frames and once for their metadata, however many molecules.
    assert len({m.get_metadata()["rdkit_manifest_sha256"] for m in molecules}) == 1


@pytest.fixture
def ring_pool(tmp_path):
    """A three-frame seed pool with the manifest and reference file the ring builder expects."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "cpp_custom_modules", ROOT / "examples/CPP_excited_gpu4pyscf/custom_modules.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    prepared = tmp_path / "prepared"
    prepared.mkdir()
    write_frames(prepared / "seed.h5", {"ring": 3})
    with h5py.File(prepared / "seed.h5", "a") as handle:
        group = handle["ring"]
        group["tier_index"] = [0, 1, 2]
        group["rotation_angles_degrees"] = np.zeros((3, 2))
        group["rattle_rms_angstrom"] = [0.0, 0.01, 0.02]
    write(prepared / "reference.xyz", Atoms("H2", positions=[[0, 0, 0], [0.74, 0, 0]]))
    manifest = dict(schema=module.SCHEMA, status="completed", ring_size=6, artifacts_sha256={
        name: hashlib.sha256((prepared / name).read_bytes()).hexdigest() for name in ("seed.h5", "reference.xyz")})
    (prepared / "manifest.json").write_text(json.dumps(manifest))
    return SimpleNamespace(module=module, prepared=prepared,
                           builder={"seed_manifest_path": str(prepared / "manifest.json")})


def test_cpp_ring_builder_replays_its_seed_and_opens_it_twice_per_task(ring_pool, monkeypatch, fresh_caches):
    from alframework.tools import files

    ring_pool.module.build_ring_molecules(["mol-boot-0000000000"], ring_pool.builder)  # Indexes the seed.
    opened = seed_opens(monkeypatch, ring_pool.prepared / "seed.h5")
    hashed = []
    monkeypatch.setattr(files, "file_sha256", lambda path: hashed.append(Path(path).name) or "digest")
    molecules = ring_pool.module.build_ring_molecules([f"mol-boot-{i:010d}" for i in range(3)], ring_pool.builder)
    assert [m.get_metadata()["ring_tier"] for m in molecules] == [0, 1, 2]
    assert sum(opened) == 2  # Once for the frames and once for their metadata, however many molecules.
    assert hashed == []  # The seed and reference hashes are cached, and the manifest's comes from the bytes read.
    manifest = hashlib.sha256((ring_pool.prepared / "manifest.json").read_bytes()).hexdigest()
    assert {m.get_metadata()["ring_manifest_sha256"] for m in molecules} == {manifest}


def test_cpp_ring_builder_rejects_a_changed_reference_after_caching_it(ring_pool, fresh_caches):
    ring_pool.module.build_ring_molecules(["mol-boot-0000000000"], ring_pool.builder)
    reference = ring_pool.prepared / "reference.xyz"
    before = reference.stat()
    write(reference, Atoms("H2", positions=[[0, 0, 0], [0.80, 0, 0]]))
    # Same-size writes can share a filesystem timestamp tick; explicitly change the cache key.
    os.utime(reference, ns=(before.st_atime_ns, before.st_mtime_ns + 1_000_000))
    with pytest.raises(ValueError, match="Prepared ring input changed: reference.xyz"):
        ring_pool.module.build_ring_molecules(["mol-boot-0000000001"], ring_pool.builder)


# ---- Preparing molecular seeds with RDKit (an optional builder capability) ----

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples/AcAc_excited_pyseqm"


def example_config(name):
    return json.loads((EXAMPLES / f"seed_{name}.json").read_text())


def test_rdkit_fps_selection_is_deterministic():
    assert seed.ladder_quotas(50000, 6) == [8334, 8334, 8333, 8333, 8333, 8333]
    assert seed.ladder_quotas(5000, 6) == [834, 834, 833, 833, 833, 833]
    assert [seed.stratum_seed(42, level, 0) for level in range(6)] == [
        438055385,
        1262664333,
        1985621771,
        1596702514,
        702239142,
        649246379,
    ]
    features = np.arange(4, dtype=float)[:, None]
    np.testing.assert_array_equal(seed.farthest_point_order(features, 4), [1, 3, 0, 2])
    np.testing.assert_array_equal(seed.farthest_point_order(np.zeros((4, 2)), 4), np.arange(4))
    coordinates = np.array([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 2.0, 0.0]]])
    numbers = np.array([8, 1, 1])
    descriptor = seed.pair_descriptor(coordinates, numbers)
    np.testing.assert_allclose(descriptor, [[np.sqrt(5), 1.0, 2.0]])
    order = [2, 0, 1]
    np.testing.assert_array_equal(seed.pair_descriptor(coordinates[:, order] + 10.0, numbers[order]), descriptor)
    with pytest.raises(ValueError, match="FPS"):
        seed.farthest_point_order(features, 5)


@pytest.mark.parametrize(
    "override, reason",
    [
        ({"seed_size": 50001}, "seed_size"),
        ({"threads": True}, "threads"),
        ({"bond_scales": [0.0, float("nan")]}, "bond_scales"),
        ({"angle_scales": [0.0]}, "same length"),
        ({"geometry_screen": {"typo": 1.0}}, "geometry_screen"),
        ({"geometry_screen": {"vdw_clearance": 2}}, r"geometry_screen\.vdw_clearance must be a number from 0 to 1"),
    ],
    ids=["seed_larger_than_pool", "boolean_threads", "nan_scale", "mismatched_ladders", "unknown_screen_setting",
         "vdw_clearance_above_one"],
)
def test_rdkit_rejects_invalid_seed_settings(override, reason):
    with pytest.raises(ValueError, match=reason):
        seed.resolve_config({**example_config("keto"), **override}, base_directory=EXAMPLES)


def test_rdkit_geometry_screen_reports_the_right_failure():
    context = {
        "numbers": np.array([1, 1]),
        "bonds": np.array([[0, 1]]),
        "bond_centers": np.array([1.0]),
        "pairs": np.array([[0, 1]]),
        "nonbonded": np.empty((0, 2), dtype=int),
    }
    screen = seed.DEFAULT_SETTINGS["geometry_screen"]
    for distance in (0.85, 1.0, 1.50):
        assert seed.geometry_failure([[0.0, 0.0, 0.0], [distance, 0.0, 0.0]], context, screen) is None
    assert seed.geometry_failure([[0.0, 0.0, 0.0], [0.849, 0.0, 0.0]], context, screen) == "bond_window"
    assert seed.geometry_failure([[0.0, 0.0, 0.0], [1.501, 0.0, 0.0]], context, screen) == "bond_window"
    assert seed.geometry_failure(np.full((2, 3), np.nan), context, screen) == "non_finite"
    loose = {**screen, "bond_min_scale": 0.1}
    assert seed.geometry_failure([[0.0, 0.0, 0.0], [0.69, 0.0, 0.0]], context, loose) == "min_distance"
    context.update(
        numbers=np.array([1, 1, 1]), pairs=np.array([[0, 1], [0, 2], [1, 2]]), nonbonded=np.array([[0, 2], [1, 2]])
    )
    assert (
        seed.geometry_failure([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.1, 0.0]], context, screen)
        == "inferred_extra_bond"
    )
    assert (
        seed.geometry_failure([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.82, 0.0]], context, screen)
        == "nonbonded_close"
    )


@pytest.fixture
def peroxide_config(tmp_path):
    pytest.importorskip("rdkit")
    reference = tmp_path / "peroxide.xyz"
    reference.write_text("4\n\nO -0.725 0 0\nO 0.725 0 0\nH -0.86 0.96 0\nH 0.86 0.96 0\n")
    return {"smiles": "OO", "reference_geometry": str(reference), "pool_size": 12, "seed_size": 6}


def _peroxide_positions(contact):
    """Place the two hydrogens at the requested separation in Å, within the covalent and bond limits."""
    return [[-0.725, 0, 0], [0.725, 0, 0], [-contact / 2, 0.96, 0], [contact / 2, 0.96, 0]]


@pytest.mark.science
@pytest.mark.parametrize("initial", [{}, {"vdw_clearance": 0.5}], ids=["off", "on"])
def test_rdkit_vdw_clearance_follows_the_screen_when_reusing_a_reference(peroxide_config, initial):
    config = seed.resolve_config({**peroxide_config, "geometry_screen": initial})
    context = seed._reference_context(config)
    screen = seed.DEFAULT_SETTINGS["geometry_screen"]
    close = _peroxide_positions(1.19)
    assert seed.geometry_failure(close, context, {**screen, "vdw_clearance": 0.5}) == "vdw_clearance"
    assert seed.geometry_failure(close, context, {**screen, "vdw_clearance": 0.4}) is None
    assert seed.geometry_failure(close, context, {**screen, "vdw_clearance": 0}) is None
    assert seed.geometry_failure(close, context, screen) is None


@pytest.mark.science
def test_rdkit_vdw_clearance_screens_the_pool_and_reaches_the_sampler(tmp_path, peroxide_config, monkeypatch):
    """Both screens must accept the exact 1.20 Å threshold and reject a closer H···H contact."""
    from rdkit import Chem
    from rdkit.Chem import AllChem

    from alframework.tools.molecular_topology import load_reference_topology, validate_fixed_topology

    def embed_contacts(mol, numConfs, params):
        # Each level starts with two frames and requests one replacement if it rejects the shorter contact.
        assert numConfs in (1, 2)
        ids = []
        for contact in ((1.19, 1.20) if numConfs == 2 else (1.21,)):
            conformer = Chem.Conformer(4)
            for atom, position in enumerate(_peroxide_positions(contact)):
                conformer.SetAtomPosition(atom, position)
            ids.append(mol.AddConformer(conformer, assignId=True))
        return ids

    monkeypatch.setattr(AllChem, "EmbedMultipleConfs", embed_contacts)
    without = seed.prepare_rdkit_seed(peroxide_config, tmp_path / "without")
    assert "vdw_clearance" not in without["settings"]["geometry_screen"]
    assert "vdw_clearance" not in without["alf_configuration"]["sampler"]["topology_check"]

    config = {**peroxide_config, "geometry_screen": {"vdw_clearance": 0.5}}
    report = seed.prepare_rdkit_seed(config, tmp_path / "with")
    assert [level["rejection_counts"] for level in report["embedding"]] == [{"vdw_clearance": 1}] * 6
    sampler = report["alf_configuration"]["sampler"]
    assert sampler["topology_check"]["vdw_clearance"] == 0.5
    reference = load_reference_topology(sampler)

    def frames_kept(directory):
        with h5py.File(directory / "pool.h5") as handle:
            pool = handle["molecule"]
            assert pool["coordinates"].shape == (12, 4, 3)
            for coordinates in pool["coordinates"][:]:
                atoms = Atoms([symbol.decode() for symbol in pool["species"][:]], positions=coordinates)
                atoms.set_array("topology_atom_ids", pool["topology_atom_ids"][:])
                yield validate_fixed_topology(atoms, reference).valid

    assert list(frames_kept(tmp_path / "with")) == [True] * 12
    assert list(frames_kept(tmp_path / "without")) == [False, True] * 6


@pytest.mark.science
def test_rdkit_collection_rejects_a_reference_with_an_extra_bond_before_embedding_the_pool(tmp_path, monkeypatch):
    """The reference's nonbonded hydrogens are 0.70 Å apart, below 1.25 times their covalent sum of 0.62 Å."""
    pytest.importorskip("rdkit")
    from rdkit import Chem

    def compressed_reference(mol, seed, limit, threads):
        conformer = Chem.Conformer(3)
        for index, point in enumerate(((0., 0., 0.), (-.35, .90, 0.), (.35, .90, 0.))):
            conformer.SetAtomPosition(index, point)
        return [mol.AddConformer(conformer, assignId=True)], None

    def unexpected_pool(settings, context):
        pytest.fail("A reference rejected by topology_check reached pool generation.")

    monkeypatch.setattr(seed, "_reference_conformers", compressed_reference)
    monkeypatch.setattr(seed, "generate_pool", unexpected_pool)
    with pytest.raises(ValueError, match=r"connectivity_scale.*1\.25.*\(1, 2\).*0\.7.*0\.775"):
        seed.prepare_rdkit_collection({"molecules": ["O"]}, tmp_path / "collection")
    assert not list(tmp_path.iterdir())


def test_rdkit_collection_passes_the_vdw_clearance_to_the_sampler():
    row = {"split": "train", "molecule_id": "C=O", "reference_path": "reference.mol", "seed_path": "seed.h5"}
    for screen, expected in ((None, None), ({"vdw_clearance": 0.5}, 0.5)):
        workflow = seed.collection_workflow_settings([row], seed=0, seed_size=2, bootstrap_per_molecule=1,
                                                     geometry_screen=screen)
        assert workflow["sampler"]["topology_check"].get("vdw_clearance") == expected


def test_rdkit_polar_hydrogen_bounds_are_wider(tmp_path):
    pytest.importorskip("rdkit")
    reference = tmp_path / "water.xyz"
    reference.write_text("3\nwater\nO 0 0 0\nH .96 0 0\nH -.24 .93 0\n")
    config = seed.resolve_config({"smiles": "O", "reference_geometry": str(reference)})
    context = seed._reference_context(config)
    polar = seed.widened_bounds_matrix(context["molecule"], context["centers"], config, 5)
    ordinary = seed.widened_bounds_matrix(context["molecule"], context["centers"], {**config, "polar_h": False}, 5)
    center = context["centers"][0, 1]
    assert polar[0, 1] == pytest.approx(center * 1.1)
    assert polar[1, 0] == pytest.approx(center * 0.9)
    assert polar[0, 1] > ordinary[0, 1]
    assert polar[1, 0] < ordinary[1, 0]


@pytest.mark.science
def test_rdkit_distance_bounds_widen_only_when_the_reference_conflicts_with_ideal_angles():
    """A short synthetic chain forces a conflict at the tight level without a force-field optimization."""
    pytest.importorskip("rdkit")
    from rdkit import Chem
    from rdkit.Chem import rdDistGeom

    molecule = Chem.MolFromSmiles("CCCC")
    centers = 0.75 * np.abs(np.subtract.outer(np.arange(4), np.arange(4)))
    settings = dict(seed.DEFAULT_SETTINGS, bond_scales=[0., .5], angle_scales=[0., .5], torsion_scales=[0., 0.])
    original = rdDistGeom.GetMoleculeBoundsMatrix(molecule, useMacrocycle14config=True)
    assert original[3, 0] > 2.25
    tight = seed.widened_bounds_matrix(molecule, centers, settings, 0)
    loose = seed.widened_bounds_matrix(molecule, centers, settings, 1)
    first, second = np.triu_indices(len(centers), 1)
    assert np.all(tight[second, first] <= centers[first, second] + 1e-6)
    assert np.all(tight[first, second] >= centers[first, second] - 1e-6)
    assert tight[3, 0] == pytest.approx(2.25, abs=1e-6)
    assert loose[3, 0] == pytest.approx(original[3, 0], abs=1e-6)


@pytest.mark.science
def test_rdkit_fills_all_levels_around_a_relaxed_reference(tmp_path):
    """Relaxing the reference can bend its angles enough to contradict RDKit's longer intervals."""
    pytest.importorskip("rdkit")
    from rdkit import Chem

    molecule = Chem.AddHs(Chem.MolFromSmiles("COC(=O)OC"))
    conformers, _ = seed._reference_conformers(molecule, 1, 1, 1)
    reference = tmp_path / "reference.mol"
    Chem.MolToMolFile(molecule, str(reference), confId=conformers[0])
    config = seed.resolve_config(
        {"smiles": "COC(=O)OC", "reference_geometry": str(reference), "pool_size": 12, "seed_size": 6}
    )
    context = seed._reference_context(config)
    centers = context["centers"]
    frames, strata, _ = seed.generate_pool(config, context)
    assert frames.shape == (12, len(centers), 3)
    assert strata[:, 0].tolist() == np.repeat(np.arange(6), 2).tolist()
    assert np.isfinite(frames).all()


def test_rdkit_rejects_same_elements_with_different_topology():
    pytest.importorskip("rdkit")
    config = {**example_config("keto"), "reference_geometry": "enol.xyz"}
    with pytest.raises(ValueError, match="connectivity|bond set"):
        seed._reference_context(seed.resolve_config(config, base_directory=EXAMPLES))


@pytest.fixture(scope="module", params=["enol", "keto"])
def prepared_seed(request, tmp_path_factory):
    """A small prepared seed, generated twice as two separate runs would."""
    pytest.importorskip("rdkit")
    config = {**example_config(request.param), "pool_size": 24, "seed_size": 12}
    directory = tmp_path_factory.mktemp(request.param)
    output, repeated = directory / "first", directory / "second"
    report = seed.prepare_rdkit_seed(config, output, config_directory=EXAMPLES)
    seed.prepare_rdkit_seed(config, repeated, config_directory=EXAMPLES)
    return SimpleNamespace(report=report, output=output, repeated=repeated)


def test_rdkit_seed_preparation_records_a_seed_manifest(prepared_seed):
    report = prepared_seed.report
    assert report["pool_count"] == 24 and report["selected_count"] == 12
    assert report["embedding_settings"]["useBasicKnowledge"] is True
    assert report["embedding_settings"]["useExpTorsionAnglePrefs"] is False
    assert report["embedding_settings"]["force_field_optimization"] is False
    for file, digest in report["artifacts_sha256"].items():
        assert hashlib.sha256((prepared_seed.output / file).read_bytes()).hexdigest() == digest


def test_rdkit_seed_preparation_is_reproducible(prepared_seed):
    with h5py.File(prepared_seed.output / "seed.h5") as first, h5py.File(prepared_seed.repeated / "seed.h5") as second:
        for key in first["molecule"]:
            np.testing.assert_array_equal(first["molecule"][key][()], second["molecule"][key][()])


def test_rdkit_seed_is_a_stratified_sample_of_the_pool(prepared_seed):
    with (
        h5py.File(prepared_seed.output / "pool.h5") as pool_file,
        h5py.File(prepared_seed.output / "seed.h5") as seed_file,
    ):
        pool, selected = pool_file["molecule"], seed_file["molecule"]
        indices = selected["pool_index"][()]
        assert len(np.unique(indices)) == 12
        species = selected["species"][()].astype("U2")
        assert species.ndim == 1
        assert np.all(np.diff([atomic_numbers[value] for value in species]) >= 0)
        np.testing.assert_array_equal(np.bincount(selected["strata"][()][:, 0]), [2] * 6)
        # Rank-major: the first six rows, which a bootstrap of six reads, cover all six distortion levels.
        np.testing.assert_array_equal(selected["fps_rank"][()], [0] * 6 + [1] * 6)
        np.testing.assert_array_equal(selected["strata"][()][:6, 0], range(6))
        np.testing.assert_array_equal(selected["coordinates"][()], pool["coordinates"][()][indices])
        np.testing.assert_array_equal(selected["strata"][()], pool["strata"][()][indices])
        np.testing.assert_array_equal(selected["fps_rank"][()], pool["fps_rank"][()][indices])
        assert not any(re.fullmatch(r"E\d+|F\d+|dE\d.*", key) for key in selected)


def test_rdkit_builder_replays_prepared_geometries(prepared_seed):
    with h5py.File(prepared_seed.output / "seed.h5") as handle:
        selected = handle["molecule"]
        canonical = selected["coordinates"][()][:, np.argsort(selected["topology_atom_ids"][()])]
    builder = json.loads((prepared_seed.output / "builder_config.json").read_text())
    molecules = seed.build_rdkit_molecules([f"mol-boot-{i:010d}" for i in range(12)], builder)
    assert len(molecules) == 12
    for index, molecule in enumerate(molecules):
        assert molecule.get_results() == {}
        order = np.argsort(molecule.atoms.arrays["topology_atom_ids"])
        np.testing.assert_array_equal(molecule.atoms.positions[order], canonical[index])
        assert molecule.get_metadata()["rdkit_fps_rank"] == index // 6  # Rank-major across the six levels.
    with pytest.raises(IndexError, match="exhausted"):
        seed.build_rdkit_molecules(["mol-boot-0000000012"], builder)


def test_rdkit_runtime_replay_strips_labels(prepared_seed, tmp_path):
    builder = json.loads((prepared_seed.output / "builder_config.json").read_text())
    labels = tmp_path / "labels"
    labels.mkdir()
    shutil.copyfile(prepared_seed.output / "seed.h5", labels / "data-0000.h5")
    with h5py.File(labels / "data-0000.h5", "a") as handle:
        handle["molecule"]["energy"] = np.ones(12)
    replay = seed.build_rdkit_molecules(["runtime-1"], builder, str(labels / "data-{:04d}.h5"), 1)
    assert replay[0].get_results() == {} and not replay[0].get_metadata()["replay_external_bootstrap"]


@pytest.fixture(params=["reference", "pool"])
def interrupted_embedding(request, monkeypatch):
    """Return no conformers before RDKit exhausts its attempts, without sending a signal to pytest."""
    import signal

    pytest.importorskip("rdkit")
    from rdkit.Chem import AllChem

    if hasattr(signal, "pthread_sigmask"):
        original = signal.pthread_sigmask(signal.SIG_BLOCK, [])
    embed = AllChem.EmbedMultipleConfs
    calls = []

    def cancel_once(mol, numConfs, params):
        stage = "pool" if params.useRandomCoords else "reference"
        calls.append(stage)
        if stage == request.param and calls.count(stage) == 1:
            if hasattr(signal, "pthread_sigmask"):
                assert signal.SIGINT in signal.pthread_sigmask(signal.SIG_BLOCK, [])
            params.maxIterations = 3
            return []
        return embed(mol, numConfs=numConfs, params=params)

    monkeypatch.setattr(AllChem, "EmbedMultipleConfs", cancel_once)
    yield
    if hasattr(signal, "pthread_sigmask"):
        restored = signal.pthread_sigmask(signal.SIG_SETMASK, original)
        assert restored == original
    assert calls == (["reference"] if request.param == "reference" else ["reference", "pool"])


@pytest.mark.parametrize("failures", [(2, 3), (3, 3)])
def test_an_empty_rdkit_embedding_is_interrupted_only_if_attempts_remain(monkeypatch, failures):
    """Two conformers get three attempts each. RDKit reports failures grouped by cause."""
    parameters = SimpleNamespace(trackFailures=False, maxIterations=0, GetFailureCounts=lambda: failures)

    def empty(mol, numConfs, params):
        assert numConfs == 2 and params.trackFailures
        params.maxIterations = 3
        return []

    chemistry = SimpleNamespace(EmbedMultipleConfs=empty)
    monkeypatch.setattr(seed, "import_rdkit", lambda feature: (None, chemistry))
    if failures == (2, 3):
        with pytest.raises(KeyboardInterrupt, match="RDKit embedding was interrupted"):
            seed._embed_conformers(None, 2, parameters)
    else:
        try:
            assert seed._embed_conformers(None, 2, parameters) == []
        except KeyboardInterrupt:
            pytest.fail("RDKit exhausted all six attempts")


@pytest.mark.slow
def test_ctrl_c_stops_an_rdkit_embedding_in_a_multithreaded_process():
    """Bound the native call and keep the process-wide interrupt inside the child."""
    import signal

    pytest.importorskip("rdkit")
    if not hasattr(signal, "pthread_sigmask"):
        pytest.skip("Sending a process its own SIGINT requires POSIX.")
    script = """
import os
import signal
import threading
from rdkit import Chem
from rdkit.Chem import AllChem
from alframework.builders import rdkit_molecules_builder as seed

signal.signal(signal.SIGINT, signal.default_int_handler)
signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGINT})
molecule = Chem.AddHs(Chem.MolFromSmiles("CCCCCCCCCCO"))
sender = threading.Timer(0.3, os.kill, (os.getpid(), signal.SIGINT))
sender.start()
try:
    seed._embed_conformers(molecule, 512, AllChem.ETKDGv3())
except KeyboardInterrupt:
    print("interrupted")
finally:
    sender.join()
"""
    result = subprocess.run([sys.executable, "-c", script], cwd=Path(__file__).resolve().parents[1],
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "interrupted", result.stderr


@pytest.mark.parametrize("threads", [1, 2])
def test_a_molecule_rdkit_cannot_embed_is_not_mistaken_for_an_interruption(threads):
    """Cyclobutyne is too strained to embed, so RDKit uses up every attempt."""
    pytest.importorskip("rdkit")
    from rdkit import Chem

    # An uncaught KeyboardInterrupt would end the whole test run, so match its message too.
    with pytest.raises((ValueError, KeyboardInterrupt), match="could not embed a reference"):
        seed._reference_conformers(Chem.AddHs(Chem.MolFromSmiles("C1#CCC1")), 1, 1, threads)


def test_failed_rdkit_preparation_writes_nothing(tmp_path, monkeypatch):
    pytest.importorskip("rdkit")
    from rdkit.Chem import AllChem

    config = {**example_config("keto"), "pool_size": 6, "seed_size": 6}
    output = tmp_path / "failed"
    monkeypatch.setattr(AllChem, "EmbedMultipleConfs", lambda *args, **kwargs: [])
    with pytest.raises(RuntimeError, match="quota"):
        seed.prepare_rdkit_seed(config, output, config_directory=EXAMPLES)
    assert not output.exists()
    output.mkdir()
    marker = output / "keep"
    marker.write_text("unchanged")
    with pytest.raises(FileExistsError):
        seed.prepare_rdkit_seed(config, output, config_directory=EXAMPLES)
    assert marker.read_text() == "unchanged"


def test_an_interrupted_rdkit_embedding_is_never_retried(tmp_path, interrupted_embedding):
    config = {"molecules": ["CCO", "C=O"], "pool_size": 6, "seed_size": 2}
    with pytest.raises(KeyboardInterrupt):
        seed.prepare_rdkit_collection(config, tmp_path / "collection")
    assert not list(tmp_path.iterdir())


@pytest.mark.science
def test_rdkit_reference_is_embedded_from_random_coordinates_when_the_first_try_fails(monkeypatch):
    pytest.importorskip("rdkit")
    from rdkit import Chem
    from rdkit.Chem import AllChem

    embed, random_starts = AllChem.EmbedMultipleConfs, []

    def only_from_random_coordinates(mol, numConfs, params):
        random_starts.append(params.useRandomCoords)
        return embed(mol, numConfs=numConfs, params=params) if params.useRandomCoords else []

    monkeypatch.setattr(AllChem, "EmbedMultipleConfs", only_from_random_coordinates)
    molecule = Chem.AddHs(Chem.MolFromSmiles("CCO"))
    conformers, force_field = seed._reference_conformers(molecule, 1, 1, 1)
    assert random_starts == [False, True]
    assert len(conformers) == 1 and force_field == "MMFF94"
    positions = molecule.GetConformer(conformers[0]).GetPositions()
    assert np.linalg.norm(positions[0] - positions[1]) == pytest.approx(1.51, abs=0.03)


def test_rdkit_preparation_keeps_trying_after_a_round_that_embeds_nothing(tmp_path, monkeypatch):
    """A strained molecule can miss a round by chance, so a level that has frames uses its remaining rounds."""
    pytest.importorskip("rdkit")
    from rdkit.Chem import AllChem

    embed, calls = AllChem.EmbedMultipleConfs, []

    def one_frame_every_other_round(mol, numConfs, params):
        calls.append(numConfs)
        return embed(mol, numConfs=1, params=params) if len(calls) % 2 else []

    monkeypatch.setattr(AllChem, "EmbedMultipleConfs", one_frame_every_other_round)
    one_level = {key: [0.0] for key in seed.DEFAULT_SETTINGS if key.endswith("_scales")}
    config = seed.resolve_config({**example_config("keto"), **one_level, "pool_size": 2, "seed_size": 1},
                                 base_directory=EXAMPLES)
    frames, _, (level,) = seed.generate_pool(config, seed._reference_context(config))
    assert len(frames) == 2
    assert [found["embedded"] for found in level["rounds"]] == [1, 0, 1]
    assert calls == [2, 1, 1]


def test_an_empty_rdkit_level_stops_if_it_has_no_accepted_frame(monkeypatch):
    pytest.importorskip("rdkit")
    from rdkit.Chem import AllChem

    calls = []

    def no_embeddings(mol, numConfs, params):
        calls.append(numConfs)
        return []

    monkeypatch.setattr(AllChem, "EmbedMultipleConfs", no_embeddings)
    config = seed.resolve_config({**example_config("keto"), "pool_size": 12, "seed_size": 6,
                                  "max_embedding_rounds": 4}, base_directory=EXAMPLES)
    with pytest.raises(RuntimeError, match="quota"):
        seed.generate_pool(config, seed._reference_context(config))
    assert calls == [2]


@pytest.mark.slow
def test_rdkit_command_line_finds_reference_next_to_config(tmp_path):
    pytest.importorskip("rdkit")
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    config = {**example_config("enol"), "pool_size": 12, "seed_size": 6}
    (config_dir / "enol.xyz").write_bytes((EXAMPLES / "enol.xyz").read_bytes())
    path = config_dir / "seed.json"
    path.write_text(json.dumps(config))
    output = tmp_path / "prepared"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "alframework.builders.rdkit_molecules_builder",
            "--config",
            str(path),
            "--output-dir",
            str(output),
        ],
        cwd=tmp_path,
        env=dict(os.environ, PYTHONPATH=str(ROOT), PYTHONDONTWRITEBYTECODE="1"),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    report = json.loads((output / "seed_manifest.json").read_text())
    assert report["selected_count"] == 6
    assert report["settings"]["reference_geometry"] == str(config_dir / "enol.xyz")


@pytest.mark.slow
def test_rdkit_collection_cli_prepares_balanced_training_seeds(tmp_path):
    pytest.importorskip('rdkit')
    from alframework.tools.config import load_module_from_string
    from alframework.tools.molecules import MOLECULE_ID

    inputs = tmp_path / 'inputs'
    inputs.mkdir()
    panel = ['C=O', 'CCCCO', {'smiles': 'CC=O', 'split': 'holdout'}]
    (inputs / 'panel.json').write_text(json.dumps(panel))
    path = inputs / 'collection.json'
    path.write_text(json.dumps(dict(molecules='panel.json', pool_size=8, seed_size=4,
                                    bootstrap_per_molecule=3, max_conformers=3)))
    output = tmp_path / 'run'
    result = subprocess.run(
        [sys.executable, '-m', 'alframework.builders.rdkit_molecules_builder', '--config', str(path),
         '--output-dir', str(output)], cwd=tmp_path, env=dict(os.environ, PYTHONPATH=str(ROOT)),
        capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    report = json.loads((output / 'panel_manifest.json').read_text())
    workflow = report['alf_configuration']
    assert workflow['master']['bootstrap_set'] == 6 and workflow['master']['bootstrap_spares'] == 2
    assert set(workflow['sampler']['topology_check']['references']) == {'C=O', 'CCCCO'}
    assert all((output / entry['seed_path']).is_file() for entry in report['molecules'])
    assert report['molecules'][1]['seed_path'].endswith('/combined_seed.h5')
    builder = load_module_from_string(workflow['master']['builder_task'])
    config = json.loads((output / 'builder_config.json').read_text())
    frames = builder.func(moleculeids=[f'mol-boot-{i:010d}' for i in range(6)],
                          builder_config=config, master_directory=output)
    assert [frame.metadata[MOLECULE_ID] for frame in frames] == ['C=O', 'CCCCO'] * 3


def test_rdkit_collection_rejects_duplicate_molecules_across_splits(tmp_path):
    pytest.importorskip('rdkit')
    config = {'molecules': ['CCO', {'smiles': 'OCC', 'split': 'holdout'}]}
    output = tmp_path / 'run'
    with pytest.raises(ValueError, match='Duplicate canonical SMILES'):
        seed.prepare_rdkit_collection(config, output)
    assert not output.exists()


def test_an_interrupted_rdkit_embedding_never_counts_as_a_skipped_molecule(tmp_path, interrupted_embedding):
    config = {"molecules": ["CCO", "C=O"], "pool_size": 6, "seed_size": 2, "skip_failed_molecules": True}
    with pytest.raises(KeyboardInterrupt):
        seed.prepare_rdkit_collection(config, tmp_path / "collection")
    assert not list(tmp_path.iterdir())


@pytest.fixture
def unpreparable(monkeypatch):
    """Make preparation fail for the molecules added to this set, from their second reference conformer on."""
    pytest.importorskip('rdkit')
    failing, finished, generate_pool = set(), set(), seed.generate_pool

    def fail_after_one_conformer(settings, context):
        if settings['smiles'] in failing & finished:
            raise RuntimeError('KDG ladder stratum could not meet its quota')
        finished.add(settings['smiles'])
        return generate_pool(settings, context)

    monkeypatch.setattr(seed, 'generate_pool', fail_after_one_conformer)
    return failing


#: Butanol and pentane have several reference conformers, so one can be finished when a later one fails.
COLLECTION = {'molecules': ['CCCCO', 'C=O', {'smiles': 'CCCCC', 'split': 'holdout'}],
              'pool_size': 6, 'seed_size': 2, 'max_conformers': 2}


def test_rdkit_collection_skips_failed_molecules_and_lists_them_with_their_reasons(tmp_path, unpreparable, capsys):
    unpreparable.update(['CCCCO', 'CCCCC'])
    path, output = tmp_path / 'collection.json', tmp_path / 'run'
    path.write_text(json.dumps({**COLLECTION, 'skip_failed_molecules': True}))
    assert seed.main(['--config', str(path), '--output-dir', str(output)]) == 0
    assert 'could not be prepared: 1 train, 1 holdout.' in capsys.readouterr().out

    report = json.loads((output / 'panel_manifest.json').read_text())
    assert [(row['smiles'], row['split'], row['reason']) for row in report['skipped_molecules']] == [
        ('CCCCO', 'train', 'KDG ladder stratum could not meet its quota'),
        ('CCCCC', 'holdout', 'KDG ladder stratum could not meet its quota')]
    # The run it describes is the one a panel without the failed molecules gives, with nothing left of them on disk.
    alone = seed.prepare_rdkit_collection({**COLLECTION, 'molecules': ['C=O']}, tmp_path / 'alone')
    assert report['molecules'] == alone['molecules'] and len(alone['molecules']) == 1
    assert report['alf_configuration'] == alone['alf_configuration']
    prepared, expected = ({path.relative_to(root) for path in root.rglob('*.h5')}
                          for root in (output, tmp_path / 'alone'))
    assert prepared == expected and expected
    assert 'skipped_molecules' not in alone and 'skip_failed_molecules' not in alone['settings']


@pytest.mark.parametrize('blocked_file', ['pool.h5', 'seed.h5'], ids=['staged', 'finished'])
def test_a_cleanup_error_stops_publication_of_a_partly_prepared_molecule(
        tmp_path, unpreparable, monkeypatch, blocked_file):
    unlink, digest = os.unlink, seed.cached_sha256

    def fail_on_first_pool(path):
        if Path(path).name == 'pool.h5':
            monkeypatch.setattr(seed, 'cached_sha256', digest)
            raise RuntimeError('cannot read staged pool')
        return digest(path)

    def fail_on_first_conformer(path, *, dir_fd=None):
        if Path(path).name == blocked_file:
            monkeypatch.setattr(os, 'unlink', unlink)  # Let the temporary directory clean up after the failure.
            raise PermissionError(13, 'cannot remove first conformer', path)
        unlink(path, dir_fd=dir_fd)

    if blocked_file == 'pool.h5':
        monkeypatch.setattr(seed, 'cached_sha256', fail_on_first_pool)
    else:
        unpreparable.add('CCCCO')  # Failure of the second conformer must also remove the finished first one.
    monkeypatch.setattr(os, 'unlink', fail_on_first_conformer)
    with pytest.raises(PermissionError, match='cannot remove first conformer'):
        seed.prepare_rdkit_collection({**COLLECTION, 'skip_failed_molecules': True}, tmp_path / 'run')
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize('skip, message', [
    (None, 'failed for CCCCO: KDG ladder.*\n.*skip_failed_molecules'),
    (False, 'failed for CCCCO: KDG ladder.*\n.*skip_failed_molecules'),
    (True, 'every training molecule.*CCCCO: KDG ladder'),
])
def test_rdkit_collection_stops_at_a_failed_molecule_unless_skipping_it_leaves_one_to_train_on(
        tmp_path, unpreparable, skip, message):
    unpreparable.add('CCCCO')
    config = {**COLLECTION, 'molecules': ['CCCCO', {'smiles': 'CCCCC', 'split': 'holdout'}]}
    if skip is not None:
        config['skip_failed_molecules'] = skip
    with pytest.raises(ValueError, match=message):
        seed.prepare_rdkit_collection(config, tmp_path / 'run')
    assert not list(tmp_path.iterdir())


def _record_preparation_process(root, published, entry, settings, max_conformers):
    from alframework.builders.rdkit_molecules_builder import _prepare_molecule

    # Spawn imports the original function in the child. Record each attempt, including failed ones.
    if _prepare_molecule is _record_preparation_process:
        pytest.fail('expected preparation to run in a spawned worker')
    (root / (entry["smiles"] + ".pid")).write_text(str(os.getpid()))
    return _prepare_molecule(root, published, entry, settings, max_conformers)


@pytest.mark.slow
def test_rdkit_collection_gives_the_same_seeds_when_processes_prepare_its_molecules(tmp_path, monkeypatch):
    """The screen refuses butanol, whose carbons two bonds apart are closer than 1.8 times their summed radii."""
    pytest.importorskip('rdkit')
    config = {'molecules': ['CCCCO', 'CO', 'C=O'], 'pool_size': 6, 'seed_size': 2, 'max_embedding_rounds': 1,
              'geometry_screen': {'nonbonded_min_scale': 1.8}, 'skip_failed_molecules': True}
    alone = seed.prepare_rdkit_collection(config, tmp_path / 'alone')
    with monkeypatch.context() as patch:
        patch.setattr(seed, '_prepare_molecule', _record_preparation_process)
        together = seed.prepare_rdkit_collection({**config, 'processes': 2, 'threads': 2}, tmp_path / 'pool')
    pids = [(tmp_path / 'pool' / (name + '.pid')).read_text() for name in config['molecules']]
    assert all(int(pid) != os.getpid() for pid in pids)
    assert [row['smiles'] for row in together['molecules']] == ['CO', 'C=O']
    for key in ('molecules', 'skipped_molecules', 'alf_configuration'):
        assert together[key] == alone[key]
    assert together['settings']['processes'] == 2
    manifests = [json.loads(path.read_text()) for path in (tmp_path / 'pool').rglob('seed_manifest.json')]
    assert [manifest['settings']['threads'] for manifest in manifests] == [2, 2]


def test_rdkit_embedding_threads_alone_do_not_spawn_collection_workers(tmp_path, monkeypatch):
    pytest.importorskip('rdkit')

    def unexpected_pool(max_workers, *, mp_context):
        pytest.fail('threads is the number of RDKit threads per molecule')

    monkeypatch.setattr(concurrent.futures, 'ProcessPoolExecutor', unexpected_pool)
    report = seed.prepare_rdkit_collection({**COLLECTION, 'threads': 2}, tmp_path / 'run')
    assert len(report['molecules']) == 3
    assert 'processes' not in report['settings']


def _exit_in_child(parent):
    if os.getpid() == parent:
        pytest.fail('the worker must run outside the test process')
    os._exit(1)


@pytest.mark.slow
@pytest.mark.base_only
def test_rdkit_collection_does_not_skip_a_molecule_because_a_worker_process_died():
    with pytest.raises(concurrent.futures.BrokenExecutor):
        seed._prepare_molecules(_exit_in_child, [os.getpid()] * 2, workers=2, skip=True)


@pytest.mark.parametrize('change, message', [
    ({'skip_failed_molecules': 'yes'}, "skip_failed_molecules must be true or false, not 'yes'"),
    ({'processes': 0}, 'processes.*0'),
    ({'processes': True}, 'processes.*True'),
    ({'processes': 1.5}, 'processes.*1.5'),
    ({'geometry_screen': {'min_distance': .7}}, 'geometry_screen contains unknown settings'),
    ({'geometry_screen': {'bond_min_scale': 1.001}}, r'geometry_screen\.bond_min_scale=1\.001'),
    ({'geometry_screen': {'bond_max_scale': .995}}, r'geometry_screen\.bond_max_scale=0\.995'),
    ({'torsion_scales': [0.]}, 'All ladder scale lists must have the same length'),
    ({'molecules': ['C=O', 'not a molecule']}, 'Expected one connected molecule'),
])
def test_rdkit_collection_does_not_skip_molecules_over_a_mistake_in_its_configuration(
        tmp_path, monkeypatch, change, message):
    pytest.importorskip('rdkit')

    def unexpected_molecule(root, published, entry, settings, max_conformers):
        pytest.fail('prepared a molecule first')

    monkeypatch.setattr(seed, '_prepare_molecule', unexpected_molecule)
    with pytest.raises(ValueError, match=message):
        seed.prepare_rdkit_collection({**COLLECTION, 'skip_failed_molecules': True, **change}, tmp_path / 'run')


@pytest.mark.parametrize("periodic", [None, False, True])
def test_cfg_loader_keeps_the_file_s_periodicity_unless_told_otherwise(tmp_path, periodic):
    from parsl.app.errors import RemoteExceptionWrapper

    from alframework.builders.builders import simple_cfg_loader_task

    write(tmp_path / "seed.cfg", Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]], cell=[5, 5, 5], pbc=True))
    config = {"molecule_library_dir": str(tmp_path)}
    if periodic is not None:
        config["periodic"] = periodic
    result = simple_cfg_loader_task.func("seed", config, shake=0.0)
    if isinstance(result, RemoteExceptionWrapper):
        result.reraise()
    assert result.atoms.pbc.tolist() == [True if periodic is None else periodic] * 3
    np.testing.assert_allclose(result.atoms.positions, [[0, 0, 0], [0, 0, 0.74]])


def test_cfg_loader_shakes_each_structure_by_its_own_id(tmp_path):
    from alframework.builders.builders import simple_cfg_loader_task

    write(tmp_path / "seed.cfg", Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]], cell=[5, 5, 5], pbc=True))
    config = {"molecule_library_dir": str(tmp_path)}
    first, again, other = (simple_cfg_loader_task.func(i, config, shake=0.05).atoms.positions
                           for i in ("mol-1", "mol-1", "mol-2"))
    np.testing.assert_array_equal(first, again)
    assert not np.allclose(first, other), "ASE's default rattle seed gave every structure the same shake"


def test_cfg_loader_refuses_a_periodic_setting_that_is_not_a_boolean():
    from alframework.builders.builders import simple_cfg_loader_task

    result = simple_cfg_loader_task.func("seed", {"molecule_library_dir": "/not-read", "periodic": "false"})
    with pytest.raises(ValueError, match="periodic"):
        result.reraise()

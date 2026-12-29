"""Label structures with PySCF (CPU) or GPU4PySCF (GPU): molecules and periodic cells.

``pyscf_task`` labels one structure per task through ``PySCFCalculator``. Its QM configuration holds the
calculator's settings; see ``alframework.qm_interfaces.pyscf.calculator``. Properties use state names:

* ``E0``/``F0``: the ground-state energy and forces, for molecules and periodic cells.
* ``E1``/``F1``, ... and gaps ``dE01``, ...: TDA excited states, for molecules, with ``nroots`` set to the
  number of excited states.
* ``stress``: the periodic stress, in ASE's Voigt order and eV/Å³.
* ``hessian``, or ``hvp`` with ``hvp_probes``: the analytic ground-state Hessian of a molecule, stored whole or as
  its products along ``hessian_probes``. CPU calculations can obtain the products directly from PySCF's
  response operator. See ``alframework.qm_interfaces.hessian_labels``.

The first element of each property is the shard's dataset name. For ground-state training or fine-tuning,
store ``"E0": ["energy", "system", 1.0], "F0": ["forces", "atomic", 1.0]``. For nonadiabatic couplings,
optical properties, or PCM solvent, use ``gpu4pyscf_excited_state_task``.

The package:

* ``alframework.qm_interfaces.pyscf``: ``pyscf_task``, ALF's labeler.
* ``alframework.qm_interfaces.pyscf.calculator``: ``PySCFCalculator``, an ASE calculator usable outside ALF.
* ``alframework.qm_interfaces.pyscf.gpu4pyscf``: ``gpu4pyscf_excited_state_task``, the GPU excited-state labeler with
  couplings, optical properties, and solvent, and the molecular state code the calculator shares.
"""
from __future__ import annotations

import time
from typing import Any

import numpy as np

from alframework.qm_interfaces.hessian_labels import (HESSIAN_PROPERTIES, clear_derivatives, hessian_form,
                                                      label_settings, labels_from_hessian, native_method,
                                                      probe_settings, probes, source_settings, stored_products)
from alframework.tools.label_sources import LABEL_SOURCE
from alframework.tools.molecules import MoleculesObject
from alframework.tools.tasks import alf_task

#: Periodic stress property in ASE convention.
STRESS_KEY = "stress"
#: ALF labeling settings that the calculator itself does not consume.
QM_CONFIG_EXTRAS = ("batching", "energy_offset_eV", "hessian_probes", "hessian")
#: A native derivative policy, recorded only for runs that request PySCF Hessians.
ISOLATED_ATOM_HESSIAN = {"isolated_atom_hessian": "zero"}


def validate_pyscf_properties(properties_list, *, nroots):
    """Return the state rows, gap rows, and whether stress is requested, after checking them."""
    from alframework.tools.excited_state_schema import derive_gap_property_table, derive_state_property_table

    states = derive_state_property_table(properties_list)
    if len(states) != int(nroots) + 1:
        raise ValueError(f"pyscf_task labels nroots + 1 states: nroots={nroots} needs E0 through E{nroots}, "
                         f"but properties_list has {len(states)}.")
    gaps = derive_gap_property_table(properties_list)
    known = {row[key] for row in states for key in ("energy_key", "force_key") if row[key]}
    known |= {row["gap_key"] for row in gaps}
    if hessian_form(properties_list):
        if nroots:
            raise ValueError("pyscf_task gives Hessians for ground states only; TDA Hessians aren't available. Drop "
                             "the Hessian from properties_list or set nroots to 0.")
        if STRESS_KEY in properties_list:
            raise ValueError("PySCF analytic Hessians require molecules and stress requires periodic cells. "
                             "Choose one for properties_list or use finite_difference_hessian_task.")
        known |= set(HESSIAN_PROPERTIES)
    if STRESS_KEY in properties_list:
        if str(properties_list[STRESS_KEY][1]).lower() != "system":
            raise ValueError("properties_list['stress'] must be a system property.")
        if nroots:
            raise ValueError("Stress comes from periodic ground states, and excited states (nroots) are molecular; "
                             "drop stress from properties_list or set nroots to 0.")
        known.add(STRESS_KEY)
    unknown = sorted(set(properties_list) - known)
    if unknown:
        raise ValueError(f"pyscf_task gives only E#, F#, dE##, stress, and Hessians, not {unknown}. For couplings or "
                         "optical properties, use gpu4pyscf_excited_state_task.")
    return states, gaps, STRESS_KEY in properties_list


def _settings(QM_config):
    return {key: value for key, value in dict(QM_config or {}).items() if key not in QM_CONFIG_EXTRAS}


def pyscf_hessian_methods(QM_config, properties_list):
    """Native molecular ground-state derivatives available for a configuration.

    A periodic settings block or stress request signals periodic calculations. The calculator checks each
    structure's boundary conditions too. PySCF's response operator excludes additive dispersion and geometric
    counterpoise corrections, so keep those on the full Hessian path.
    """
    from alframework.qm_interfaces.pyscf.calculator import validate_pyscf_settings

    settings = _settings(QM_config)
    options = validate_pyscf_settings(settings)
    if "periodic" in settings or STRESS_KEY in properties_list or options["nroots"]:
        return set()
    xc = options["xc"].lower()
    corrected = "-d3" in xc or "-d4" in xc or xc.endswith(("-3c", "_3c")) or xc in ("cf22d", "coach")
    if options["backend"] == "cpu" and not corrected:
        return {"native", "native_hvp"}
    return {"native"}


def validate_pyscf_config(QM_config, master_config=None):
    """Check a ``pyscf_task`` configuration when ALF starts, so a mistake doesn't fail every task."""
    from alframework.qm_interfaces.pyscf.calculator import (refuse_periodic_hybrid_on_multigrid,
                                                            validate_pyscf_settings)

    settings = _settings(QM_config)
    options = validate_pyscf_settings(settings)
    refuse_periodic_hybrid_on_multigrid(settings, options)
    properties = (master_config or {}).get("properties_list")
    if properties is not None:
        validate_pyscf_properties(properties, nroots=options["nroots"])
        probe_settings(QM_config, properties)
        method = native_method(QM_config, properties, pyscf_hessian_methods)
        # With no hessian block, the molecular default bypasses explicit method selection.
        if method and "periodic" in settings:
            raise ValueError(f"QM_config.periodic = {settings['periodic']!r} requests periodic PySCF, but the "
                             "default Hessian method requires a molecule. For periodic cells, set "
                             "QM_config.hessian.method to 'finite_difference' and give a positive "
                             "QM_config.hessian.finite_difference_step in Å. For molecules, omit QM_config.periodic.")
        if method and master_config.get("h5_path"):
            _check_legacy_atom_hessians(master_config)
        df = options["periodic"]["df"]
        if STRESS_KEY in properties and options["backend"] == "cpu" and df != "fftdf":
            raise ValueError(f"properties_list asks for stress, which PySCF gives on the CPU only with periodic.df "
                             f"'fftdf', not {df!r}; set periodic.df to 'fftdf', use backend 'gpu', or drop stress "
                             "from properties_list.")
    return options


def _check_legacy_atom_hessians(master_config):
    """Before appending to a run without a recorded isolated-atom policy, check just its one-atom labels."""
    import json
    import h5py
    from alframework.tools.h5_parallel import _structure_groups
    from alframework.tools.label_hdf5 import discover_label_shards
    from alframework.tools.label_settings import record_path

    path = record_path(master_config)
    if not path.is_file() or "isolated_atom_hessian" in json.loads(path.read_text()):
        return  # The shared label checks handle a missing record or a different policy.
    properties = master_config["properties_list"]
    key = properties["hessian" if "hessian" in properties else "hvp"][0]
    for shard in discover_label_shards(path.parent):
        with h5py.File(shard, "r") as handle:
            for name, group in _structure_groups(handle, group_keys={key}):
                values = group[key]
                if values.ndim >= 2 and values.shape[1] == 1 and np.any(values[()] != 0):
                    raise ValueError(f"{shard}:{name}/{key} has nonzero isolated atom curvature. "
                                     "The PySCF Hessian of an isolated atom must be zero by translation "
                                     "invariance. Relabel those structures in a separate label directory.")


def pyscf_label_settings(QM_config, master_config=None):
    """The method, energy offset and derivative settings a restart must preserve.

    The method defaults are unchanged. The isolated-atom policy is explicit after checking older
    Hessian labels at startup.
    """
    from alframework.qm_interfaces.pyscf.calculator import validate_pyscf_settings
    from alframework.qm_interfaces.pyscf.gpu4pyscf import ecp_setting

    options = validate_pyscf_settings(_settings(QM_config))
    method = {key: options[key] for key in ("xc", "basis", "density_fit", "auxbasis", "grids_level", "periodic")}
    method.update(ecp_setting(options))
    if options["periodic"]["smearing_eV"] is not None and options["multiplicity"] != 1:
        # Labels made before ALF held the spin of open-shell cells lack this, so a run can't mix the two.
        method["smearing_spin"] = "fixed"
    # The coordinator gives QM tasks no sampler configuration, so the offset is the QM configuration's or 0.
    offset, _ = _offset(QM_config, None)
    probes, _ = label_settings(QM_config)
    record = {"pyscf_method": method, "energy_offset_eV": offset, **probes}
    if hessian_form((master_config or {}).get("properties_list")):
        record.update(ISOLATED_ATOM_HESSIAN)
    return record, set(record)


def pyscf_label_source(labeler, options, *, basis, offset, offset_source, **settings):
    """The label source a PySCF task records (:mod:`alframework.tools.label_sources`): the task, the backend and
    package versions, and the method settings that set what a label means.

    Only settings shared by every label of one configuration go in, so a shard records one source per configuration
    and system type: never a structure's own charge or multiplicity, or the device. ``basis`` is the molecular basis,
    or a periodic cell's ``periodic`` block. ``settings`` adds a task's own method settings."""
    from alframework.qm_interfaces.pyscf.calculator import backend_name

    backend = backend_name(options.get("backend", "gpu"))
    source = {"labeler": labeler, "backend": backend, "pyscf_version": _installed_version("pyscf"),
              "xc": options["xc"], "basis": basis, "density_fit": options["density_fit"],
              "auxbasis": options["auxbasis"], "grids_level": options["grids_level"], "nroots": options["nroots"],
              "energy_offset_eV": float(offset), "energy_offset_source": offset_source, **settings}
    if backend == "gpu4pyscf":
        source["gpu4pyscf_version"] = _installed_version("gpu4pyscf-cuda12x", "gpu4pyscf-cuda11x", "gpu4pyscf")
    return source


def _installed_version(*distributions):
    """The installed version of the first of ``distributions`` found, or ``None``."""
    from importlib.metadata import PackageNotFoundError, version
    for distribution in distributions:
        try:
            return version(distribution)
        except PackageNotFoundError:
            continue
    return None


def _offset(QM_config, sampler_config):
    from alframework.qm_interfaces.pyscf.gpu4pyscf import _energy_offset
    return _energy_offset(dict(QM_config or {}), dict(sampler_config or {}))


def _label_atoms(molecule_object):
    """Apply ALF's state overrides to a copy. Each missing field keeps its ASE value or calculator default."""
    atoms = molecule_object.get_atoms()
    if atoms is None or len(atoms) == 0:
        raise ValueError("PySCF cannot label a structure without atoms.")
    atoms = atoms.copy()
    metadata = molecule_object.get_metadata()
    for key in ("charge", "mult"):
        if key in metadata:
            atoms.info[key] = metadata[key]
    return atoms


def label_pyscf_molecule(molecule_object, QM_config, properties_list, sampler_config=None, gpus_per_node=None):
    """Label one structure, or mark it unconverged with the reason."""
    from alframework.qm_interfaces.pyscf.gpu4pyscf import ecp_setting, select_gpu4pyscf_device
    from alframework.qm_interfaces.pyscf.calculator import PySCFCalculator

    if not isinstance(molecule_object, MoleculesObject):
        raise TypeError("molecule_object must be a MoleculesObject instance.")
    start = time.time()
    device = None
    calculator = None
    from alframework.qm_interfaces.pyscf.calculator import backend_name
    backend = backend_name(dict(QM_config or {}).get("backend", "cpu"))
    try:
        options = validate_pyscf_config(QM_config, {"properties_list": properties_list})
        states, gaps, want_stress = validate_pyscf_properties(properties_list, nroots=options["nroots"])
        offset, offset_source = _offset(QM_config, sampler_config)
        atoms = _label_atoms(molecule_object)
        if options["backend"] == "gpu":
            device = select_gpu4pyscf_device(gpus_per_node)
        calculator = PySCFCalculator(**options)
        wanted = ["energy"] + (["forces"] if any(row["force_key"] for row in states) else [])
        wanted += [STRESS_KEY] if want_stress else []
        form = hessian_form(properties_list)
        method = native_method(QM_config, properties_list, pyscf_hessian_methods)
        settings = probe_settings(QM_config, properties_list)
        if method == "native_hvp":
            directions = probes(settings, len(atoms), molecule_object.get_moleculeid())
            calculator.calculate(atoms, wanted, hvp_directions=directions)
        else:
            calculator.calculate(atoms, wanted + (["hessian"] if form else []))
        results = {}
        for row in states:
            results[row["energy_key"]] = float(calculator.results["state_energies"][row["state"]]) - offset
            if row["force_key"]:
                results[row["force_key"]] = np.asarray(calculator.results["state_forces"][row["state"]], dtype=float)
        for row in gaps:
            results[row["gap_key"]] = results[row["upper_energy_key"]] - results[row["lower_energy_key"]]
        if want_stress:
            results[STRESS_KEY] = np.asarray(calculator.results[STRESS_KEY], dtype=float)
        if method == "native_hvp":
            results.update(stored_products(calculator.results["hvp"], directions))
        elif form:
            results.update(labels_from_hessian(calculator.results["hessian"], properties_list, QM_config,
                                               molecule_object.get_moleculeid(), n_atoms=len(atoms)))
    except Exception as exc:
        molecule_object.set_converged_flag(False)
        molecule_object.update_metadata({
            "qm_backend": backend, "qm_error": f"{type(exc).__name__}: {exc}", "qm_error_type": type(exc).__name__,
            "qm_failed_stage": str(getattr(exc, "stage", "configuration")),
            "qm_elapsed_seconds": time.time() - start,
            **({"qm_failed_states": list(exc.failed_states)} if getattr(exc, "failed_states", None) else {}),
            **({"qm_device": device["label"]} if device else {}),
        })
        return molecule_object

    if form:
        clear_derivatives(molecule_object)
    molecule_object.store_results(results)
    molecule_object.set_converged_flag(True)
    molecular = calculator.metadata["qm_system"] == "molecule"
    recorded_method = method if "hessian" in (QM_config or {}) else None
    source = pyscf_label_source("pyscf_task", options, basis=options["basis"] if molecular else options["periodic"],
                                offset=offset, offset_source=offset_source,
                                **source_settings(form, settings, method=recorded_method),
                                **(ISOLATED_ATOM_HESSIAN if form else {}),
                                **(ecp_setting(options) if molecular else {}))
    molecule_object.update_metadata({
        LABEL_SOURCE: source,
        **calculator.metadata, "qm_scf_converged": True, "qm_tda_converged": True if options["nroots"] else None,
        "xc": options["xc"], "basis": options["basis"] if molecular
        else options["periodic"]["basis"], "nroots": options["nroots"], "n_states": len(states),
        "energy_offset_eV": offset, "energy_offset_source": offset_source, "qm_elapsed_seconds": time.time() - start,
        **({"periodic": options["periodic"]} if calculator.metadata["qm_system"] == "periodic" else {}),
        **({"qm_device": device["label"], "cuda_visible_devices": device["cuda_visible_devices"]} if device else {}),
    })
    return molecule_object


@alf_task('QM', validate_config=validate_pyscf_config, label_settings=pyscf_label_settings,
          hessian_methods=pyscf_hessian_methods)
def pyscf_task(molecule_object, QM_config, properties_list, sampler_config=None, gpus_per_node=None):
    """Label one structure with PySCF or GPU4PySCF on ALF's QM executor. Works with ``"mode": "sequential"``."""
    return label_pyscf_molecule(molecule_object, QM_config, properties_list, sampler_config, gpus_per_node)

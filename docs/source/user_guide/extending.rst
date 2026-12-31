.. _extending:

Extending ALF
=============

ALF runs four kinds of task, a builder, a sampler, a labeler and a trainer, and the sampler runs dynamics with an
engine on a model's evaluator. Each is code ALF imports from a string in a configuration, so code of your own fits
without changing ALF. This page lists what each piece is given and must return, the optional hooks every piece can
have, and the checks that tell you, in your own tests, that a piece fits.

.. list-table::
   :header-rows: 1
   :widths: 18 30 52

   * - Piece
     - Selected by
     - Contract
   * - Builder
     - ``builder_task`` (master)
     - Takes ``moleculeid`` (one structure) or ``moleculeids`` (several) and ``builder_config``; returns one
       ``MoleculesObject`` or a list of them, with the IDs it was given. See :doc:`builders`.
   * - Sampler
     - ``sampler_task`` (master)
     - Takes ``molecule_object`` (one trajectory) or ``molecule_objects`` (several), ``sampler_config``,
       ``model_path`` and ``current_model_id``; returns each structure, with its atoms set to the frame to label or
       to ``None``. See :doc:`samplers`.
   * - Dynamics engine
     - ``driver.engine`` (sampler)
     - A built-in name or the import path of a class; see :ref:`extending-engines`.
   * - Labeler
     - ``QM_task`` (master)
     - Takes ``molecule_objects`` (a batch) or ``molecule_object`` (one structure) and ``QM_config``; returns them
       with results stored and a converged flag, or a failed one marked unconverged with ``qm_error`` in its
       metadata (ALF also reads ``labeling_error``, which labelers written for earlier versions record). See
       :ref:`extending-labelers`.
   * - Trainer
     - ``ML_task`` (master)
     - Takes ``ML_config``, ``h5_dir``, ``model_path`` and ``current_training_id``; returns
       ``(completed, current_training_id)``. See :ref:`extending-models`.
   * - Training selector
     - ``training_selection.method`` (ML)
     - Chooses which frames in a member's training split to fit. See :ref:`extending-training-selectors`.
   * - Features and distances for training selection
     - ``training_selection.features.method`` and ``training_selection.metric`` (ML)
     - Represent a structure and compare it with others. See :ref:`extending-training-fps`. To represent each
       atom, see :ref:`extending-training-environments`.
   * - Model for sampling
     - ``ase_calculator`` or ``batched_calculator`` (sampler)
     - A loader for the trained model; see :ref:`extending-models`.
   * - Uncertainty
     - ``acquisition.terms`` (sampler)
     - Named numbers per structure that a model reports itself; see :ref:`acquisition-own-uncertainty`.

ALF fills each task's arguments by name from the configurations (``build_input_dict``), so a task can also take any
other setting, such as ``master_directory`` or ``gpus_per_node``, by naming it as a parameter.

**Declaring a task.** A task is a Parsl app. Declare it with ``alframework.tools.tasks.alf_task`` and its role,
``"builder"``, ``"sampler"``, ``"QM"`` or ``"ML"``:

.. code-block:: python

   from alframework.tools.tasks import alf_task

   @alf_task("QM")
   def my_labeler_task(molecule_object, QM_config, properties_list):
       ...

The role picks the Parsl executor the task runs on (``alf_sampler_executor`` for builders and samplers,
``alf_QM_executor`` for labelers, ``alf_ML_executor`` for trainers, joined by a configured
``alf_<role>_standby_executor``), records each call in the task timeline (see :doc:`monitoring`), and frees what a
failed call held before its worker takes the next task (see :ref:`running-at-scale-failed-gpu-tasks`). A trainer
that submits one app per ensemble member uses ``alf_join_task("ML", member_layout=...)``. A task declared with
``@python_app`` directly also runs, without the timeline record and the cleanup unless it adds them itself.

Optional Hooks
--------------

**Checking a configuration at startup.** Give a task a ``validate_config(config, master_config)`` function that
raises ``ValueError`` for a configuration it can't run. ALF calls it before the bootstrap, with the builder,
sampler, QM or ML configuration, so a mistake stops the run instead of failing tasks:

.. code-block:: python

   def validate_my_labeler(QM_config, master_config):
       if "method" not in QM_config:
           raise ValueError("my_labeler_task needs QM_config['method'].")

   @alf_task("QM", validate_config=validate_my_labeler)
   def my_labeler_task(molecule_object, QM_config, properties_list):
       ...

A task declared with ``@python_app`` sets it as an attribute instead: ``my_labeler_task.func.validate_config =
validate_my_labeler``.

A task that runs other tasks can pass ``wrapped_settings`` to ``alf_task``: a function of the configuration that
returns a list of ``(task, settings)`` pairs, one for each inner task, with a dictionary of the settings it receives.
ALF then warns about keys nothing reads among those too (:ref:`configuration-check`).

**Declaring the settings a task reads.** Some settings are read only by some tasks, and ALF refuses them for a task
that doesn't declare it reads them, at startup, rather than letting a task ignore them. Declare them with
``alf_task``'s ``declares`` (or ``alframework.tools.capabilities.declares``, under ``@python_app``):

.. code-block:: python

   @alf_task("sampler", declares=("returned_metadata", "returned_momenta", "metadata_files"))
   def my_sampler_task(molecule_objects, sampler_config, model_path, current_model_id):
       ...

The settings that need a declaration are the sampler's ``returned_metadata``, ``returned_momenta``,
``metadata_files`` and ``frame_spool`` (for ``data_by_reference``), and the trainer's ``shared_training_data``,
``stream_final_evaluation``, ``training_selection``, ``minibatch_sampling``, ``gap_filter``,
``h5_read_workers`` and ``h5_read_max_inflight_bytes``.

To support the :ref:`revisit builder <builders-revisit>`, declare
``revisit_frames`` on the sampler task. Preserve the input metadata, tags
and constraints on each selected frame. Read ``min_time`` in picoseconds
from the sampler configuration and skip selection before that time.
Record the frame's ``ranking_score``. Higher scores receive more weight
when the builder favors uncertain frames.

For a custom trainer, declare ``revisit_frames`` on the ML task and any
fine-tuning adapter. Set ``n_models`` in the ML configuration or in
``fine_tune`` for an adapter. When ALF supplies ``ML_config["_revisit"]``,
pass it to :func:`~alframework.tools.revisit_frames.write_revisit_rows`
along with the member directory and the rows in that member's final
training split. Use the directory returned by
:func:`~alframework.tools.ensemble_training.member_directory`. Exclude
filtered rows, validation and test splits, and rows skipped by selection.

``alf_join_task`` takes ``declares`` as well. A task that wraps a built-in one with ``functools.wraps`` inherits
its declarations.

**Where your code runs.** The coordinator imports every task's module, and an engine's, to read its signature and
declarations, so import GPU libraries such as PyTorch inside functions. A task's body runs on the workers of its
role's executor.

.. _extending-engines:

Dynamics Engines
----------------

``driver.engine`` takes ``"ase"``, ``"torchsim"`` or ``"alchemi"``, or the import path of an engine class, such as
``"my_package.engines.MyEngine"``. The class takes ``(atoms_list, models, dt, temperatures_K, rngs,
calculator_options, device=..., friction=...)``, one entry per trajectory, and provides what the sampler calls:
``step(indices, n)``, returning ``{index: exception}`` for trajectories that failed; ``observe(index)``, returning
``{"prediction": ..., "min_distance": ...}`` with the members' unbiased prediction; ``atoms(index)``,
``set_temperature``, ``scale_cell``, ``finish``, ``attach_trajectory`` and the per-trajectory ``steps`` counts.
A packed engine can subclass :class:`~alframework.samplers.engines.packed.PackedMLMDEngine`, which does all of this
for trajectories packed on one device and needs only its integrator. Set ``accepts_batched_calculator = True`` on
a class that evaluates the model a ``batched_calculator`` loads; otherwise it gets the ``ase_calculator`` model.

.. _extending-labelers:

Labelers
--------

An engine that ASE supports needs no code; see :ref:`qm-ase-calculators`. Otherwise write a labeler task.

**Hessian capabilities.** A force labeler can use ALF's :ref:`finite differences <qm-hessian-labels>`
without implementing derivatives. To expose native calculations, pass a function as
``@alf_task("QM", hessian_methods=available_derivatives)``. It takes ``(QM_config, properties_list)``
and returns a set containing ``"native"`` for full matrices, ``"native_hvp"`` for direct products,
both or neither. Inspect the configuration without starting the solver. Raise an error for invalid
settings. Return an empty set only for a valid configuration without native derivatives.

With an explicit ``hessian`` block, preflight passes the selected native method to the task in
``QM_config["hessian"]["method"]`` or wraps the force task for displacements. The
:ref:`finite-difference wrapper <qm-hessian-finite-differences>` takes one structure at a time.
It calls a force task that accepts ``molecule_objects`` once with the center and all displacements,
or a task that accepts ``molecule_object`` once per geometry. It removes the derivative settings
and properties and can forward ``QM_scratch_dir``, ``sampler_config``, ``gpus_per_node``
and ``master_directory``.

Use ``alframework.qm_interfaces.hessian_labels`` for reproducible probes,
projection and storage. For direct calls outside the coordinator, use its ``resolve_task`` with the
task path, a copy of the QM configuration and the properties. Load the returned path and pass that
updated configuration to ``check_labeler_task``.

**Custom parser route.** Use this path when ASE does not support the engine or when ALF needs
backend-specific parsing and convergence checks. Define a Parsl task with
the ALF QM task signature:

.. code-block:: python

   import os
   from alframework.tools.tasks import alf_task


   @alf_task("QM")
   def my_qm_task(molecule_object, QM_config, QM_scratch_dir, properties_list):
       molecule_id = molecule_object.get_moleculeid()
       directory = os.path.join(QM_scratch_dir, molecule_id)
       os.makedirs(directory, exist_ok=False)

       atoms = molecule_object.get_atoms()
       requested_properties = list(properties_list.keys())

       write_mycode_input(atoms, QM_config, directory, requested_properties)
       run_mycode(QM_config["QM_run_command"], directory)

       results = parse_mycode_output(directory, requested_properties)
       converged = parse_mycode_convergence(directory)

       molecule_object.store_results(results)
       molecule_object.set_converged_flag(converged)
       return molecule_object

The ``results`` dictionary should use the same property names requested in
``properties_list``. Custom tasks should document the units they place in
``MoleculesObject.results`` so the master configuration can apply the
correct HDF5 conversion factor. A ``stress`` result is six values in ASE's Voigt order and sign, for
fully periodic cells only; see :ref:`qm-stress-labels`. A foundation model labels through a teacher
loader rather than a task; its contract is in :doc:`teacher_student`.

**Implementation checklist.** Before using a new QM backend in production, check that:

* The QM task runs on ``alf_QM_executor`` without requiring ML/GPU imports.
* The scratch directory is unique for each ``MoleculesObject`` id.
* Requested properties match the keys in ``properties_list``.
* Convergence is set explicitly with ``set_converged_flag``.
* Failed or incomplete calculations return a non-converged
  ``MoleculesObject`` or raise an error that ALF can record.
* The launch command matches the Parsl resource allocation, especially for
  MPI engines.

.. _extending-models:

ML Architectures
----------------

A new architecture needs a trainer, and a loader that gives the sampler the trained model.

**Trainer.** A Parsl task on ``alf_ML_executor`` that reads the HDF5 shards in ``h5_dir``, trains, and writes the
model under ``model_path.format(current_training_id)``; the template below shows one. It returns ``(completed, current_training_id)``, where ``completed`` is a boolean or one per ensemble
member. Read shards through :func:`alframework.tools.h5_parallel.read_shard`, which handles label storage in parts
and reads large files in parallel. ``n_models`` can be 1 for a run that chooses frames by the model's own
uncertainty.

**Loader for sampling.** One of:

- ``ase_calculator``: a function ``(model_directory, device)`` returning a list of ASE calculators, one per member,
  each giving ``energy`` and ``forces``. Both MLMD sampler tasks and every engine can use it.
- ``batched_calculator``: a function ``(model_directory, device, **batched_calculator_options)`` returning an
  evaluator for the ``torchsim`` and ``alchemi`` engines. It has ``n_models`` and ``evaluate(numbers, positions,
  cells, pbc, counts)``, which takes the batch's packed tensors and returns energies ``[n_models, structures]`` and
  forces ``[n_models, atoms, 3]``. It may also provide ``predict(atoms_list)``, in the layout
  :mod:`alframework.ml_interfaces.ensemble_inference` describes. An evaluator that keeps a neighbor list can provide
  ``minimum_distances(numbers, positions, cells, counts)`` to avoid a second neighbor search. The batched
  distance screen uses this hook for fully periodic systems. It runs by default on GPUs. On the CPU,
  the engine checks each system with ASE by default. Return a floating-point PyTorch tensor of shape
  ``[structures]`` in batch order. Each entry is the shortest distance in Å between distinct atoms across
  periodic images. Zero is valid. Use positive infinity for an unknown entry so the engine checks that structure
  separately. Return ``None`` to request a fresh search of the batch when the list no longer covers the supplied
  coordinates, cells or atom counts. Wrappers that preserve the geometry and ordering can forward this method.

  An evaluator can let its own uncertainty bias the dynamics (:ref:`samplers-udd-model-signal`). List the names in
  ``bias_signals`` and define ``evaluate_signal(name, numbers, positions, cells, pbc, counts)``. Return two PyTorch
  tensors, the uncertainty of each structure, ``[structures]``, and its gradient in the positions, ``[atoms, 3]``,
  in the uncertainty's unit and that unit per Å. The engine applies ``udd_bias_weight``, ``udd_bias_max`` and the
  minus sign of the force. It calls the method after ``evaluate`` at every step and leaves out structures whose energy or
  forces aren't finite. If a derivative
  raises ``FloatingPointError``, the packed engines retry the remaining structures individually and retire the
  trajectories that fail. The selected-state ASE and packed engines check both shapes.
  Return a separate gradient vector for each atom, even when all the vectors are equal.
  If the evaluator also reports the uncertainty to acquisition, use the same name.
  If you write the uncertainty in PyTorch,
  ``alframework.ml_interfaces.ensemble_inference.differentiate_signal`` returns both. ``check_evaluator`` compares the
  gradient with finite differences.

  An ensemble needs none of this to bias with the spread of its energies or forces. For a force spread, ALF evaluates
  the ensemble twice more for each member, with displaced atoms. Two optional methods reduce that work.
  ``member_forces(member, numbers, positions, cells, pbc, counts)`` returns one member's forces ``[atoms, 3]``.
  ``force_response(slopes, numbers, positions, cells, pbc, counts)`` returns the exact gradient of
  ``(slopes * forces).sum()`` in the positions, with ``slopes`` ``[n_models, atoms, 3]`` held fixed.
  An evaluator that serves several states takes the ``state`` keyword in both.

For ``predict``, the optional ``force_std`` gives each structure's population standard deviation over the members'
forces in eV/Å. Supply one finite, nonnegative ``[atoms, 3]`` array per structure, or a stacked NumPy array for
equal-sized structures. The packed engines compute this spread for the whole batch at once.

Either can report uncertainty of its own, an ASE calculator in ``results["alf_uncertainty"]``, an evaluator in
``predict``'s ``"uncertainty"`` or in ``last_uncertainty`` after ``evaluate``; see
:ref:`acquisition-own-uncertainty`. To let it bias the dynamics as well, an ASE calculator lists the name in
``bias_signals`` and defines ``evaluate_signal(name, atoms)``, which returns the value and its gradient ``[atoms, 3]``.
ALF averages both over the members that supply the name. A signal can drive dynamics alone. If you also
report the score in ``alf_uncertainty``, the same members must report it and supply its gradient.
Choose names distinct from the spreads ALF computes for your model. For example, ``E1_stdev`` is reserved
when the model supplies S1 energies. See :doc:`excited_states` for the outputs of an excited-state model.

At or below ``udd_bias_eps`` the bias keeps its energy and adds zero force.
Return a finite score and a finite gradient. If the calculation fails,
raise ``FloatingPointError``. ASE discards incomplete results so a retry
at the same geometry must evaluate the bias again.

.. _ml-interface-new-architecture-template:

Template
~~~~~~~~

New ML backends can be added as ordinary Python modules that ALF imports from
configuration strings. The module can live in ``alframework.ml_interfaces`` or
in a project-local module on ``PYTHONPATH``. :mod:`alframework.testing` checks a trainer and a
loader in your own tests; see `Checking A Piece In Your Own Tests`_.

**Training task signature.** Define a Parsl task with the same call shape used by ALF:

.. code-block:: python

   from alframework.tools.tasks import alf_task


   @alf_task("ML")
   def train_MYMODEL_task(
       ML_config,
       h5_dir,
       model_path,
       current_training_id,
       gpus_per_node,
       remove_existing=False,
       h5_test_dir=None,
   ):
       output_dir = model_path.format(current_training_id)

       # 1. Read ALF HDF5 data from h5_dir.
       # 2. Train one or more models using options in ML_config.
       # 3. Write artifacts under output_dir.
       # 4. Decide whether each model completed successfully.

       completed = True
       return completed, current_training_id

``completed`` may be a single boolean or a list of booleans for ensemble
members. ``current_training_id`` should be returned unchanged so ALF can
associate the result with the expected model directory.

**Sampler loader signature.** Provide a loader that the sampler can import through ``ase_calculator``:

.. code-block:: python

   def MYMODEL_ASE_load_ensemble(model_dir, device="cuda:0"):
       calculators = []
       for member_dir in sorted_model_member_directories(model_dir):
           calculators.append(load_one_model_as_ase_calculator(member_dir, device))
       return calculators

For the generic MLMD path, each calculator should behave like an ASE
calculator and provide at least ``energy`` and ``forces``. A model with uncertainty of its
own, such as one member with an uncertainty head, also puts it in
``results["alf_uncertainty"]``; see :ref:`acquisition-own-uncertainty`. ALF will wrap the
returned list with ``MLMD_calculator`` and add ``energy_stdev``,
``forces_stdev_mean``, and ``forces_stdev_max``.

**Configuration snippets.** Point the master configuration at the training task:

.. code-block:: json

   {
     "ML_task": "my_ml_interface.train_MYMODEL_task",
     "ML_config_path": "mymodel_config.json",
     "model_path": "models/model-{:04d}"
   }

Point the sampler configuration at the ASE loader:

.. code-block:: json

   {
     "ase_calculator": "my_ml_interface.MYMODEL_ASE_load_ensemble",
     "MLMD_calculator_options": {"well_params": null}
   }

**Implementation checklist.** Before using a new ML backend in production, check that:

* The training task can run on ``alf_ML_executor`` without importing GPU
  libraries on CPU-only workers.
* The model output directory matches ``model_path.format(current_training_id)``.
* The sampler loader can load the current model directory generated by the
  training task.
* ASE calculator results use ALF's expected units, usually eV for energies
  and eV/Angstrom for forces.
* Dataset names in the ML config match the HDF5 data written by
  ``properties_list`` and the units described in :doc:`units`.
* External dependencies are installed through the environment loaded by the
  ML and sampler Parsl workers.

.. _fine-tuning-adapters:

Fine-Tuning Adapters
~~~~~~~~~~~~~~~~~~~~

A model family plugs in with an adapter class, named in ``fine_tune.adapter``. ALF constructs it
with the ``fine_tune`` settings, and it provides:

* ``validate(master_config)``, called at startup;
* ``prepare_data(shards, member_dir)``, which gives the family's training its input, from ALF's
  HDF5 shards;
* ``train_member(data, member_dir, member, seed, device, environment)``, which fine-tunes copy
  ``member``. Run the training in a child process with ``environment``, which selects the copy's
  GPU;
* ``member_complete(member_dir)``, whether that copy finished;
* ``identity()``, the package name and version, recorded in the lineage;
* optionally ``fingerprint()``, each source file's SHA-256, when the source is more than one file;
* optionally ``SETTINGS``, a class attribute with the names of the ``fine_tune`` settings the adapter reads beyond
  those every family takes. ALF then checks the block's names at startup.

If the adapter applies :ref:`training_selection <training-selection>`, decorate the
class with ``@declares("training_selection")`` from ``alframework.tools.capabilities``
and read ``settings.get("training_selection")``. For ASE frames, use
``shard_atoms(..., include_frame_ids=True)`` and pass ``selection`` and ``member_dir``
to :func:`~alframework.ml_interfaces.fine_tuning.split_frames`.

Sampling also needs a loader for the copies; see :doc:`ml_interfaces`. :doc:`fine_tuning` describes
what a round does around the adapter. Follow the family's own
fine-tuning advice for its defaults, and say where they come from.

.. _extending-training-selectors:

Training Selectors
------------------

To choose a subset of each member's training split, set
:ref:`training_selection.method <training-selection>` to a function that the coordinator
and ML workers can import. For example, cap the number of frames **per composition**
by defining this function in ``my_package/selection.py``.

.. code-block:: python

   from alframework.tools.config import integer

   def per_composition(frames, *, rng, settings):
       limit = integer(settings.get("limit"), "training_selection.settings.limit", minimum=1)
       groups = {}
       for i, frame in enumerate(frames):
           groups.setdefault(tuple(sorted(frame.numbers)), []).append(i)
       selected = []
       for group in groups.values():
           selected.extend(rng.choice(group, size=min(limit, len(group)), replace=False))
       return selected

In the ML configuration, put the function's options in ``settings`` (default
``{}``). Here each composition contributes up to 100 frames.

.. code-block:: json

   {
     "training_selection": {
       "method": "my_package.selection.per_composition",
       "settings": {"limit": 100}
     }
   }

``frames`` is a tuple of immutable ``TrainingFrame`` records. Each gives the absolute
HDF5 file name (``shard``), the group path (``group``), the row within that group
(``row``) and the atomic numbers without padding (``numbers``). Use the supplied NumPy
generator ``rng`` for random draws. Return distinct zero-based positions in
``frames``. A position indexes the whole tuple, whereas ``row`` starts over in
each HDF5 group. ALF uses the selected frames in input order.

The subset must be nonempty and cover every element in the training split.
For a custom selector, ``max_structures`` and ``max_atoms`` are optional and
mutually exclusive. If you set one, ALF checks the returned subset against
it and rejects a result over budget. Only options inside ``settings`` reach
the function as configuration arguments.

Check the function on small inputs without reading a shard or training a model.

.. code-block:: python

   from alframework.testing import check_training_selector
   from alframework.ml_interfaces.training_selection import TrainingFrame

   frames = [TrainingFrame("data.h5", "/group", i, numbers)
             for i, numbers in enumerate([(1, 8), (8, 1), (1, 1, 8)])]
   selection = {"method": "my_package.selection.per_composition", "settings": {"limit": 1}}
   positions = check_training_selector(selection, frames)
   assert len(positions) == 2 and positions[0] in (0, 1) and positions[1] == 2

.. _extending-training-fps:

Features And Distances For Farthest-Point Sampling
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

To customize :ref:`training-fps`, set ``features.method``, ``metric`` or both
to functions the coordinator and ML workers can import by dotted path.
For example, define these functions in ``my_package/selection.py`` to compare
mean neighbor counts by element using Manhattan distance.

.. code-block:: python

   import numpy as np
   from ase.neighborlist import neighbor_list

   def neighbor_counts(atoms, *, species, settings):
       centers = neighbor_list("i", atoms, settings["cutoff"])
       return np.bincount(centers, minlength=len(atoms))[:, None]

   def manhattan(features, reference):
       return np.abs(features - reference).sum(axis=1)

The featurizer receives one ASE ``Atoms`` object with geometry only, ``species``
(a sorted tuple of distinct atomic numbers in the training split) and
``settings`` (the ``features.settings`` object, default ``{}``). Return finite
real values with the same positive width for every frame.

* With ``"pooling": "none"`` (default for a custom function), return a
  one-dimensional vector for the whole structure.
* With ``"pooling": "element_mean"``, return a matrix with one row per atom in
  input order. ALF averages the rows for each element and concatenates the
  results in ``species`` order, filling absent elements with zeros.

The distance function receives a batch of feature vectors as rows of a matrix
and one reference vector of the same width. The reference can be the centroid.
Treat both inputs as read-only. Compute each distance independently of other
rows in the batch and return a one-dimensional array of finite, nonnegative
distances, one per row.

Pass the ``training_selection`` block to ``check_training_selector`` with
``structures`` in the same order as ``frames``. Here a cutoff of 2 Å gives
mean neighbor counts of 2, 4/3 and 0. FPS starts at the middle frame and adds
the last, which is farther from it than the first.

.. code-block:: python

   from ase import Atoms
   from alframework.testing import check_training_selector
   from alframework.ml_interfaces.training_selection import TrainingFrame

   selection = {
       "method": "fps",
       "max_structures": 2,
       "features": {
           "method": "my_package.selection.neighbor_counts",
           "pooling": "element_mean",
           "settings": {"cutoff": 2.0},
       },
       "metric": "my_package.selection.manhattan",
   }
   numbers = (1, 1, 1)
   structures = [Atoms(numbers=numbers, positions=[(0, 0, 0), (d, 0, 0), (2 * d, 0, 0)])
                 for d in (0.75, 1.5, 3.0)]
   frames = [TrainingFrame("data.h5", "/group", i, numbers) for i in range(3)]
   positions = check_training_selector(selection, frames, structures=structures)
   assert positions.tolist() == [1, 2]

.. _extending-training-environments:

Descriptors For Local Environments
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

To customize :ref:`training-environments`, set ``features.method`` to a function
with the same arguments as the :ref:`FPS featurizer <extending-training-fps>`.
Return a matrix of finite real values with one row per atom in input order and
the same width for every frame. Omit ``pooling`` and ``metric``. ALF compares
rows of the same element by Euclidean distance.

For example, SOAP vectors from `DScribe <https://singroup.github.io/dscribe/>`_ also
describe angles between neighbors. They have many more entries than radial vectors and take
longer to compute. Install DScribe in the environment of the ML workers and of the coordinator.
Scaling each vector to unit length keeps every distance between 0 and √2.

.. code-block:: python

   from functools import lru_cache

   import numpy as np
   from dscribe.descriptors import SOAP

   @lru_cache
   def _soap(species, periodic, cutoff, n_max, l_max):
       return SOAP(species=species, periodic=periodic, r_cut=cutoff, n_max=n_max, l_max=l_max)

   def soap(atoms, *, species, settings):
       vectors = _soap(species, bool(atoms.pbc.any()), **settings).create(atoms)
       return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)

Choose a tolerance for the new vectors. A value for radial vectors does not carry over.

.. code-block:: json

   {
     "training_selection": {
       "method": "environments",
       "max_structures": 10000,
       "features": {
         "method": "my_package.selection.soap",
         "settings": {"cutoff": 5.0, "n_max": 8, "l_max": 6}
       },
       "tolerance": 0.05
     }
   }

Checking A Piece In Your Own Tests
----------------------------------

:mod:`alframework.testing` calls a piece the way ALF would, in the test's own process, and raises
``ContractError`` naming what doesn't fit:

.. code-block:: python

   from alframework.testing import check_builder_task, check_engine, check_evaluator, check_labeler_task

   def test_my_pieces_fit_alf(tmp_path):
       structures = check_builder_task(my_builder_task, builder_config={...})
       check_labeler_task(my_labeler_task, structures, QM_config={...}, QM_scratch_dir=str(tmp_path),
                          properties_list={"energy": ["energy", "system", 1.0], "forces": ["forces", "atomic", 1.0]})
       check_evaluator(load_my_model("models/model-0000", device="cpu"), [atoms for atoms in my_structures])
       check_engine("my_package.engines.MyEngine", my_structures, my_model)

The checks cover IDs and periodicity, labels ALF can store and failures that say why, the evaluator's layout
and finite values, the engine's methods and step counts, and the selector's frame positions and element coverage.
They don't check the science.
ALF's own tests run them on its built-in pieces.

If your evaluator has both ``predict`` and ``evaluate``, ``check_evaluator``
checks both methods. Each returned row keeps the values from ``predict``
and adds signals available only in the packed evaluation, including those
from the uncertainty observer. For example, a selected-state evaluator
can return both the gap spread and a curvature score for the same frame.

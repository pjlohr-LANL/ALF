Builders
========

Builders supply starting structures for the bootstrap and for sampling. A task returns
one ``MoleculesObject`` or a list of them. Each object contains an ``ase.Atoms`` structure,
a molecule ID and any metadata the sampler needs.

Returning a tuple or a legacy ``[id, atoms, results]`` record stops the coordinator
with an error naming the builder. A builder may return an empty list during a run,
but ``--test_builder`` needs a structure to test.

In a master configuration, the selected builder is specified with the
``builder_task`` import string:

.. code-block:: json

   {
     "builder_task": "alframework.builders.builders.simple_condensed_phase_builder_task",
     "builder_config_path": "builder_config.json"
   }

Builder tasks run on the ``alf_sampler_executor`` Parsl executor because
they feed candidate structures into the sampler queue. To write one of your own, see
:doc:`extending`; ``alframework.testing.check_builder_task`` checks it in your tests.

The surface, quantum dot, nanotube, molten salt, reactive, external geometry and
metal complex builders validate their settings at startup and with ``--check_config``.
Use ``--test_builder`` to check the resulting structures.

Supported Builder Tasks
-----------------------

.. list-table::
   :header-rows: 1
   :widths: 36 34 30

   * - Builder task
     - What it builds
     - Typical use
   * - ``alframework.builders.builders.simple_cfg_loader_task``
     - Loads a random ``.cfg`` structure from a configured library and applies
       a small coordinate perturbation.
     - Sampling small distortions around existing configurations.
   * - ``alframework.builders.builders.simple_condensed_phase_builder_task``
     - Places fragment-library molecules into a simulation cell with density,
       minimum-distance, and placement controls.
     - Building a liquid or mixture one structure at a time.
   * - ``alframework.builders.builders.simple_multi_condensed_phase_builder_task``
     - Batched condensed-phase builder that returns multiple
       ``MoleculesObject`` instances from one builder task.
     - Higher builder throughput when ``maximum_builder_structures`` is set in
       the master config.
   * - ``alframework.builders.moltensalt_builder.atomic_system_task``
     - Creates a charge-neutral random atomic system from element charge rules,
       then places atoms in a cubic periodic box.
     - Molten salts or other ionic atomic systems.
   * - ``alframework.builders.builders.TiAl_builder_task``
     - Creates a specialized binary Ti/Al random atomic system.
     - Sampling a range of Ti/Al compositions at a fixed atom count.
   * - ``alframework.builders.reactive_builder.load_reactive_task``
     - Loads reactant, transition-state, and product structures and stores the
       reaction set in metadata.
     - Reactive sampling workflows.
   * - ``alframework.builders.rdkit_condensed_phase_builder.rdkit_condensed_phase_builder_task``
     - Builds molecular fragments from SMILES with RDKit, then uses
       condensed-phase placement logic.
     - Optional SMILES-based condensed-phase workflows when RDKit is installed.
   * - ``alframework.builders.external_geometry_builder.external_geometry_builder_task``
     - Imports geometries from XYZ, extended XYZ, or HDF5 files, without any labels
       stored with them.
     - Starting from structures you already have, including frames from an existing
       dataset that need relabeling.
   * - ``alframework.builders.rdkit_molecules_builder.rdkit_molecule_builder_task``
     - Replays molecular seed geometries prepared ahead of time with RDKit, then
       geometries from stored labels.
     - Single molecules that need varied starting geometries; see
       :ref:`builders-rdkit-seeds`.
   * - ``alframework.builders.rdkit_molecules_builder.rdkit_collection_builder_task``
     - Interleaves the training molecules' seed files during bootstrap, then
       samples from seed files and stored labels. The same task is
       ``alframework.builders.external_geometry_builder.molecular_collection_builder_task``.
     - Isolated-molecule collections with optional validation and holdout splits.
       See :ref:`builders-rdkit-collection`.
   * - ``alframework.builders.defect_crystal_builder.defect_cell_builder_task``
     - Loads a random ``.cfg`` crystal structure, then applies random vacancies,
       interstitials, replacements, atom displacements, and cell scaling.
     - Crystals with point defects.
   * - ``alframework.builders.surface_builder.surface_builder_task``
     - Cleaves a bulk crystal and optionally places a molecule on its surface.
     - Slabs and adslabs, including crystals that contain molecular ions.
   * - ``alframework.builders.quantum_dot_builder.quantum_dot_builder_task``
     - Cuts a stoichiometric spherical dot or loads a prepared dot, then optionally adds vacancies and ligands.
     - Isolated quantum dots and ligand-decorated dots.
   * - ``alframework.builders.nanotube_builder.nanotube_builder_task``
     - Rolls a 2D sheet into a tube of a chosen chirality, periodic along its axis or finite, then optionally
       adds substitutions, vacancies and ligands.
     - Nanotubes from any sheet, single-layer or several atoms thick; see `Nanotube Builder`_.
   * - ``alframework.builders.polymer_builder.polymer_builder_task``
     - Assembles capped oligomers from repeat-unit SMILES with RDKit and packs them into a periodic box
       or a finite cluster, or cuts a cluster of whole repeat units out of a box.
     - Amorphous polymers and polymer blends; see `Polymer Builder`_.
   * - ``alframework.builders.metal_complex_builder.metal_complex_builder_task``
     - Assembles ligands around a metal with Architector and carries the total charge and multiplicity.
     - Nonperiodic coordination complexes. See :ref:`builders-metal-complex`.
   * - ``alframework.builders.adaptive_builder.adaptive_builder_task``
     - Chooses builders or settings based on how many frames each recipe
       sends to QM per trial.
     - Adjusting the mix of starting structures during a run.
       See :ref:`builders-adaptive`.
   * - ``alframework.builders.revisit_builder.revisit_builder_task``
     - Starts trajectories from recent sampled frames that most ensemble
       members trained on.
     - Exploring the neighborhood of a labeled frame. Use it as an
       :ref:`adaptive recipe <builders-revisit>`.

Choosing A Builder
------------------

Use ``simple_condensed_phase_builder_task`` for most workflows that start from
fragment files such as ``.xyz`` or other ASE-readable molecule files.

Use ``simple_multi_condensed_phase_builder_task`` when builder submission
overhead is significant or when one builder task should produce several
independent candidates. Pair this with ``maximum_builder_structures`` in the
master configuration so ALF accounts for the number of structures returned by
each builder task.

Use ``atomic_system_task`` when the system is described by atomic species and
formal charges rather than molecular fragments. The task chooses a neutral
composition near ``target_num_atoms`` and enforces minimum-image placement
constraints in a cubic periodic box.

Use ``simple_cfg_loader_task`` when useful initial structures already exist as
``.cfg`` files. This is a lightweight loader rather than a packing builder.

Use ``load_reactive_task`` for reaction-path workflows. It loads one reactant,
transition-state, and product triplet, chooses one structure as the current
configuration, and stores the rest of the reaction context in metadata for the
reactive samplers.

Use ``rdkit_condensed_phase_builder_task`` only when RDKit is installed and
SMILES strings are the desired source of molecular fragments. It is optional
because RDKit is not part of the lightest ALF setup. Its solutes and solvents are
SMILES rather than fragment files. The same molecule ID and ``seed`` (an integer,
default 0) always give the same box. Every box is neutral: solvents must carry no
net formal charge, and each solute set must be neutral as a whole, so ions go in
solute sets, for example ``["[Li+]", "F[P-](F)(F)(F)(F)F"]`` for a salt. A charged
solvent or an unbalanced set fails the build. RDKit's embedding has no geometry for
atoms with five or six neighbors, such as the central atom of an octahedral anion,
so the builder sets their neighbors on an ideal trigonal bipyramid or octahedron. Each
embedded molecule is then checked for a bond angle under 50° or atoms three or more
bonds apart that clash; one that fails is embedded again with another seed, and
after ten attempts the build fails with the reason. Give such a molecule as a
geometry file with a file-based builder instead. :doc:`../examples/carbonate_electrolyte`
builds salt-in-solvent boxes this way.

Use ``external_geometry_builder_task`` to relabel existing structures. It copies the
geometry and, by default, any charge and multiplicity stored in the ALF shard or
extended XYZ frame. It discards the source results and calculator settings.

Use ``surface_builder_task`` to generate new surface geometries during a run.
It uses ASE and SciPy for geometry generation and returns one candidate per task.

Use ``rdkit_molecule_builder_task`` for one isolated molecule that needs varied
starting geometries, and ``rdkit_collection_builder_task`` for a panel of
molecules with whole-molecule validation and holdout splits. Both replay
geometries prepared ahead of time with RDKit; see :ref:`builders-rdkit-seeds`
and :ref:`builders-rdkit-collection`.

Use ``defect_cell_builder_task`` for crystals with random point defects that
start from ``.cfg`` files, and ``quantum_dot_builder_task`` for isolated dots,
with optional vacancies and ligands. Use ``nanotube_builder_task`` for tubes rolled
from a 2D sheet, with optional substitutions, vacancies and ligands. Use
``polymer_builder_task`` for amorphous boxes or finite clusters of oligomer chains,
or for clusters of whole repeat units cut from a box. Use ``metal_complex_builder_task``
to assemble a coordination complex from a metal core and ligands.

Use :ref:`builders-adaptive` to vary the starting structures as the model
learns. For example, let ALF adjust the proportion of small and large
cells based on how often each produces a frame for QM.
To start some trajectories from recently labeled frames, include a
:ref:`revisit recipe <builders-revisit>`.

To add a step to a built-in builder, wrap it in a custom task. For instance,
call ``surface_builder_task`` and then perturb the atom positions before sampling.

Checking Builder Output
-----------------------

Run the builder alone before a full run:

.. code-block:: bash

   python -m alframework --master master_config.json --test_builder --builder_count 10

This builds structures for the first bootstrap IDs without opening the run's
status, model or label stores. It writes ``structures.extxyz``, which keeps the
builder's tags and fixed atoms (as a ``move_mask`` column), and ``report.json``,
which names any ID that returned no structure and why. Open the structures in
ASE or another viewer to check the cell, vacuum, coverage and frozen atoms.
:ref:`stage-test-commands` describes the options.

Condensed-Phase Builders
------------------------

These fields are used by ``simple_condensed_phase_builder_task``,
``simple_multi_condensed_phase_builder_task``, and related condensed-phase
builders.

.. list-table::
   :class: builder-gallery

   * - .. image:: ../_static/builders/condensed_phase_box.png
          :alt: A periodic box of molecules from fragment files.
     - .. image:: ../_static/builders/rdkit_condensed_phase_box.png
          :alt: A periodic box of solvent molecules and a salt, built from SMILES with RDKit.
   * - A periodic box of molecules from fragment files.
     - A periodic box of solvent molecules and a salt, built from SMILES with RDKit.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Field
     - Meaning
   * - ``molecule_library_dir``
     - Directory containing molecular fragment files. A ``molecule_library_path``
       key also works: ALF turns any ``*_path`` key into a ``*_dir`` key that
       names the directory holding that path.
   * - ``solute_molecule_options``
     - List of possible solute fragment sets. A builder task chooses one set
       for a generated structure.
   * - ``solvent_molecules``
     - Solvent fragments, optionally with relative sampling weights.
   * - ``cell_range``
     - Per-axis simulation-cell size ranges.
   * - ``Rrange``
     - Range of target densities in g/cm³. Each structure draws one uniformly.
   * - ``min_dist``
     - Minimum allowed interatomic distance during placement.
   * - ``max_patience``
     - Number of failed placement attempts before giving up on a structure.
   * - ``center_first_molecule``
     - Whether to center the first solute without random rotation.
   * - ``max_atoms``
     - Optional atom-count cap for generated systems. A fragment is added only if the
       structure stays within it, so solvent filling stops at the cap.
   * - ``shake``
     - Each atom of a placed molecule moves by a uniform random amount of up to
       this many Å along each axis (default 0.05).
   * - ``periodic``
     - ``true`` builds a periodic box, and ``false`` a cluster inside the cell, for labelers and
       models that treat structures as non-periodic. ``simple_condensed_phase_builder_task``
       defaults to ``true`` and ``simple_multi_condensed_phase_builder_task`` to ``false``, as on
       ALF main. ORCA ignores the cell, so use ``false`` whenever a teacher or a fine-tuned model
       must see the same structure that ORCA labels.
   * - ``seed``
     - Integer, 0 by default. With the molecule ID it seeds every random draw of the condensed-phase,
       atomic-system and CFG builders, so the same ID and seed always give the same structure.

Every solute in the chosen set is placed, even once the target density is reached, and
an ``early_stop_probability`` can end only the solvent filling. A solute that can't fit
within ``max_atoms``, or can't be placed within ``max_patience`` attempts, fails the
build. The packing tasks don't change the solute sets in their configuration.

Atomic-System Builders
----------------------

These fields are used by ``atomic_system_task`` and related atomic box
builders. A ``seed`` in the builder configuration and the molecule ID seed every draw.

.. list-table::
   :class: builder-gallery

   * - .. image:: ../_static/builders/atomic_system_box.png
          :alt: A neutral periodic box of ions near the target atom count.
   * - A neutral periodic box of ions near the target atom count.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Field
     - Meaning
   * - ``atom_charges``
     - Mapping from element symbol to integer formal charge, in e, used to
       choose a neutral composition. List at least one positive and one
       negative species, or only neutral ones. Species with charge 0 are added
       only while the system is neutral, so they never balance a charge.
   * - ``target_num_atoms``
     - Target system size. The final count may differ slightly so the system
       can remain neutral.
   * - ``min_distance``
     - Minimum atom-atom distance in Angstroms, the same for every pair of
       species.
   * - ``box_length_range``
     - Range ``[min, max]``, in Angstroms, from which the cubic
       simulation-box length is sampled.

The box length is drawn independently of the composition, so the density
varies between structures; choose ``box_length_range`` for the densities you
want to sample. The atoms are placed at random, without regard to charge, so
the structures are starting points for sampling rather than equilibrated
melts. ``--check_config`` rejects a configuration whose smallest box can't
hold ``target_num_atoms`` atoms ``min_distance`` apart.

Reactive Builder
----------------

These fields are used by ``load_reactive_task``.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Field
     - Meaning
   * - ``molecule_library_dir``
     - Directory containing reaction structure files.
   * - ``r_files``
     - Reactant structure file or file pattern read by ASE.
   * - ``ts_files``
     - Transition-state structure file or file pattern read by ASE.
   * - ``p_files``
     - Product structure file or file pattern read by ASE.
   * - ``N_reactions``
     - Number of reaction entries available in the files.
   * - ``rattle``
     - Whether to randomly displace the reactant, transition state and product: a boolean,
       or the string ``"true"`` or ``"false"``. The default is ``true``.
   * - ``rattle_stdev_A``
     - Standard deviation of the displacement of each atom along x, y and z, in
       angstroms. The default is ``0.001``, which barely changes a structure. Set a
       larger value, such as ``0.05``, to vary the starting structures.
   * - ``seed``
     - Integer that, with the molecule ID, sets the reaction, which of its three
       structures is returned, and the displacements. The default is ``0``.

External Geometry Builder
-------------------------

These fields are used by ``external_geometry_builder_task``.

.. code-block:: json

   {
     "sources": ["geometries/start.xyz", "geometries/more.h5"],
     "selection_mode": "deterministic_hash",
     "selection_seed": 7
   }

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Field
     - Meaning
   * - ``sources``
     - Required list of ``.xyz``, ``.extxyz``, ``.h5``, or ``.hdf5`` files.
       Relative paths start from ``master_directory``. HDF5 groups need
       ``coordinates`` shaped ``[frames, atoms, 3]`` and ``species``, and can also
       provide ``cell`` and ``pbc``. A frame with a ``cell`` but no ``pbc``, as in ALF's
       own shards, is fully periodic, so give ``pbc`` for a slab whose vacuum axis isn't periodic,
       or all false for a molecule in a box. Fine-tuning and excited-state training read shards by
       the same rule.
   * - ``selection_mode``
     - ``"deterministic_hash"`` (default) picks a frame from the molecule ID and
       seed, and can pick the same frame more than once. ``"sequential"`` uses the
       trailing number in the molecule ID as the frame number, and fails once the
       sources run out of frames. ``"sequential_interleave"`` takes the sources'
       groups (each file, or each HDF5 group) in turn: number *n* is frame *n* // *G*
       of group *n* mod *G*, for *G* groups. Every group must hold the same number of
       frames. ``"shuffled"`` takes the frames of all sources in a random order and uses
       every frame once before repeating any. See :ref:`builders-repeated-frames`.
   * - ``selection_seed``
     - Seed for ``"deterministic_hash"`` and ``"shuffled"``. The default is ``0``.
   * - ``keep_stored_state``
     - Optional. With ``true``, the default, a frame from an HDF5 group with
       ``total_charge`` and ``spin_multiplicity``, as ALF writes for labels with a
       charge or multiplicity, keeps them as the structure's ``charge`` and ``mult``,
       which labelers use in place of their configured ones. A frame from an
       ``.xyz`` or ``.extxyz`` file keeps ``charge`` (in units of *e*) and ``mult``
       (2S + 1) from its comment line in the same way, as in ``charge=1 mult=2``. Set
       ``false`` to label every frame with the QM configuration's charge and
       multiplicity instead.

.. _builders-repeated-frames:

Repeated Frames
~~~~~~~~~~~~~~~

``"deterministic_hash"`` draws each frame independently, so some frames come up
several times and others never: *N* draws from *N* frames reach about 63% of them.
That suits starting points for dynamics. When the frames themselves are labeled,
copies of one frame can land in both the training and the test set, which makes the
test error look too low. Use ``"shuffled"`` there.

``"shuffled"`` keeps count across the whole run, including the bootstrap and every
later model. Once all frames are used it starts again in a new order, and
``geometry_repeat`` in the molecule metadata counts the completed passes. Keep the
list of sources fixed during a run, since the order depends on the number of frames.
A restart can leave some frames out of a pass, because ALF skips molecule IDs that
may have been used before the run stopped.

``"sequential"`` and ``"sequential_interleave"`` use the number in the molecule ID
alone. ALF starts those numbers from 0 again with each model after the first, so
these modes return to the first frames.

To see how often a configuration repeats frames, preview as many structures as the
bootstrap will build, such as ``--test_builder --builder_count 500``. The preview
prints the number of structures that repeat a frame and saves it in ``report.json``
as ``repeated_source_frames``.

Molecule metadata records where each frame came from, including the source's
SHA-256. To return several structures from one task, set
``maximum_builder_structures``.

A shard published over label parts is checked each time it's opened: a missing
part stops the builder, as it stops training, rather than replaying zeros.

Each worker reads and hashes a source once, and reuses the result while the
file's size, modified time, and inode stay the same. Replacing or editing a
source is noticed, and it's read again. A task opens each HDF5 source once,
however many molecules it builds.

A frame can name its molecule with ``molecule_id``: an ``info`` entry in an
``.xyz`` or ``.extxyz`` file, or a string dataset in an HDF5 group. The
builder records it in the molecule's metadata, and labeled shards keep it. In a
shard where only some frames have one, it's empty text for the others.

Molecular Collection Builder
----------------------------

``alframework.builders.external_geometry_builder.molecular_collection_builder_task``, also
importable as ``alframework.builders.rdkit_molecules_builder.rdkit_collection_builder_task``,
builds several molecules in one run from
the external-geometry fields above, for mixed-molecule excited-state training.
It sets ``selection_mode`` itself: the bootstrap uses ``"sequential_interleave"``,
so each molecule's seed file contributes in turn, and later rounds use
``"deterministic_hash"``. After the bootstrap it also samples from the run's
closed label shards, unless ``replay_closed_shards`` is ``false``. Every frame
must carry a ``molecule_id``. :ref:`builders-rdkit-collection` describes how
to generate its seed files and configuration from SMILES.

Defect Crystal Builder
----------------------

``defect_cell_builder_task`` reads these fields:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Field
     - Meaning
   * - ``cfg_dir``
     - Directory containing ``.cfg`` structure files. Include the trailing ``/``.
   * - ``maxVac``, ``maxInt``, ``maxRep``
     - Most vacancies, interstitials, and replacements to apply. Each task picks a
       random count up to this value. The defaults are ``0``.
   * - ``typInt``, ``typRep``
     - Lists of element types for interstitials and replacements.
   * - ``rattle``, ``cRattle``
     - Standard deviations of random atom displacements and random changes to the
       cell lengths, in Angstroms. The defaults are ``0.0``. Atoms move with the cell, so
       a cell change keeps their fractional coordinates.
   * - ``cScaleRange``
     - Range from which a cell scaling factor is drawn.
   * - ``maxAt``
     - The structure is repeated into a supercell with fewer than this many atoms.
       The default is ``100``.

Replacements choose distinct sites of the host element. Vacancies are then
selected from the host sites remaining after replacement and removed together.
A request for more replacements or vacancies than the available host sites
raises an error; choose the maximum counts to fit the starting structure.

The builder grows the supercell along randomly chosen axes until another repeat
would reach ``maxAt``, so cells of the same crystal can have different shapes.
``cRattle`` changes only the diagonal cell entries, so it suits orthogonal cells.
Each interstitial goes to the point farthest from its nearest atom, on a grid of 14
steps along each cell vector. Defects are drawn with Python's global random state,
and the builder records the drawn settings in the structure's metadata but no seed.

CFG Loader
----------

``simple_cfg_loader_task`` loads a ``.cfg`` file from ``molecule_library_dir``, drawn with its
shake from the molecule ID and ``seed``.
Its optional ``periodic`` setting overrides the file's periodicity: leave it out to keep
the file's, or set it to ``false`` to label the structure as a molecule, as ORCA and
Q-Chem do. The cell is kept either way.

Batched Builders
----------------

``maximum_builder_structures`` belongs in the master configuration, not the
builder configuration. It tells ALF how many candidate structures one builder
task may return, and applies to builders that take ``moleculeids``: each task
gets that many IDs. A builder that takes one ``moleculeid`` always gets one. Use it with
``simple_multi_condensed_phase_builder_task`` or
``external_geometry_builder_task``. See :doc:`batching` for how builder width
relates to sampler and QM batches.

.. _builders-adaptive:

Adaptive Builder Choices
------------------------

A **recipe** is one way to build a starting structure. For example, a small
cell might yield many frames for QM early in a run. Once the model learns
those environments, larger cells might yield more. The adaptive builder
shifts the mix toward recipes that send more frames to QM per trial.

Set Up Two Recipes
~~~~~~~~~~~~~~~~~~

In the master configuration, point ALF to the adaptive builder and its file.

.. code-block:: json

   {
     "builder_task": "alframework.builders.adaptive_builder.adaptive_builder_task",
     "builder_config_path": "adaptive_builder.json"
   }

In ``adaptive_builder.json``, specify the builder that makes the structures.
The recipes below override the cell lengths in ``box_builder.json``, in Å,
and keep its other settings. Each key in ``settings`` replaces the entire
value of the corresponding top-level key. A recipe can also
:ref:`choose its own builder <adaptive-different-builders>`.

.. code-block:: json

   {
     "builder_task": "alframework.builders.builders.simple_condensed_phase_builder_task",
     "builder_config_path": "box_builder.json",
     "recipes": {
       "small_cell": {"settings": {"cell_range": [[6, 7], [6, 7], [6, 7]]}},
       "large_cell": {"share": 2, "settings": {"cell_range": [[9, 10], [9, 10], [9, 10]]}}
     },
     "adaptive_fraction": 0.8
   }

ALF draws one recipe per molecule ID. During bootstrap, ``small_cell`` has
a 1/3 chance and ``large_cell`` a 2/3 chance on each draw. A batch can
contain any mix of the two. Use `Checking Builder Output`_ and inspect
``adaptive_recipe`` and ``adaptive_recipe_probability`` in the
``metadata`` of each structure in ``report.json``.

How The Probabilities Change
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

During sampling, ALF tracks two counts for each recipe.

* **Trials** count structures with a known outcome. Completed, rejected
  and failed trajectories all count. So do ordinary builder and sampler
  errors. ALF excludes tasks lost with their worker or allocation.
* **Labels** count frames selected for QM. One trajectory can contribute
  several frames. This count measures demand for QM, regardless of how
  many calculations converge or how much the model improves.

ALF adds one to each count before dividing labels by trials. This gives
an untried recipe an initial yield of 1. With ``adaptive_fraction`` set to
0.8, ALF gives the probabilities adjusted for yield a weight of 80% and
the starting probabilities a weight of 20%.

Let :math:`f` be ``adaptive_fraction``. For recipe :math:`i`, divide its share
by the sum of the available recipes' shares to get :math:`s_i`. ALF draws
that recipe with probability :math:`p_i`.

.. math::

   p_i = f\,\frac{s_i r_i}{\sum_j s_j r_j} + (1 - f)\,s_i,
   \qquad r_i = \frac{\text{labels}_i + 1}{\text{trials}_i + 1}.

For example, suppose each recipe has four trials. If ``small_cell`` sent
four frames to QM and ``large_cell`` sent none, their estimated yields
are 1 and 0.2. With ``adaptive_fraction`` set to 0.8, the next draw has
a 63.8% chance of choosing ``small_cell`` and a 36.2% chance of choosing
``large_cell``.

Three details matter when interpreting the counts.

* Bootstrap outcomes do not affect either count. In a finite bootstrap,
  ``bootstrap_spares`` can replace seeds that failed to build.
* For cohort selection, ALF credits trials and selections together when
  the cohort closes. If the model changes in the meantime, the new
  observations still count at full weight.
* Repeated failures lower a recipe's estimated yield. If one recipe's
  builder raises an exception, ALF logs it on the worker and keeps the
  other recipes' structures. ``--test_builder`` lists missing IDs.

Adaptive Builder Settings
~~~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Field
     - Meaning
   * - ``builder_task``
     - Import path of the builder to run, for ``factors`` and every recipe that
       doesn't name its own. It receives the merged settings, molecule ID or IDs,
       and any of ``master_directory``, ``current_model_id``,
       ``h5_path``, ``current_h5_id``, ``earlier_molecule_ids`` and ``status_path``
       it requests.
   * - ``builder_config_path``
     - The builder's configuration file. Its relative ``*_dir`` and ``*_path``
       values, and those in ``settings``, resolve against the master directory.
       You can edit the file during a run, as you can the adaptive builder's own.
       Leave it out if the recipes supply every setting.
   * - ``recipes``
     - Named choices with optional ``settings`` and ``share``. Each recipe can
       name its own ``builder_task`` and, with it, a ``builder_config_path``.
       Supply either ``recipes`` or ``factors``.
   * - ``share``
     - A recipe's starting share of the builds, relative to the others. It must be
       positive. The default is ``1``.
   * - ``factors``
     - Several choices per structure. See `Factored Choices`_.
   * - ``exclude``
     - With ``factors``, combinations that ALF must skip.
   * - ``adaptive_fraction``
     - Weight given to the yield-adjusted probabilities. The default is ``0.8``.
       Use a value from 0 up to but excluding 1. Set ``0`` to keep the
       starting shares.
   * - ``adaptive_memory``
     - Fraction of both counts to keep when ALF promotes a new model, in
       [0, 1]. The default is ``0.5``. Set ``0`` to start afresh or ``1`` to retain
       all past observations.
   * - ``seed``
     - Nonnegative integer, default ``0``. At fixed probabilities, each ID
       draws the same choices regardless of batching. The wrapped builder
       keeps its own seed.

A custom sampler must preserve ``adaptive_recipe`` and
``adaptive_recipe_probability`` on its results and candidates. Leave
``data_by_reference.sampler_frames`` off so the coordinator receives them.

ALF restores counts from the :ref:`status file <monitoring-adaptive>` on
restart. After a configuration edit, existing names keep their counts,
new names start at zero and removed names lose their counts. Rename a
recipe if you want to start tracking its new settings from scratch.

.. _adaptive-different-builders:

Recipes With Different Builders
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A recipe with its own ``builder_task`` ignores the shared builder and its
file. Supply that recipe's settings inline, in its own ``builder_config_path``
file or both. If you specify a file in a recipe, include ``builder_task``
in the same recipe, even when it uses the same task as the shared builder.

.. code-block:: json

   {
     "recipes": {
       "liquid": {
         "builder_task": "alframework.builders.builders.simple_condensed_phase_builder_task",
         "builder_config_path": "box_builder.json"
       },
       "library": {
         "builder_task": "alframework.builders.external_geometry_builder.external_geometry_builder_task",
         "builder_config_path": "library_builder.json",
         "share": 0.5
       }
     }
   }

Leave out the top-level ``builder_task`` when no recipe uses it. All recipes share
the run's sampler, QM and ML configurations, so choose settings that suit every
builder. For example, a builder of slabs or finite clusters needs a sampler that
keeps the cell fixed.

Factored Choices
~~~~~~~~~~~~~~~~

Use ``factors`` to vary several settings independently. In the small and
large cell example under `Set Up Two Recipes`_, keep the shared builder
and its file. Replace the ``recipes`` entry with the two entries below.
Each **factor** has named levels with optional ``settings`` and ``share``.
Give each setting to only one factor.

Here the builder chooses the cell size and the number of solute fragments.
Use a fragment from your library in place of ``fragment.xyz`` and allow
enough atoms for two copies. The exclusion keeps two fragments out of
the smaller cells.

.. code-block:: json

   {
     "factors": {
       "cell": {
         "small": {"settings": {"cell_range": [[6, 7], [6, 7], [6, 7]]}},
         "large": {"settings": {"cell_range": [[9, 10], [9, 10], [9, 10]]}}
       },
       "solutes": {
         "one": {"settings": {"solute_molecule_options": [["fragment.xyz"]]}},
         "two": {"settings": {"solute_molecule_options": [["fragment.xyz", "fragment.xyz"]]}}
       }
     },
     "exclude": [{"cell": "small", "solutes": "two"}]
   }

With equal starting shares, the three allowed combinations each have
probability 1/3. Large cells therefore appear in 2/3 of the initial draws.

ALF credits each trial and selected frame to both chosen levels. The
formula above updates probabilities separately within each factor, so
each level's yield is averaged over its partners. If two settings work
only as a pair, combine them into one factor whose levels set both keys.
All levels use the top-level builder. To choose between builders, use
``recipes``.

Each ``exclude`` entry names a level or list of levels for at least two factors.
ALF skips matching combinations and normalizes the remaining products of
probabilities. The resulting shares can differ from the individual factors'
probabilities. The factors mentioned in ``exclude`` can span at most 100,000
combinations. If the wrapped builder has a configuration check, ALF runs
it on every allowed combination at startup and after configuration edits.
In that case, the limit is also 100,000 allowed combinations across all
factors, including those outside ``exclude``.

With factors, ``adaptive_recipe`` records ``{factor: level}``. Switching
between ``recipes`` and ``factors`` resets the counts.

.. _builders-revisit:

Revisit Builder
---------------

Use ``revisit_builder_task`` to explore the neighborhood of a frame selected
for QM. The new trajectory starts from the geometry saved before labeling.
It keeps the cell, constraints, tags and builder metadata, including charge
and spin when supplied. ALF discards the old velocities.

When A Frame Becomes Available
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

When ALF promotes a model, it checks saved frames from the most recent
HDF5 label files (shards). A frame qualifies if **more than half of the
ensemble members** kept its row in the training split after filtering and
``training_selection``. An ensemble of two needs both members, and an
ensemble of four needs three. Each member holds out different rows, so
the rule doesn't ask for all of them, which would leave a large ensemble
few frames. A ``training_selection`` that keeps a small part of the rows
also leaves few, because each member selects its own.

The recipe has probability zero until a frame qualifies. Other recipes
supply all structures during bootstrap and for the first model, and in
rounds when no frame qualifies.
ALF skips a queued revisit if a model change makes its source ineligible
or if the next cohort would run it on an older model.

A trajectory can start from a frame that some members held out, and a
later split can assign close neighbors to different sets. Both can make
test errors look too low. Use an independent test set
(``h5_test_dir``, :doc:`ml_interfaces`) to compare models.

Configure A Revisit Recipe
~~~~~~~~~~~~~~~~~~~~~~~~~~

Use the :ref:`adaptive builder <builders-adaptive>` with at least one
recipe that builds fresh structures. In this example, ``new`` handles all
draws until ``revisit`` has eligible frames.

.. code-block:: json

   {
     "recipes": {
       "new": {
         "builder_task": "alframework.builders.builders.simple_condensed_phase_builder_task",
         "builder_config_path": "box_builder.json"
       },
       "revisit": {
         "builder_task": "alframework.builders.revisit_builder.revisit_builder_task",
         "builder_config_path": "revisit_builder.json"
       }
     },
     "adaptive_fraction": 0.6
   }

Set ``min_time`` explicitly in the sampler configuration. This delay, in
picoseconds, applies to every recipe. A value of ``0`` allows selection
at the first check. Choose a delay that lets the atoms move away from
the starting geometry and still leaves time for checks before ``maxt``.

Use the multi-trajectory sampler (``mlmd_trajectories_task``), the
single-structure sampler (``simple_mlmd_sampling_task``) or
``simple_udd_sampling_task``. Reaction-path samplers cannot use this
builder. HIPPYNN training and HIPPYNN, MACE and UMA fine-tuning record
the required rows automatically. Custom samplers and trainers must
declare ``revisit_frames`` and follow the :doc:`extension guide <extending>`.

For the defaults, put ``{}`` in ``revisit_builder.json``. To change the
draws, set any of the following fields in that file.

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Setting
     - Meaning
   * - ``prefer_uncertain``
     - ``true`` (default) weights draws by the rank of the original
       ``ranking_score`` (:doc:`acquisition`). Among *N* frames, a unique
       highest score has probability 2 / (*N* + 1). Ties share their mean
       rank. Unscored frames rank below all scored frames. Set ``false``
       to draw uniformly.
   * - ``recent_rounds``
     - Number of recent label shards to search. Use a positive integer.
       The default is ``2``.
   * - ``shake``
     - Standard deviation of the random displacement per coordinate in Å.
       The default is ``0``. Displacements respect atomic constraints.
   * - ``seed``
     - Integer, default ``0``. The same ID, seed and model give the same structure.

Follow A Revisited Structure
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Each new structure records three fields in its metadata.

* ``revisit_source`` identifies the sampled frame used to start the trajectory.
* ``revisit_score`` gives the original ``ranking_score``, if available.
* ``revisit_depth`` counts consecutive revisits. The first revisit of a
  frame from a fresh structure has depth 1. Revisiting a frame found on
  that new trajectory gives depth 2.

To start with fewer revisits, reduce the recipe's ``share``. If many
labels come from similar environments, lower ``adaptive_fraction`` to
keep probabilities closer to the starting shares.

See :ref:`monitoring-revisit` for the saved files. Try
:ref:`the adaptive water example <water-adaptive-recipes>` to run this
recipe alongside two recipes that build fresh structures.

Surface Builder
---------------

A slab is the pristine surface model. An adslab contains the slab and
one or more adsorbates.

.. list-table::
   :class: builder-gallery

   * - .. image:: ../_static/builders/surface_slab.png
          :alt: A slab cut from a binary compound, with vacuum above its top face.
     - .. image:: ../_static/builders/surface_adslab.png
          :alt: The same kind of slab with four different molecules bound atop its top face.
   * - A slab cut from a binary compound, with vacuum above its top face.
     - The same kind of slab with four different molecules bound atop its top face.

Select ``alframework.builders.surface_builder.surface_builder_task`` in the master
config. In the builder config, set ``bulk_file`` to a local ASE-readable
file containing one ordered, fully periodic conventional cell. File paths
start from ``master_directory``. Specify either ``miller_indices``, a
list such as ``[[1, 0, 0]]``, or ``max_miller``, a positive integer.
Both modes use the molecule ID and ``seed`` (default ``0``) to select
a candidate.

This configuration cuts slabs on every low-index facet of the crystal in
``bulk.extxyz`` and binds the molecule in ``adsorbate.xyz`` through its first
atom at a surface site. ``examples/surface_adsorption`` applies these settings
to real materials.

.. code-block:: json

   {
     "bulk_file": "bulk.extxyz",
     "max_miller": 1,
     "adsorbates": [
       {"file": "adsorbate.xyz", "anchor_indices": [0], "mode": "binding_sites"}
     ]
   }

Facets And Size
~~~~~~~~~~~~~~~

Automatic enumeration considers primitive triples for which the largest
absolute index is at most ``max_miller``. The builder detects which
lattice operations preserve the atomic geometry and element identities
in the input crystal. It uses these to group equivalent planes.
``symmetry_tolerance_A`` defaults to 0.001 Å. Each surviving facet family, or each listed facet
with ``miller_indices``, is equally likely, then one of its valid cuts is selected. A family with no valid cut is reported
and skipped. If no family survives, or any explicitly listed facet has
no valid cut, the builder raises an error.

A polar crystal has two different faces on some planes, such as the metal and
anion faces of a binary compound. The sign of an entry in ``miller_indices``
chooses between them: ``[0, 0, 1]`` puts the (0 0 1) face on top, and
``[0, 0, -1]`` the (0 0 -1) face. Listing both makes them equally likely. Where
the crystal's symmetry makes the two faces equivalent, both signs name the same
facet. ``max_miller`` counts opposite faces as one facet, named by the index
whose first nonzero number is positive. Set ``face: "both"`` to sample both of
its faces.

``min_slab_thickness_A`` sets the minimum thickness of the substrate
(default 10 Å). ``min_a_A`` and ``min_b_A`` default individually to
``min_in_plane_A`` (default 8 Å). Optional ``max_a_A`` and ``max_b_A``
bound the final vector lengths. By default the builder uses the smallest whole
repeats that meet the minima. Optional ``max_atoms`` caps the total atoms
in the slab or adslab, including hydrogens. Omitting it leaves
the atom count uncapped.

Optional ``target_a_A`` and ``target_b_A`` select whole repeats
closest to the requested lengths. The builder minimizes the sum of
absolute length differences and prefers fewer atoms in a tie. Hard
bounds and the total atom cap still apply. An axis without a target
uses its smallest feasible repeat.

Starting From A Slab File
~~~~~~~~~~~~~~~~~~~~~~~~~

Use ``slab_file`` in place of ``bulk_file`` to build an adslab from a prepared slab.
Supply one explicit Miller index and a right-handed periodic cell with
``c`` along +z. The index is recorded as given. The file provides the lateral dimensions and termination,
so the builder refuses the in-plane size options with it.
For a slab that crosses the periodic ``c`` boundary, the builder uses a
distinct vacuum gap to recover contiguous coordinates before measuring
thickness, selecting the exposed face, or freezing substrate atoms.
Supply contiguous coordinates if the input has no distinct vacuum gap.
The builder checks the final atom cap and sets the vacuum after placement.
It ignores constraints stored in the file, such as those left by a relaxation
with fixed layers; fix atoms with ``fixed_bottom_layers`` or ``fixed_bottom_depth_A``.
Bulk-cutting and face-symmetry options apply to slabs generated from bulk.

Terminations
~~~~~~~~~~~~

Set ``allow_independent_terminations: true`` to consider different
cleavage gaps at the two faces. Each facet uses its thinnest valid
cut at or above ``min_slab_thickness_A``. Cuts must preserve bulk
stoichiometry, protected neighbors, and any requested face symmetry.
The builder records the lower and upper gaps as ``termination_shift``
and ``upper_termination_shift`` in fractional bulk-plane periods before
orienting the selected face for adsorption. The upper gap includes
the intervening repeats. The default is whole-repeat cleavage with
matching gaps.

Cell And Vacuum
~~~~~~~~~~~~~~~

The slab normal and ``c`` point along Cartesian +z. ``vacuum_A`` is
the total gap between periodic images of the finished structure
(default 15 Å). The builder centers the finished geometry along z and
keeps all three axes periodic. Set ``cell_height_A`` to use a common
length for ``c`` across structures. In that mode ``vacuum_A`` is the minimum
gap, and a structure that needs a taller cell raises an error.
Set ``face`` to ``top`` (default),
``bottom``, or ``both`` to sample either face. ``surface_depth_A`` is
the depth of the exposed atom band measured from the highest slab atom
(default 2 Å).
Sample builder-generated slabs with a fixed cell (``end_dens: null``)
to preserve the vacuum gap.

Fixed Atoms
~~~~~~~~~~~

Set ``fixed_bottom_layers`` to freeze that many substrate planes on the
bottom of the oriented slab. Use ``fixed_bottom_depth_A`` to freeze the
substrate atoms within that distance in Å of the lowest substrate atom.
The depth cutoff uses the actual heights, including when a relaxed plane
buckles. Both options default to zero. Set at most one to a nonzero value
per material. ``fixed_bottom_layers`` must leave at least one plane
mobile, and ``fixed_bottom_depth_A`` must leave the exposed atoms within
``surface_depth_A`` mobile. The builder
attaches ASE ``FixAtoms`` and records ``fixed_substrate_indices`` in the
structure metadata. Scalar ASE and batched ASE, TorchSim, and ALCHEMI
honor the constraint. Set ``end_dens: null`` and
``translate_to_center: false`` to keep the cell and fixed positions.
Labels keep the energy and forces on the fixed atoms: static VASP labels,
the generic and workflow ASE labelers and the teacher all label a copy of
the structure without its constraints, and the structure keeps them.

Face Symmetry And Protected Bonds
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Set ``slab_symmetry`` to ``report`` to record whether the top and
bottom of the bare substrate are equivalent, or to ``require`` to
discard cuts with inequivalent faces. The default ``off`` skips the
check. The face swap must map every atom onto an atom of the same element
with in-plane periodicity. Adsorption can still be on just one face.
Neither symmetry feature requires spglib.

Each ``protected_bonds`` entry is a pair of elements and a cutoff in
Angstrom, such as ``["C", "N", 1.7]``. For a crystal that contains molecular
ions, set cutoffs for the ions' internal bonds (for example, C–N in
methylammonium). A cut is accepted
only if these neighbors are preserved in the slab, including across the
in-plane periodic boundaries.

Adsorbates
~~~~~~~~~~

Leave ``adsorbates`` empty to generate slabs. Each entry specifies exactly
one of ``file`` or ``smiles``. The ``topology`` extra (RDKit) is
required for SMILES and bond-aware MOL/SDF files. A SMILES entry generates
a seeded conformer with hydrogens, which count toward ``max_atoms``.
Set ``relax_smiles: true`` on a SMILES entry to minimize its embedded
conformer with MMFF94 or UFF if MMFF94 parameters are unavailable.
The builder records the force field and reports optimization failures.
Coordinate files such as XYZ work with ASE alone. The builder rejects
disconnected or overlapping geometries. Each entry must specify either
``anchor_indices`` or ``anchor_elements``. Indices are zero-based, in
file order or in RDKit input order before hydrogens are added. Element
selectors such as ``["N", "O"]`` make every matching input atom eligible.
For SMILES, hydrogens added during embedding are excluded from both
selectors. Each molecule draws one entry and one of its eligible anchor
atoms, and keeps that anchor through its placement attempts, so the anchors
appear about as often as they are drawn. A multi-adsorbate arrangement that
starts over draws its anchors again, which slightly favors anchors that fit
more easily. An element selector with no matching atoms raises an error.

To place a fixed composition, set a positive integer ``count`` on every
adsorbate entry. For example, add these settings to a bulk or slab config
to generate an adslab with three ligands per cell.

.. code-block:: json

   {
     "max_atoms": 200,
     "adsorbates": [
       {"smiles": "CN", "anchor_elements": ["N"], "count": 2},
       {"smiles": "CP", "anchor_elements": ["P"], "count": 1}
     ]
   }

To vary the composition across candidates, omit all entry counts and use
``adsorbate_sampling``. For example, this draws one to four ligands per cell.

.. code-block:: json

   {
     "max_atoms": 200,
     "adsorbate_sampling": {"min_count": 1, "max_count": 4, "mode": "any"},
     "adsorbates": [
       {"smiles": "CN", "anchor_elements": ["N"]},
       {"smiles": "CP", "anchor_elements": ["P"]}
     ]
   }

The count is uniform over the inclusive range. ``min_count`` defaults to
one and may be zero to include slabs. In ``any`` mode (the default),
each molecule is drawn independently and uniformly from the list, so both
repeats and mixtures can occur. In ``same`` mode, the builder draws one
entry uniformly and repeats it for the sampled count. When ``max_atoms``
is set for count-based placement, the builder reserves room for the fixed
composition or for ``max_count`` copies of the largest entry. The default
single-adsorbate placement reserves room for one copy of the largest entry.

Coverage As A Fraction Of Sites
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

To specify coverage as a fraction of available sites, use
``adsorbate_sampling: {"site_fraction": 0.5}`` for a fixed target or give
two ordered bounds in the interval from 0 to 1. This example samples amine
coverages between 25% and 75% of the atop sites of ``X``, the element of the
binding sites.

.. code-block:: json

   {
     "adsorbate_sampling": {"site_fraction": [0.25, 0.75]},
     "adsorbates": [
       {
         "smiles": "CCCCN",
         "anchor_elements": ["N"],
         "mode": "binding_sites",
         "site_types": ["ontop"],
         "surface_elements": ["X"]
       }
     ]
   }

Fractional coverage requires atop sites and a common ``surface_elements``
filter across the ligand pool. It is mutually exclusive with ``count``,
``min_count``, and ``max_count``. The builder counts unique periodic
atop sites on the selected face, one for each eligible atom that an
adsorbate can reach (see `Placement`_), so on a metal facet the fraction is
molecules per surface atom. It draws a uniform target for ranged
coverage, and rounds the resulting ligand count to the nearest integer
with ties rounded up. The achieved fraction can fall outside the
configured bounds after rounding. Zero ligands gives a pristine slab.
A positive target with no eligible sites raises an error.

With ``site_fraction``, the builder selects the substrate first and checks
the substrate plus the drawn ligands against ``max_atoms`` before placement.
If the total exceeds the cap, change the coverage, cell size, or cap.
The ``site_coverage`` metadata records the requested fraction, any fraction
range, the eligible site count, the requested and placed ligand counts,
and the achieved fraction. For zero eligible sites, the achieved fraction
is ``null``.

Placement
~~~~~~~~~

Optional ``surface_elements`` restricts site finding within the exposed
band. An adsorbate's ``mode`` chooses how it is placed: ``random`` samples
lateral points across the face. ``binding_sites`` samples geometric sites and accepts
``site_types`` to restrict placement to a subset of ``ontop``, ``bridge``,
and ``hollow``. Binding sites use only the exposed atoms that an adsorbate
can reach from above: a carbon atom bonded straight above one must stay
farther than 1.2 times the summed covalent radii from every higher atom. This
leaves out the second layer of open facets such as fcc(100), which lies
within ``surface_depth_A``, and keeps a lower cation with room above it. If
higher atoms cover every atom of ``surface_elements``, the build raises an
error. Bridge and hollow sites join only neighboring eligible
atoms, which are within 1.2 times their summed covalent radii or both
that close to one shared atom. With ``surface_elements`` set to the cation
of a binary compound, for example, each bridge spans one cation–anion–cation
step. A hollow is the center of all the atoms around it, three on fcc(111)
and four on fcc(100). Both modes vary each molecule's rotation and tilt, as described
below, and use a clearance ``gap_A`` beyond covalent contact (default 0.1 Å). These are initial geometries for
relaxation. The builder records the cut, face, and placement in
``surface_builder`` metadata and tags interior, exposed, and adsorbate
atoms as 0, 1, and 2, respectively.

Set ``max_placement_attempts`` to cap how many times the builder tries to
place each molecule (default 24). For multi-adsorbate placement, ``max_arrangement_attempts``
caps the number of complete attempts starting from the pristine slab
(default 8, including the first attempt). Each attempt keeps the same
composition. Both limits are positive integers and can be overridden per
material. Each pair of atoms on different molecules must be at least the
sum of their covalent radii plus ``inter_adsorbate_gap_A`` (default 0.1 Å)
apart, including across lateral periodic boundaries. Increase
the lateral cell or reduce coverage if the requested packing fails.
The ``surface_builder.adsorbates`` metadata list records the site, anchor,
and global atom indices of each placed molecule. ``surface_area_A2``
gives the area of one face, and ``coverage_molecules_per_nm2`` gives the
molecular count per unit area of that face.

Covalent clearances alone let nonbonded atoms come close: two hydrogens on
different molecules may sit 0.72 Å apart, about an H–H bond length.
``vdw_clearance`` therefore also keeps atoms of different molecules at least
that fraction of their summed van der Waals radii apart, using the
`Alvarez radii <https://doi.org/10.1039/C3DT50599E>`_ that ASE tabulates.
It applies between molecules, including across periodic boundaries, and
between each molecule and the substrate, except for the anchor atom, whose
bond keeps the covalent clearance. A placement that breaks it is drawn again
within the attempt limits above, rather than lifted further, so anchor
bonds keep their length. The value is a number from 0 to 1, 0.5 by default,
and it can be set per material. The default removes the closest contacts and
rarely costs a placement; larger values need sparser coverage or more room.
A value of 0 keeps the covalent clearances alone. The setting affects builds
that place adsorbates or ligands, here and in the quantum dot and nanotube
builders, and those builds record it as ``vdw_clearance`` in their metadata.

Each molecule starts with its anchor at the site and the axis from its anchor
to its centroid along the surface normal, spun about the normal at random.
``tilt_bins`` then sets how far that axis tilts from the normal: each draw
picks a bin by its ``weight`` (default 1) and tilts the axis uniformly over
the directions within the bin's ``max_tilt_deg``, from 0 to 90 degrees. The
default is two bins of equal weight, 15 and 90 degrees, so about half the
draws stay near upright and the rest spread over the upper hemisphere. The
wide bin serves anchors whose own hydrogens or neighboring chain face the
surface when the molecule stands upright, such as an amine nitrogen or the
OH oxygen of a carboxylic acid; upright draws of those rarely clear
``vdw_clearance``. ``max_tilt_deg`` alone sets one bin, so
``"max_tilt_deg": 15`` keeps every draw within 15 degrees of upright. An
entry sets one of the two keys, not both. Dense packings need molecules near
upright, so narrow the tilts if a crowded composition fails to fit. Each
placement records its sampled ``tilt_deg``. This entry draws three tilts in
four within 15 degrees and the rest within 60 degrees:

.. code-block:: json

   {"smiles": "NCCO", "anchor_elements": ["N", "O"],
    "tilt_bins": [{"max_tilt_deg": 15, "weight": 3}, {"max_tilt_deg": 60}]}

``vdw_clearance`` set to 0 and ``max_tilt_deg`` set to 15 on each entry
reproduce structures from ALF versions that placed adsorbates with covalent
clearances and 15-degree tilts alone, except where an entry with several
eligible anchors needed more than one attempt.

``max_lateral_offset_A`` samples a displacement within a disk around
the chosen site. ``max_additional_height_A`` samples an upward
displacement after establishing clash clearance. Both default to zero.
When set, the placement metadata records the sampled ``lateral_offset_A``
and ``additional_height_A``.

Charge
~~~~~~

The builder checks declared net charge from ``bulk_charge`` on the
material, ``charge`` on an adsorbate, file-level ``charge`` or
``total_charge``, ASE initial charges when present, and RDKit formal charge.
It rejects conflicts or a known nonzero charge. Where charge is absent,
it assumes neutrality and records that assumption in ``surface_builder``
metadata. It does not assign oxidation states or spin.

Multiple Materials
~~~~~~~~~~~~~~~~~~

Use a ``materials`` list to sample multiple materials. Each entry supplies
``id`` and either a ``bulk_file`` or a ``slab_file``. The builder draws a
material using its positive ``weight``, which defaults to 1, then uses
that material's composition settings. Entries override shared settings.
Use ``adsorbate_sampling: null`` to disable inherited sampling and an
empty ``adsorbates`` list to generate slabs. If an entry selects its own
Miller indices or maximum, it replaces shared facet selection.
The builder validates every material pool. For an example, see
``examples/surface_adsorption/builder_materials.json``.

Quantum Dot Builder
-------------------

Select ``alframework.builders.quantum_dot_builder.quantum_dot_builder_task``.
The builder makes one isolated dot per builder ID: it cuts a spherical dot from
a bulk crystal, or loads a prepared one, then optionally removes atoms and
places ligands. This configuration cuts dots of up to 12 Å radius from a bulk
binary compound and binds one to four methylamines atop the cation ``X``:

.. code-block:: json

   {
     "bulk_file": "bulk.extxyz",
     "radius_A": 12,
     "max_atoms": 250,
     "adsorbate_sampling": {"min_count": 1, "max_count": 4},
     "adsorbates": [
       {"smiles": "CN", "anchor_elements": ["N"], "surface_elements": ["X"]}
     ]
   }

.. list-table::
   :class: builder-gallery

   * - .. image:: ../_static/builders/quantum_dot_bare.png
          :alt: A stoichiometric dot cut from a bulk crystal.
     - .. image:: ../_static/builders/quantum_dot_decorated.png
          :alt: A dot with two surface vacancies and four kinds of ligand.
   * - A stoichiometric dot cut from a bulk crystal.
     - A dot with two surface vacancies and four kinds of ligand.

Cutting A Dot
~~~~~~~~~~~~~

``bulk_file`` names an ordered periodic binary compound.
The builder tries different cut centers and keeps the largest complete shell
of atoms within ``radius_A`` that gives a connected, stoichiometric dot whose
atoms each have at least ``min_coordination`` neighbors (default 2).
``radius_A`` is therefore an upper bound, and ``max_atoms`` can make the dot
smaller still. Use ``min_radius_A`` to require a minimum realized radius.
Coordination counts unlike-element neighbors within ``neighbor_cutoff_A``,
which defaults to 1.2 times the shortest unlike-element distance in the bulk.

To use a dot prepared elsewhere, such as a core–shell dot, give ``dot_file``
in place of ``bulk_file``, with contiguous coordinates, and set
``neighbor_cutoff_A`` explicitly. The dot keeps its composition, and any tags
in the file are stored in the metadata as ``parent_source_tags``, apart from
the builder's own tags.

Random Draws
~~~~~~~~~~~~

Each builder ID draws its material, radius, vacancies and ligands from
separate random streams, seeded by ``seed`` (default 0) and the ID. With the
same ID and seed, ``decorate: false`` gives the same dot with the same
vacancies and no ligands. ``max_atoms`` reserves room for the ligands either
way, so the dot is the same size with and without them.

Sizes And Materials
~~~~~~~~~~~~~~~~~~~

The following example draws one of two dots, the second twice as likely, of
either radius. ``X`` and ``Y`` stand for the cations of the two compounds. It
removes zero to two surface cations and places one to four methylamines on
cation ontop, bridge or hollow sites.

.. code-block:: json

   {
     "radius_A": [9, 12],
     "min_radius_A": 6,
     "max_atoms": 250,
     "materials": [
       {"id": "A", "bulk_file": "A.extxyz",
        "vacancies": [{"element": "X", "region": "surface", "max_count": 2}]},
       {"id": "B", "bulk_file": "B.extxyz", "weight": 2,
        "vacancies": [{"element": "Y", "region": "surface", "max_count": 2}]}
     ],
     "adsorbate_sampling": {"min_count": 1, "max_count": 4},
     "adsorbates": [
       {"smiles": "CN", "anchor_elements": ["N"], "surface_elements": ["X", "Y"],
        "site_types": ["ontop", "bridge", "hollow"]}
     ]
   }

``radius_A`` is one length or a list. Each ID draws one radius uniformly
from the list, and the builder cuts each radius once. ``materials`` holds
a pool of dots, each with a unique ``id`` and a positive ``weight``
(default 1). Each entry overrides the shared settings. An entry's own
``bulk_file`` or ``dot_file`` replaces the shared source, and a
``dot_file`` entry ignores the shared radii. The builder cuts every
material and radius at its first build, so an impossible one stops the
run early. Metadata records the drawn ``material_id`` and ``radius_A``.

.. _builders-dot-vacancies:

Vacancies
~~~~~~~~~

Each ``vacancies`` entry names an ``element`` and a ``region``, either
``surface`` or ``interior``. ``surface_depth_A`` sets the thickness of the
exterior band, measured from the dot's convex hull (default 1 Å).
``count`` fixes the number of vacancies, or ``min_count`` (default 0) and
``max_count`` give a range, drawn uniformly. Vacancies are drawn one at a
time, and only at sites where every remaining atom keeps
``min_coordination``. If too few such sites remain, or the vacancies would
split the dot, the build fails.

.. _builders-dot-ligands:

Ligands
~~~~~~~

Ligands use the surface builder's input formats, anchors, ``count`` and
``adsorbate_sampling`` settings, retry limits and clearances, including
``vdw_clearance``; see `Adsorbates`_ and `Placement`_. By default each ligand binds atop one exposed atom
(``mode: binding_sites`` with ``site_types: ["ontop"]``). Set
``site_types`` to any of ``ontop``, ``bridge`` and ``hollow``, or set
``mode: random`` for points drawn uniformly by area. The eligible exposed
atoms, optionally limited by ``surface_elements``, are triangulated as seen
from the dot's center. Bridge and hollow sites join only neighboring atoms,
which are bonded or share a bonded atom, so on a binary compound a cation
bridge spans one cation–anion–cation step. Each binding site holds one
ligand. A ligand is tilted from the site's outward normal by its
``tilt_bins`` or ``max_tilt_deg`` (see `Placement`_), then lifted along that
normal until it clears the dot. The
``adsorbates`` metadata records each ligand's atoms, site type,
``site_atom_indices`` and outward normal.

For fractional coverage, ``site_fraction`` counts the eligible exposed
atoms left after vacancies. It uses the same fixed or ranged targets, atom
cap check and ``site_coverage`` metadata as the surface builder; see
`Coverage As A Fraction Of Sites`_.

Tags, Cell And Charge
~~~~~~~~~~~~~~~~~~~~~

Tags mark the regions: ``0`` for interior atoms, ``1`` for exposed atoms
and ``2`` for ligand atoms. The dot is nonperiodic, with a total vacuum
gap of ``vacuum_A`` along each axis (default 20 Å). Sample with a fixed
cell: leave ``end_dens`` null. The multi-trajectory sampler's
``anomaly_check`` finds ligands that fragment or desorb; see
:ref:`samplers-runtime-screens`.

``charge`` (default 0) and the optional ``mult`` set the dot's electronic
state; see `Charged And Open-Shell Structures`_. Since a dot needs only the
Γ point, label it with VASP's Γ-only build (for example
``"QM_run_command": "vasp_gam"``), which is cheaper than the standard build.

.. _builders-charge:

Charged And Open-Shell Structures
---------------------------------

The quantum dot and nanotube builders take ``charge``, the structure's net
charge in elementary charges (an integer, default 0), and an optional
``mult``, its spin multiplicity. The builder refuses a multiplicity that the
structure's electron count can't have, such as a singlet with an odd number
of electrons. Vacancies and substitutions change the electron count, so with
a fixed ``mult``, choose defect counts that keep its parity the same in every
structure, for example a fixed ``count``. Both values go into the structure's metadata, and labelers use
them ahead of their own configured charge and spin, as for any structure with
its own ``charge`` and ``mult``. A quantum dot always records its charge; a
nanotube records them only when its configuration sets ``charge`` or
``mult``, so a configured labeler charge applies to tubes that don't.

ORCA and Q-Chem take both values. VASP sets ``NELECT`` from the charge, and
``ISPIN`` and ``NUPDOWN`` from a multiplicity other than 1; don't also set
``nelect`` or the deprecated ``net_charge``. Quantum ESPRESSO sets
``tot_charge``, and ``nspin`` and ``tot_magnetization``. A charged periodic
structure, such as a periodic nanotube, is neutralized by each code's
uniform background charge. Without a ``mult``, configure the spin in the QM
settings. GPU4PySCF excited-state labeling requires an even-electron singlet.
ASE's other calculators refuse a charged or open-shell structure, since they
would ignore its state; other packages' calculators get both values in
``atoms.info``. See :doc:`qm_interfaces` for each labeler's settings.

Keep the electronic state consistent across a training set, or model the
different charge states explicitly.

.. _builders-rdkit-seeds:

Preparing Molecular Seeds With RDKit
------------------------------------

Before running ``rdkit_molecule_builder_task``, prepare the seeds on a CPU with
the ``topology`` extra. For one molecule, supply a reference with explicit
hydrogens. To generate references from SMILES instead, see
:ref:`builders-rdkit-collection`.

Save the preparation settings in ``seed_config.json``. The reference must
match the SMILES, including its charge and bonds.

.. code-block:: json

   {
     "smiles": "CCO",
     "reference_geometry": "reference.xyz",
     "reference_charge": 0,
     "geometry_screen": {"vdw_clearance": 0.5},
     "pool_size": 50000,
     "seed_size": 5000
   }

.. code-block:: bash

   python -m alframework.builders.rdkit_molecules_builder --config seed_config.json --output-dir seeds

RDKit generates geometries around the reference at increasing levels of
distortion. ALF screens them and uses farthest-point sampling (FPS) within
each level to select a varied set of seeds. This step runs no QM, dynamics
or force-field optimization. Choose a new output directory for each run.

.. list-table::
   :header-rows: 1
   :widths: 34 16 50

   * - Field
     - Default
     - Meaning
   * - ``smiles``, ``reference_geometry``
     - Required
     - The molecule, and its explicit-hydrogen reference geometry. A relative path
       starts from the seed configuration file.
   * - ``reference_charge``
     - From the SMILES
     - Molecular charge of the reference. It must match the SMILES formal charge.
   * - ``pool_size``, ``seed_size``
     - ``50000``, ``5000``
     - Geometries to accept into the pool, and how many to select from it.
   * - ``seed``, ``threads``
     - ``42``, ``1``
     - Random seed and number of RDKit threads for embedding one molecule.
   * - ``box_size_mult``, ``max_embedding_rounds``, ``polar_h``
     - ``4.0``, ``5``, ``true``
     - Embedding box size multiplier, maximum rounds per distortion level,
       and whether hydrogens on N, O, or S use the heavy-atom scales.
   * - ``bond_scales``, ``angle_scales``, ``xh_bond_scales``, ``xh_angle_scales``,
       ``torsion_scales``
     - Six levels each
     - How far each distortion level widens the bounds around the reference. All five
       lists must be the same length, one entry per level.
   * - ``geometry_screen``
     - See below
     - For both single molecules and collections, the allowed bond lengths
       must include the reference length. Set
       ``0 < bond_min_scale <= 1 <= bond_max_scale``. For one molecule,
       the defaults are ``bond_min_scale`` (``0.85``),
       ``bond_max_scale`` (``1.5``), ``nonbonded_min_scale`` (``1.4``),
       ``connectivity_scale`` (``1.25``), and ``min_distance_A`` (``0.7`` Å).
       The optional ``vdw_clearance`` is off by default.

To screen for close contacts in one molecule or a
:ref:`SMILES collection <builders-rdkit-collection>`, set
``geometry_screen.vdw_clearance`` in the preparation file. The example sets
the minimum distance between atoms three or more bonds apart to half the
sum of their van der Waals radii. Omit the setting or use ``0`` to disable
this extra check.

Before generating a pool, ALF checks each reference for close contacts.
Even with ``vdw_clearance`` off, every nonbonded pair must be farther
apart than ``connectivity_scale`` times the sum of its covalent radii.
If a reference fails, inspect the reported pair and its bonds before
changing the limit.

The suggested sampler settings in the manifest carry over the bond limits,
``connectivity_scale`` and any ``vdw_clearance`` under ``topology_check``. The pool's
``nonbonded_min_scale`` applies only during preparation. The suggested
sampler uses ``min_distance_A`` as ``distcut`` for all atom pairs.
See :ref:`samplers-vdw-clearance`.

How ALF Fills The Pool
~~~~~~~~~~~~~~~~~~~~~~

ALF divides ``pool_size`` evenly across distortion levels, assigning any
remainder to the least distorted levels first. If RDKit finds inconsistent
distance bounds during triangle smoothing, ALF widens only the intervals
that exclude the reference distances and tries smoothing once more. The
geometry screen still applies.

Each round requests the number of geometries still missing at that level.
If RDKit returns none and the level has no accepted frames, ALF stops
preparing that pool. If the level already has accepted frames, ALF can use
the remaining rounds. On POSIX, Ctrl-C may take effect only after the
current embedding call finishes.

If a level falls short, check ``embedded`` and ``rejection_counts`` in the
reported rounds. Increasing ``max_embedding_rounds`` can help when some frames
pass. If the screen rejects every frame, check the reference geometry
and the ``geometry_screen`` settings first.

Using The Seeds
~~~~~~~~~~~~~~~

The output directory holds ``pool.h5``, ``seed.h5``, a copy of the reference,
``builder_config.json``, and ``seed_manifest.json``. The last file records every setting
and file fingerprint, and suggests the matching settings under ``alf_configuration``.
Add them to your run:

.. code-block:: json

   {
     "builder_task": "alframework.builders.rdkit_molecules_builder.rdkit_molecule_builder_task",
     "builder_config_path": "seeds/builder_config.json",
     "bootstrap_set": 5000,
     "finite_bootstrap": true
   }

Set ``bootstrap_set`` to ``seed_size``. To replace seeds whose labels fail, set it lower
and set ``bootstrap_spares`` to the rest of ``seed_size``; see
:doc:`configuration`. The builder config needs ``seed_manifest_path``,
pointing at ``seed_manifest.json``, and can set ``selection_seed`` (default ``42``). Seed directories
prepared before the manifest had this name hold ``provenance.json`` instead; their own
``builder_config.json`` already points at it.

The builder checks the fingerprints of ``seed.h5`` and the reference copy
against the manifest. During bootstrap it supplies the seeds in file order
for labeling. After bootstrap it draws geometries from closed label shards.
The atoms carry the ``topology_atom_ids`` that the sampler's
``topology_check`` needs. See :ref:`samplers-runtime-screens`.

.. _builders-rdkit-collection:

Preparing A SMILES Collection With RDKit
----------------------------------------

Prepare a collection of isolated molecules with the ``topology`` extra on CPU.
The ``molecules`` field accepts either an inline list or a path to a JSON list
relative to the config file. Each string is a training molecule. To reserve a
whole molecule for evaluation, use a record with ``split`` set to ``validation``
or ``holdout``. Supply connected, neutral, closed-shell SMILES. Canonically
equivalent SMILES are rejected even if they occur in different splits.
Save the following settings in ``collection.json``.

.. code-block:: json

   {
     "molecules": ["C=O", "CCCCO", {"smiles": "CC=O", "split": "holdout"}],
     "max_atoms": 40,
     "max_conformers": 3,
     "pool_size": 48,
     "seed_size": 12,
     "bootstrap_per_molecule": 8,
     "processes": 2,
     "skip_failed_molecules": true,
     "seed": 42
   }

.. code-block:: bash

   python -m alframework.builders.rdkit_molecules_builder --config collection.json --output-dir run

RDKit generates the reference conformers for each molecule. If it embeds
none, ALF retries once with random starting coordinates. RDKit relaxes the
references with MMFF94 or UFF when available. ALF keeps up to
``max_conformers`` distinct references (default 1), capped at ``seed_size``.

ALF prepares a screened pool of ``pool_size`` geometries **per reference**
(default 48) using the :ref:`single-molecule procedure <builders-rdkit-seeds>`.
It interleaves the FPS selections from the pools to give ``seed_size`` seeds
**per molecule** (default 12). With the settings above, three references
give 144 pool geometries and 12 seeds.

For collections, ``max_embedding_rounds`` defaults to 20 per distortion level
and ``geometry_screen.nonbonded_min_scale`` to 1.25 times the sum of covalent
radii. ``bootstrap_per_molecule`` defaults to 8 or
``seed_size``, whichever is smaller. ``max_atoms`` optionally caps the count
including explicit hydrogens.

Choosing Processes And Threads
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

In ``collection.json``, ``processes`` limits how many molecules ALF prepares
at once. Each worker uses up to ``threads`` RDKit threads to embed one
molecule. Both settings take positive integers and default to 1. Keep
``processes × threads`` within your CPU allocation. The example uses two
workers with one embedding thread each.

For multiple processes, use the command above or call
``prepare_rdkit_collection`` from an importable script under
``if __name__ == "__main__":``. Leave ``processes`` at 1 in a notebook.

Handling Failed Molecules
~~~~~~~~~~~~~~~~~~~~~~~~~

By default, the first preparation failure stops the run without publishing
a collection. Set ``skip_failed_molecules`` to ``true`` to keep the other
molecules if RDKit cannot embed a reference or too few geometries pass the
screen. If preparation fails for any chosen reference conformer, ALF omits
the whole molecule. The remaining molecules keep their order and seeds.

ALF checks the settings and molecule list before preparing any molecule.
Invalid SMILES, duplicate molecules and invalid settings still stop the
run. So do worker crashes, cleanup failures, interrupts and the loss of
all training molecules. On POSIX, Ctrl-C may take effect only after the
current embedding call finishes.

Checking The Prepared Collection
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Check the skipped counts by split in the command output. With skipping
enabled, ``panel_manifest.json`` lists each omitted molecule under
``skipped_molecules`` with its ``split`` and ``reason``. ALF does not replace
skipped molecules. For example, if only one of the two training molecules
above succeeds, ``bootstrap_set`` is 8 instead of 16.

In the output directory, ``builder_config.json`` lists seed files only for
the prepared training molecules. ``panel_manifest.json`` records the files
and fingerprints for all prepared splits. Under ``alf_configuration``, use
the ``master`` and ``sampler`` entries alongside your QM and ML settings.
Run from the generated directory so the relative input paths resolve. The
``rdkit_collection_builder_task`` cycles through the training molecules in the
listed order, taking one geometry per molecule on each bootstrap pass. Each
training molecule supplies ``bootstrap_per_molecule`` initial candidates.
The remaining seeds serve as spares for failed labels and can also be picked
for later dynamics. Validation and holdout seeds are available for separate
evaluation.

Nanotube Builder
----------------

Select ``alframework.builders.nanotube_builder.nanotube_builder_task``. The
builder rolls a 2D sheet into a tube, then optionally replaces or removes
atoms of its wall and places ligands on its outer surface.

.. code-block:: json

   {
     "sheet_file": "sheet.extxyz",
     "chirality": [[8, 0], [6, 6], [8, 4]],
     "length_A": [10.0, 20.0],
     "periodic": true,
     "vacuum_A": 12.0,
     "seed": 0
   }

.. list-table::
   :class: builder-gallery

   * - .. image:: ../_static/builders/nanotube_periodic.png
          :alt: A periodic tube, repeating along its axis.
     - .. image:: ../_static/builders/nanotube_finite.png
          :alt: A finite tube with every bond the cut broke capped.
   * - A periodic tube, repeating along its axis.
     - A finite tube with every bond the cut broke capped.

.. list-table::
   :class: builder-gallery

   * - .. image:: ../_static/builders/nanotube_decorated.png
          :alt: A periodic tube with two substituted wall atoms, a vacancy and three kinds of ligand.
     - .. image:: ../_static/builders/nanotube_decorated_end.png
          :alt: The same tube seen along its axis.
   * - A periodic tube with two substituted wall atoms, a vacancy and three kinds of ligand.
     - The same tube seen along its axis.

Sheet And Chirality
~~~~~~~~~~~~~~~~~~~

The sheet is either ``sheet_file``, an ASE-readable structure whose cell
vectors a and b lie in the sheet, or a two-atom honeycomb given as
``"honeycomb": {"elements": ["X", "Y"], "bond_A": 1.4}``. Use the same
element twice for a single-element sheet. Relative paths are read from
``master_directory``. A sheet file needs vacuum along c; a layer that the
file wraps across the c boundary is joined back together first.

For chiral indices (n, m), the sheet vector C = n·a + m·b becomes the
circumference, and the shortest sheet vector T perpendicular to C becomes the
tube's repeat along its axis. The indices follow the usual convention, in which
the vectors of a hexagonal sheet are 60° apart: (n, n) is armchair and (n, 0)
zigzag for a honeycomb. If a sheet file gives equal vectors 120° apart, as many
do, the builder uses a + b in place of b, which is the same lattice. Other sheets
use the file's own a and b. Each atom keeps its height above the sheet's
middle as a distance from the tube's middle radius, so a sheet several atoms
thick keeps its layers.

Each structure draws one chirality from ``chirality`` and a length from
``length_A`` (default 10 Å), a number or a ``[low, high]`` range, and repeats
T until the tube is at least that long. The same molecule ID and ``seed``
always give the same tube. ``max_atoms`` refuses larger structures, counting
caps and ligands, and ``shake`` (Å, default 0) displaces every atom by a
Gaussian of that width.

Rolling squeezes a sheet's inner layers, so a tube can be too narrow for its
sheet. The builder refuses a tube whose inner layer would reach the axis, and
one with atoms closer than ``min_dist_A``, by default three quarters of the
sheet's own closest distance between atoms. The error names the chirality;
give a larger one. Ligands keep the clearances they were placed with instead,
and a shake that brings a ligand atom into covalent contact with the tube or
another ligand fails the build.

Bonds, for the open ends, vacancies and binding sites, join atoms within
``bond_scale`` (default 1.2) times their summed covalent radii.

Periodic And Finite Tubes
~~~~~~~~~~~~~~~~~~~~~~~~~

``periodic`` chooses between two kinds of tube:

* **Periodic** (the default): the tube repeats along the cell's c axis, with
  ``vacuum_A`` (default 10 Å) around it along a and b. ``vacuum_axes`` is
  ``["a", "b"]``, so a labeler's k-point spacing gives one point across the
  tube; see :ref:`qm-quantum-espresso`.
* **Finite**: a tube of that length with ``vacuum_A`` beyond it in every
  direction, like a molecule. Edge atoms that the cut leaves with less than
  half their bonds are dropped, as they would dangle from the end; the tube's
  metadata gives the count as ``dropped_atoms``. Without ``termination``, the
  ends stay open. ``termination`` caps them with one atom along every bond the
  cut broke: ``{"element": "H", "bond_A": 1.09}`` puts a hydrogen 1.09 Å from
  the atom that kept the bond. Both fields are optional, with those defaults.

Sample either kind with a fixed cell: leave ``end_dens`` null.

Vacancies And Substitutions
~~~~~~~~~~~~~~~~~~~~~~~~~~~

``substitutions`` replaces wall atoms with another element, and
``vacancies`` removes them. This example puts one or two ``Z`` atoms in place
of ``X`` and removes up to one more ``X``:

.. code-block:: json

   {
     "substitutions": [{"element": "X", "substitute": "Z", "min_count": 1, "max_count": 2}],
     "vacancies": [{"element": "X", "max_count": 1}]
   }

Each entry names the ``element`` it acts on, and either ``count`` or a
``min_count`` (default 0) to ``max_count`` range, drawn uniformly. A
substitution entry also names its ``substitute``. Substitutions are drawn
first, at distinct sites, and keep the wall's geometry. Vacancies are then
drawn one at a time from the atoms no substitution changed, and only where
every remaining atom keeps ``min_coordination`` bonds (default 2). If too few
such sites remain, or the vacancies would split the tube, the build fails. A
vacancy leaves its hole open. On a finite tube, a vacancy at an end also
removes that atom's caps.

A substitution can leave the tube with an odd number of electrons; set its
``charge`` and ``mult`` to match. See `Charged And Open-Shell Structures`_.
The ``substitutions`` metadata gives each new atom's index, and
``vacancies`` gives each removed atom's element and position.

Ligands
~~~~~~~

Ligands bind to the outer wall, with the quantum dot builder's settings and
defaults; see :ref:`builders-dot-ligands`. Each ligand binds atop one exposed
atom unless its ``site_types`` or ``mode`` ask for other sites. Exposed atoms
lie within ``surface_depth_A`` (default 1 Å) of the outermost layer, so on a
sheet several atoms thick only the outer layer takes ligands. Bridge and
hollow sites join neighboring atoms, triangulated over the unrolled wall, and
each site's outward normal points away from the axis. On a periodic tube,
ligands clear the tube's and each other's periodic images along the axis,
including their own, by the same clearances. They are checked before any
``shake``. ``site_fraction`` counts the eligible exposed atoms left
after vacancies. After placement, a and b grow so ``vacuum_A`` stays clear
beyond the ligands.

With the same ID and seed, ``decorate: false`` gives the same tube and
defects without ligands, since the defects and ligands draw from random
streams of their own.

Tags And Metadata
~~~~~~~~~~~~~~~~~

Tags mark the regions: ``1`` for exposed wall atoms, ``0`` for the rest of
the wall and the end caps, and ``2`` for ligand atoms. The
``nanotube_builder`` metadata records the chirality, repeats, radius, cut
bonds, defects and ``adsorbates``, which lists each ligand's atoms, site and
outward normal. The multi-trajectory sampler's ``anomaly_check`` uses them to
find ligands that fragment or desorb; see :ref:`samplers-runtime-screens`.

Polymer Builder
---------------

``polymer_builder_task`` builds periodic boxes or finite clusters of polymer chains. It needs RDKit (the
``topology`` extra).

.. list-table::
   :class: builder-gallery

   * - .. image:: ../_static/builders/polymer_box.png
          :alt: A periodic box of chains, packed at low density for sampling to compress.
     - .. image:: ../_static/builders/polymer_cluster.png
          :alt: A finite cluster of whole repeat units from several chains, cut from a box and capped.
   * - A periodic box of chains, packed at low density for sampling to compress.
     - A finite cluster of whole repeat units from several chains, cut from a box and capped.

.. code-block:: json

   {
     "polymers": [
       {"repeat_unit": "[*]CC(C)[*]", "repeats": [5, 10]},
       {"repeat_unit": "[*]OCC[*]", "repeats": 8, "caps": ["[*]C", null], "weight": 0.5},
       {"units": ["[*]CC[*]", "[*]CC(C)[*]"], "sequence": "random", "fractions": [0.7, 0.3], "repeats": 12}
     ],
     "chains": [3, 6],
     "density_g_cm3": [0.4, 0.5],
     "min_dist_A": 1.8,
     "seed": 0
   }

A repeat unit is SMILES with two attachment points, ``[*]``: the first is the head and the second the
tail. A chain of N repeats joins each unit's tail atom to the next unit's head atom. ``caps`` gives the head
and tail caps as SMILES with one ``[*]``; ``null``, the default, caps with hydrogen. ALF labels each box as
neutral and closed-shell, so the builder refuses chains with a net formal charge or unpaired electrons;
zwitterionic units are fine. Chains keep the stereocenters and
double-bond geometries that the SMILES gives, also next to an attachment point. Stereocenters that the SMILES
leaves unspecified come out random, so chains are atactic unless the SMILES says otherwise.

A copolymer lists its repeat units under ``units`` instead of ``repeat_unit``, and ``repeats`` counts all the
units in a chain. ``sequence`` arranges them:

* ``"random"`` (the default) draws each unit independently, by ``fractions``;
* ``"alternating"`` uses the units in turn, in the listed order;
* ``"block"`` makes one block of each unit, in the listed order, sized by ``fractions``.

``fractions`` gives each unit's share, equal by default; alternating copolymers take none. Each chain's
metadata lists its ``sequence``, as indices into ``units``. Graft and branched polymers, networks, and boxes
at melt density need a dedicated polymer builder; load their structures with a file-based builder.

Each structure draws a number of chains from ``chains``, and for each chain a polymer, by ``weight``, and a
length from ``repeats``. RDKit embeds ``conformers`` (default 8) random conformations of each chain and
relaxes them with MMFF, or UFF where MMFF lacks parameters (``"relax": false`` skips this). The chains are
then packed into a cubic periodic box sized for a density drawn from ``density_g_cm3``:

1. The chains start at random positions and orientations in a box eight times larger by volume.
2. The box shrinks in steps of 5% in length. After each step, chains with atoms closer than ``min_dist_A``
   to another chain, or to their own periodic image, are moved, rotated or swapped for another of their
   conformations until none are, for up to ``sweeps`` (default 200) rounds.

The chains keep their shapes while they are packed, so they can't interpenetrate as they do in a liquid,
and packing works up to roughly half a typical polymer density. Build at such a density and compress the
box during sampling with the sampler's density schedule (``end_dens``; see :doc:`samplers`). When a box
can't reach its density, the error says how far it got. ``max_atoms`` refuses larger boxes. The same
molecule ID and ``seed`` always give the same box.

``periodic`` chooses between two kinds of structure:

* **Periodic** (the default): the box described above.
* **Finite**: the chains form one molecule in vacuum. They are packed the same way, but only contacts
  between different chains count and nothing wraps across the box, so every chain stays whole; here
  ``density_g_cm3`` sets how tightly the chains are drawn together. The cluster is centered in a cell with
  ``vacuum_A`` (default 10 Å) between it and its periodic images, for labelers that need a cell, and
  ``vacuum_axes`` is ``["a", "b", "c"]``. With ``"chains": 1`` the structure is a single chain. Samplers
  keep the cell fixed, so leave ``end_dens`` null.

Clusters Cut From A Box
~~~~~~~~~~~~~~~~~~~~~~~

``cluster`` cuts each structure out of a periodic box, as the OPoly26 dataset (Levine et al.,
`arXiv:2512.23117 <https://arxiv.org/abs/2512.23117>`__) cuts its clusters from polymer cells. The builder
packs the box as above, draws one repeat unit, and adds whole repeat units in order of their distance from
it while the cluster stays within an atom budget. Each bond the cut breaks between two units gets a hydrogen
on the kept side, along the old bond, at the two atoms' covalent bond length. The result is one finite
structure of chain pieces, centered with ``vacuum_A`` (default 10 Å) of vacuum between it and its images,
with ``vacuum_axes`` ``["a", "b", "c"]``:

.. code-block:: json

   {
     "polymers": [{"repeat_unit": "[*]CC[*]", "repeats": [8, 12]}],
     "chains": [16, 20],
     "density_g_cm3": [0.45, 0.5],
     "sweeps": 600,
     "cluster": {"atoms": [150, 200, 300]}
   }

``cluster.atoms`` is the most atoms a cluster may have, caps included: one number, or a list from which each
structure draws one (default ``[150, 200, 300]``). A cluster stops growing before a unit that would reach
past half the box, where it would meet units it already holds at a nearer image, so a box too small for the
budget gives smaller clusters. For clusters of the full budget, give the box enough chains and repeats that
it is wider than the largest cluster across; more chains need more ``sweeps`` to pack.
Units must join by single bonds, so that one hydrogen restores each cut atom's valence.
The metadata records the cut under ``polymer_builder.cluster``: the
drawn unit, the units and caps kept, the budget, the box it came from, and ``stopped_by``, which is ``budget``
or ``box``.

The clusters are cut from a box at the builder's density, not from a melt compressed in MD. Sample them as
finite structures: a well potential (``well_params`` in ``MLMD_calculator_options``) keeps the pieces
together, ``translate_to_center`` keeps the cluster in place, and ``end_dens`` stays null. A molecular
labeler, or a teacher model for molecules, labels them; see :doc:`qm_interfaces`.
:doc:`../examples/polymer_clusters` runs the whole loop on one machine with small clusters.

.. _builders-metal-complex:

Metal Complex Builder
---------------------

Use ``alframework.builders.metal_complex_builder.metal_complex_builder_task`` to build one
nonperiodic coordination complex per molecule ID. `Architector <https://github.com/lanl/Architector>`__
places ligands around the metal and evaluates candidate geometries. Install it on the builder
workers and wherever you run local previews (see :ref:`Architector installation <architector-install>`).

The two :doc:`example complexes <../examples/structure_builders>` each have six donor atoms
(blue) around the central metal. The number of ligands depends on how many sites each one occupies.

.. list-table::
   :class: builder-gallery
   :widths: 50 50

   * - .. image:: ../_static/builders/metal_complex_bidentate.png
          :alt: Each of three ligands has two rings and binds the orange metal through two blue donor atoms.
     - .. image:: ../_static/builders/metal_complex_monodentate.png
          :alt: Six separate ligands each bind to the pink metal center through a single blue donor atom.
   * - Three bidentate ligands each occupy two sites.
     - Six monodentate ligands each occupy one site.

The second example uses a metal in oxidation state +3 with no unpaired electrons.
To build a complex with that geometry and state, replace ``<metal symbol>`` with a suitable
metal and each ``<ligand>`` with the Architector name of a neutral monodentate ligand.
Adjust ``metal_ox`` and ``metal_spin`` for other states.

.. code-block:: json

   {
     "complexes": [
       {
         "name": "octahedral",
         "core": {"metal": "<metal symbol>", "coreType": "octahedral"},
         "ligands": ["<ligand>", "<ligand>", "<ligand>", "<ligand>", "<ligand>", "<ligand>"],
         "parameters": {"metal_ox": 3, "metal_spin": 0, "return_only_1": true}
       }
     ],
     "conformer": "lowest",
     "vacuum_A": 10.0,
     "seed": 0
   }

Choosing A Complex And Conformer
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

ALF makes two choices for each molecule ID.

1. **Draw an entry from** ``complexes``. Give each entry a ``core`` with ``metal`` or ``smiles``.
   You can also supply ``ligands``, native Architector ``parameters``, a ``name`` and a positive
   ``weight`` (default 1). An entry with twice the weight is twice as likely to be drawn.
2. **Select a conformer** from the geometries Architector returns for that entry.
   ALF excludes initial geometries from failed optimizations and candidates with nonfinite
   energies. The default ``conformer`` setting, ``"lowest"``, picks the remaining candidate
   with the lowest energy. ``"random"`` draws uniformly from the same candidates.
   If none qualify, the build fails.

Specify each ligand by its library name or by a dictionary with ``smiles`` and ``coordList``.
Use zero-based donor atom indices in ``coordList``, or pairs of donor atom and core site
indices. Architector can fill unused sites, so specify all ligands when composition matters.

For a faster preview, set ``parameters.return_only_1`` to ``true``. This limits Architector
to one result, leaving no choice of conformer. Omit ``parameters.crest_sampling`` or set it
to ``false``. ALF rejects other values because CREST can update energies without updating
the ASE coordinates.

Checking The Result
~~~~~~~~~~~~~~~~~~~

* **Electronic state.** ALF records the total ``charge`` and spin multiplicity ``mult`` of the
  complex. The multiplicity is one plus the number of unpaired electrons Architector reports.
  This state can differ from the one xTB used during construction. Set ``parameters.full_charge``
  and ``parameters.full_spin`` to require a particular charge and number of unpaired electrons.
  A mismatch fails the build. ``parameters.metal_spin`` applies only to the metal.
* **Labeling.** Use a labeler that reads the state, such as :ref:`ORCA or Q-Chem <qm-ase-orca-qchem>`
  or :ref:`ADF <qm-ams>`. A model that sees only elements and positions cannot distinguish
  different electronic states of the same geometry.
* **Cell.** ``vacuum_A`` sets the total gap along each axis in Å (default 10). ALF places
  half the gap on each side. Set it to 0 to leave the molecule without a cell.
* **Reproducibility.** The integer ``seed`` (default 0) and molecule ID control ALF's draws.
  They also determine Architector's seed unless you set ``parameters.seed``. Open Babel can
  still produce different coordinates. Save the structures for exact reuse. The
  ``metal_complex_builder`` metadata records the entry index, name, requested ligands,
  oxidation state, seed, selected conformer and number of eligible conformers.

Related Examples
----------------

.. list-table::
   :header-rows: 1
   :widths: 28 42 30

   * - Example
     - Builder task
     - Notes
   * - ``examples/simple_water``
     - ``alframework.builders.builders.simple_condensed_phase_builder_task``
     - Single condensed-phase water candidate per builder task.
   * - ``examples/simple_water_multi_builder``
     - ``alframework.builders.builders.simple_multi_condensed_phase_builder_task``
     - Up to five water clusters per builder task, feeding :ref:`water-batched-dynamics`.
   * - ``examples/molten_salt``
     - ``alframework.builders.moltensalt_builder.atomic_system_task``
     - Charge-neutral random ionic atomic systems.
   * - ``examples/UO2``
     - ``alframework.builders.builders.simple_cfg_loader_task``
     - Loads pre-generated ``.cfg`` structures.
   * - ``examples/seeded_active_learning`` and ``examples/fine_tuning``
     - ``alframework.builders.builders.simple_cfg_loader_task``
     - Start from a seed structure and existing labels or models.
   * - ``examples/large_scale``
     - ``alframework.builders.builders.simple_multi_condensed_phase_builder_task``
     - Several condensed-phase candidates per builder task at scale.
   * - ``examples/carbonate_electrolyte``
     - ``alframework.builders.rdkit_condensed_phase_builder.rdkit_condensed_phase_builder_task``
     - Salt pairs and solvents from SMILES packed into periodic boxes, labeled with VASP or PySCF.
   * - ``examples/polymer_clusters``
     - ``alframework.builders.polymer_builder.polymer_builder_task``
     - Clusters of whole repeat units cut from packed polymer boxes, labeled with PySCF on one machine.
   * - ``examples/reactive_sampling``
     - ``alframework.builders.reactive_builder.load_reactive_task``
     - Loads reactant, transition-state, and product structures.
   * - ``examples/IL``
     - ``alframework.builders.builders.simple_condensed_phase_builder_task``
     - Condensed-phase ionic-liquid style mixtures.
   * - ``examples/AcAc_excited_pyseqm``
     - ``alframework.builders.rdkit_molecules_builder.rdkit_molecule_builder_task``
     - RDKit seeds for one molecule.
   * - ``examples/molecular_excited_states``
     - ``alframework.builders.rdkit_molecules_builder.rdkit_collection_builder_task``
     - ``prepare.py`` builds the seed files and configuration for a SMILES panel.
   * - ``examples/CPP_excited_gpu4pyscf``
     - ``custom_modules.ring_molecule_builder_task``
     - A builder of the example's own that replays prepared ring-molecule seeds.
   * - ``examples/surface_adsorption``
     - ``alframework.builders.surface_builder.surface_builder_task``
     - Slabs and adslabs from several bulk crystals, material pools, and size sweeps.
   * - ``examples/surface_training``
     - ``custom_modules.surface_training_builder_task``
     - Wraps ``surface_builder_task`` to rattle the atoms; a pool of slabs with
       ligands and frozen bottom layers.
   * - ``examples/structure_builders``
     - ``nanotube_builder_task``, ``polymer_builder_task`` and ``metal_complex_builder_task``
     - Starting configurations for periodic and finite nanotubes, a doped tube with ligands, polymer boxes and
       clusters cut from them, and metal complexes, with a preview script.

Builder API Links
-----------------

You can link from this guide directly to API pages:

* :doc:`Builders package API <../api_documentation/alframework.builders>`
* :doc:`Core builders module <../api_documentation/alframework.builders.builders>`
* :doc:`Reactive builder module <../api_documentation/alframework.builders.reactive_builder>`
* :doc:`External geometry module <../api_documentation/alframework.builders.external_geometry_builder>`
* :doc:`RDKit molecule module <../api_documentation/alframework.builders.rdkit_molecules_builder>`
* :doc:`Defect crystal module <../api_documentation/alframework.builders.defect_crystal_builder>`
* :doc:`Surface builder module <../api_documentation/alframework.builders.surface_builder>`
* :doc:`Quantum dot builder module <../api_documentation/alframework.builders.quantum_dot_builder>`
* :doc:`Nanotube builder module <../api_documentation/alframework.builders.nanotube_builder>`
* :doc:`Metal complex builder module <../api_documentation/alframework.builders.metal_complex_builder>`
* :doc:`Polymer builder module <../api_documentation/alframework.builders.polymer_builder>`
* :doc:`Adaptive builder module <../api_documentation/alframework.builders.adaptive_builder>`
* :doc:`Adaptive recipe counts module <../api_documentation/alframework.tools.adaptive_recipes>`
* :doc:`Revisit builder module <../api_documentation/alframework.builders.revisit_builder>`
* :doc:`Saved frames module <../api_documentation/alframework.tools.revisit_frames>`
* :doc:`Adsorbate loading and placement module <../api_documentation/alframework.builders.ligand_placement>`
* :doc:`Vacancy and substitution module <../api_documentation/alframework.builders.point_defects>`
* :doc:`RDKit condensed-phase module <../api_documentation/alframework.builders.rdkit_condensed_phase_builder>`

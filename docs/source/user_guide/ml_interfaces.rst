ML Interfaces
=============

ML interfaces connect ALF's active-learning loop to machine-learned interatomic
potential (MLIP) packages. They train or fine-tune models on ALF's HDF5 labels, and
load the trained models for sampling, as ASE calculators or as batched evaluators
for the TorchSim and ALCHEMI engines.

Supported MLIP Packages
-----------------------

HIPPYNN models can be trained from scratch or fine-tuned. MACE and UMA models are
fine-tuned from pretrained checkpoints.

.. list-table::
   :header-rows: 1
   :widths: 24 76

   * - Package
     - Associated training task
   * - HIPPYNN
     - ``alframework.ml_interfaces.hippynn.train_HIPPYNN_ensemble_task``
   * - HIPPYNN, several electronic states
     - ``alframework.ml_interfaces.hippynn.train_excited_state_HIPPYNN_ensemble_task``.
       See :doc:`excited_states`.
   * - HIPPYNN, across several nodes
     - ``train_HIPPYNN_ensemble_multinode_task`` and
       ``train_excited_state_HIPPYNN_ensemble_multinode_task``, in the same module. See
       :ref:`ml-multinode-training`.
   * - NeuroChem/ANI
     - ``alframework.ml_interfaces.neurochem_interface.train_ANI_model_task``
   * - Fine-tuning a pretrained HIPPYNN, MACE, or UMA model
     - ``alframework.ml_interfaces.fine_tuning.fine_tune_ensemble_task``, or
       ``fine_tune_ensemble_multinode_task`` across nodes. See :doc:`fine_tuning`.

The sampler loads the trained models with one of these loaders:

.. list-table::
   :header-rows: 1
   :widths: 22 39 39

   * - Model
     - ``ase_calculator``
     - ``batched_calculator``
   * - HIPPYNN
     - ``alframework.ml_interfaces.hippynn.HIPNN_ASE_load_ensemble``
     - ``alframework.ml_interfaces.hippynn.load_hippynn_batched_ensemble``
   * - HIPPYNN, several electronic states
     - —
     - ``alframework.ml_interfaces.hippynn.load_hippynn_excited_state_ensemble``; see
       :doc:`excited_states`.
   * - MACE fine-tuned by ALF
     - —
     - ``alframework.ml_interfaces.fine_tuning.mace.load_mace_batched_ensemble``
   * - UMA fine-tuned by ALF
     - —
     - ``alframework.ml_interfaces.fine_tuning.uma.load_uma_batched_ensemble``
   * - NeuroChem/ANI
     - ``alframework.ml_interfaces.neurochem_interface.NeuroChemCalculator``
     - —

Loaders that score one model's uncertainty with a neural tangent kernel are listed in
:doc:`uncertainty_sources`.

.. note::

   NeuroChem is a legacy path. ALF's automated tests run it against a stand-in for
   its backend, and ``mlmd_trajectories_task`` doesn't support it.

Training tasks run on ``alf_ML_executor``. The number of GPUs available to the
task is passed from the master configuration through ``gpus_per_node``. The
actual cluster resources are controlled by the Parsl configuration; see
:doc:`parsl`.

.. _ml-interface-extension-points:

How ALF Uses ML Interfaces
--------------------------

ALF uses ML code through three configuration hooks.

Training task
   The ``ML_task`` field in ``master_config.json`` is an import string for a
   Python function that trains or updates a model ensemble. ALF submits this
   task through Parsl on the ``alf_ML_executor`` executor. The multi-node tasks
   instead run one app per ensemble member on it; see :ref:`ml-multinode-training`.

Sampler calculator
   The ``ase_calculator`` field in sampler configuration files is an import
   string for a function or class that loads trained models for ML-driven
   sampling. For the default MLMD sampler, the loader usually returns a list of
   ASE calculators that ALF wraps with
   ``alframework.samplers.ASE_ensemble_constructor.MLMD_calculator``.

Batched evaluator
   The ``batched_calculator`` field in sampler configuration files is an import
   string for a loader that evaluates every member on a whole batch of structures
   at once, for the ``torchsim`` and ``alchemi`` engines. See :ref:`extending-models`
   for what it returns.

These hooks are separate. A new ML architecture can use ALF's standard training
loop, its samplers, or both, as long as it follows the expected function signatures
and calculator or evaluator behavior.

.. _ml-interface-common-configuration:

Common Configuration Fields
---------------------------

Master configuration
   These fields connect ALF's active-learning loop to the ML task.

   .. list-table::
      :header-rows: 1
      :widths: 30 70

      * - Field
        - Meaning
      * - ``ML_task``
        - Import string for the model-training task.
      * - ``ML_config_path``
        - JSON file containing backend-specific training options.
      * - ``model_path``
        - Output pattern for model directories, commonly
          ``models/model-{:04d}``.
      * - ``h5_path``
        - Output pattern for ALF HDF5 training data, commonly
          ``h5store/data-{:04d}.h5``.
      * - ``gpus_per_node``
        - Number of GPUs on each ML or sampler node. The two share this value, and a
          GPU mask on the worker takes precedence over it.
      * - ``retraining``
        - ALF writes a new HDF5 batch and starts another ML training cycle once
          ``after`` new converged labels are held, for example ``{"after": 500}``.
          Failed and unconverged QM results do not count. See :ref:`batching-retraining`.

Data and property expectations
   The ML task reads ALF's HDF5 data. Dataset names in the ML configuration
   must match the names written by ``properties_list`` and ALF's HDF5 storage.
   Common keys are ``energy``, ``forces``, ``species``, and ``coordinates``.
   Periodic, electrostatic, or multipole training may also require keys such as
   ``cell``, ``charges``, ``dipole``, or ``quadrupole`` depending on the ML
   backend. See :doc:`units` for how QM results are converted before they reach
   the HDF5 training data.

Electrostatics
   With ``electrostatics_flag``, a HIPPYNN model predicts atomic charges and
   adds their screened Coulomb energy, summed over pairs within
   ``aca_params.r_coulomb_cut``. For periodic data (``cell_key`` set), the pairs
   include periodic images, as they do when HIPPYNN's ASE and LAMMPS interfaces
   run the model. The sum is in real space only, with no reciprocal-space
   (Ewald) part, so use ``screening_type: "Wolf"`` for periodic cells and keep
   ``r_coulomb_cut`` well below the shortest periodic repeat.

   ``screening_type: null`` adds the full Coulomb energy of each pair up to
   ``r_coulomb_cut`` and nothing beyond, so the energy jumps when a pair crosses that
   distance, and MD doesn't conserve energy there. Use it only for molecules and clusters
   that stay smaller than ``r_coulomb_cut``. With ``"Wolf"``, the energy goes to zero at
   the cutoff.

   ``charges_key``, ``dipole_key`` and ``quadrupole_key`` name the HDF5 datasets the charges are fitted to, in e,
   e·Å and e·Å². HIPPYNN computes both moments about the coordinate origin, so labels need the same origin. Store
   the quadrupole as ``(frames, 3, 3)`` or as those nine components in a row. The model fits its traceless part,
   the sum of ``q (r r - r²/3)`` over the atoms, so a tensor stored with its trace, the sum of ``q r r``, gives the
   same training. A tensor in the Buckingham convention is 3/2 as large; give it a multiplier of 2/3 in
   ``properties_list``, along with any change of units.

Waiting for shards
   Before training, the HIPPYNN tasks wait until every shard ALF has stored
   appears in ``h5_dir`` on the ML node. Those are the ``h5_path`` names
   numbered below ``current_h5_id``. On shared filesystems, another node can
   briefly see an out-of-date directory listing, and training would otherwise
   leave out the newest shard without an error. After 120 s, training stops with
   an error naming the missing shard. Other files in ``h5_dir``, such as seed
   shards, are still used. Deleting a stored shard therefore stops
   training rather than leaving it out.

Training inventory
   Once the shards are visible, the round fixes its list of ``.h5`` and ``.hdf5``
   files in ``h5_dir``, in name order. Every member, every retry and the
   ``training_shards`` entry of the ensemble's ``label_sources.json`` use that list,
   so a shard that appears during the round is left for the next one. Fine-tuning
   does the same.

.. _training-selection:

Selecting Training Data
-----------------------

To limit the work per epoch as labels accumulate, add ``training_selection`` to the
ML configuration. This example keeps up to 10,000 structures per ensemble member,
roughly in proportion to how often each composition occurs in its training split.

.. code-block:: json

   {
     "training_selection": {
       "method": "stratified",
       "group_by": "composition",
       "max_structures": 10000,
       "seed": 42
     }
   }

Ground- and excited-state HIPPYNN training and :doc:`fine_tuning` with HIPPYNN, MACE
or UMA support selection on one or several nodes. For fine-tuning, put the block
alongside ``fine_tune``. Omit ``training_selection`` to use the full training split.
NeuroChem does not support selection.

Each member reads the full set of shards, applies its filters and sets aside
validation and test frames before selection. The selector sees only the training
split. Holdouts can still differ between members and rounds. ALF keeps every
stored label, so the next round can use a frame skipped this time. Skipped
labels still count toward ``maximum_stored_labels``. Selection leaves the
:ref:`retraining trigger <batching-retraining>` and any MACE ``fine_tune.replay_file``
unchanged.

For excited-state HIPPYNN, use :ref:`gap-stratified-training` to adjust how
often selected frames appear in optimization batches by reference energy gap.

Choosing A Method And Limit
~~~~~~~~~~~~~~~~~~~~~~~~~~~

* ``"method": "random"`` draws frames without replacement.
* ``"method": "stratified"`` balances draws across groups of frames.
* ``"method": "fps"`` uses :ref:`training-fps` to cover a range of geometries.
* ``"method": "environments"`` prioritizes frames that add distinct
  :ref:`local environments <training-environments>`.
* For a rule of your own, set ``method`` to a Python function's import path.
  See :ref:`extending-training-selectors`.

Set one positive integer limit for a built-in method. ``max_structures`` caps the
number of frames per member. ``max_atoms`` caps the total number of atoms across
those frames. ALF skips whole frames that do not fit, so some of the atom budget
can go unused. Every built-in method keeps the full training split if it fits.

For ``stratified``, ALF shuffles the frames within each group. Two settings
control how it draws from the groups.

* ``group_by`` takes ``"composition"`` (default, the count of each element),
  ``"elements"`` (the set of elements present, regardless of their counts) or
  ``"shard"`` (the source HDF5 file).
* ``share`` sets the target number of frames per group, even with ``max_atoms``.
  ``"proportional"`` (default) draws in proportion to group size, so a small
  group may go unrepresented. ``"equal"`` draws from each group in turn until
  the group runs out of frames. The remaining groups divide the rest.

When mixture ratios vary, grouping by composition can put every frame in its
own group. Use ``"group_by": "elements"`` to keep different ratios of the same
elements together. For groups of 1,000, 6,000 and 8,000 frames, the following
settings select 1,000, 4,500 and 4,500 frames respectively.

.. code-block:: json

   {
     "training_selection": {
       "method": "stratified",
       "group_by": "elements",
       "share": "equal",
       "max_structures": 10000
     }
   }

Every subset must include every element in the training split. If a built-in
method misses an element, ALF reserves frames for the elements, rarest first.
FPS restarts from those frames. Other built-in methods fill the remaining
space in the original draw order. This can change the group shares or miss a
feasible combination. If ALF cannot fit all elements, increase the limit or
supply a custom selector. For a small HIPPYNN subset, also check
``controller_options.fraction_train_eval`` below.

ALF combines ``training_selection.seed`` (a nonnegative integer, default 0) with
the member's split seed. With selection enabled, ground-state HIPPYNN training
from scratch uses a repeatable split seed for each member. For methods that draw
randomly, change the selection seed to redraw from the same split for the same data.

Each member's ``training_selection.json`` records the settings, split seed,
eligible and selected frame counts, selected atom count, source file fingerprints
and selected HDF5 groups and rows. A member retry checks the settings and inputs
before reusing a saved selection. A new training round makes a new selection.

For HIPPYNN with :ref:`Hessian labels <qm-hessian-labels>`, each selected frame keeps its full
matrix or all of its products and probe directions. Reloading the checkpoint reconstructs those
targets for the training and held-out frames, including an external test set. An NTK training
manifest records only the frames that contributed to training.

.. _training-fps:

Farthest-Point Sampling
~~~~~~~~~~~~~~~~~~~~~~~

Use FPS when many training frames look alike and you want to retain distinct
geometries. ALF represents each training frame by a vector. Among frames that
fit the remaining budget, it picks the one farthest from its **nearest** selected
neighbor. This can favor outliers, so apply any quality filters before selection.

This ML configuration uses local environments to compare frames of different
sizes, including periodic cells. The atom budget counts all atoms in the subset.

.. code-block:: json

   {
     "training_selection": {
       "method": "fps",
       "max_atoms": 50000,
       "features": {"method": "radial", "cutoff": 5.0, "radial_bins": 12},
       "metric": "euclidean",
       "start": "centroid"
     }
   }

Choose a representation in ``features`` (required). Both built-ins use geometry
alone and need no extra packages.

* ``{"method": "radial"}`` works across compositions. For each atom, ALF sums
  contributions from neighbors by element and distance, including periodic
  images within ``cutoff`` (positive, default 5 Å). ALF measures distances in
  Cartesian coordinates, shifting atoms by whole cell vectors for periodic
  images. It ignores the cell for nonperiodic structures. It uses ``radial_bins``
  Gaussian functions (default 12, minimum 2) evenly spaced from zero through
  the cutoff, with a smooth cosine taper. ``pooling`` is fixed at
  ``"element_mean"``. ALF averages the vectors separately for centers of each
  element, using zeros for missing elements. For *S* elements in the training
  split, each vector has *S* × *S* × ``radial_bins`` entries. Averaging can
  hide a rare local environment. To compare individual atoms instead, see
  :ref:`training-environments`.
* ``{"method": "pair_distances"}`` requires nonperiodic structures of the same
  composition with at least two atoms. ALF sorts distances in Å within each
  element pair, so reordering atoms leaves the vector unchanged. Its length
  grows quadratically with the number of atoms.

``metric`` defaults to ``"euclidean"``. Choose ``"cosine"`` to compare directions
independently of vector length. Cosine distance requires nonzero vectors. For
example, a radial vector is zero if no atom has a neighbor within the cutoff.
For other representations or distances, see :ref:`extending-training-fps`.

.. warning::

   Radial vectors sum over neighbors, so they grow with density. With the
   Euclidean metric, FPS can favor dense cells and leave too few open ones.
   If densities vary, try ``"metric": "cosine"``, which ignores vector length.
   In any case, compare held-out errors with a ``"random"`` subset of the same
   size. When the frames are already diverse, random selection can train a
   better model.

``start`` defaults to ``"centroid"``. ALF chooses the frame that fits the budget
and lies closest to the arithmetic mean of all training vectors. With cosine
distance and a zero mean, ALF starts with the first eligible frame.
Set ``"start": "random"`` to draw the first frame using the selection seed and
split seed. Ties go to the first eligible frame in training order. Training
receives the selected frames in their original order.

For each new selection, ALF computes the *N* × *D* feature matrix in memory
for all *N* training frames with *D* features each. If all frames fit, ALF
skips the search. Otherwise it updates the nearest distances in batches.
Euclidean FPS skips rows that cannot be closer to the new frame and reads the
remaining vectors in blocks to limit temporary memory. For the built-in
metrics, the search cost scales as *N* × *K* × *D* for *K* selected frames.

.. _training-environments:

Covering Local Environments
~~~~~~~~~~~~~~~~~~~~~~~~~~~

Use ``"method": "environments"`` to capture local features such as a defect in a
large cell or an uncommon neighbor in a mixture. ALF describes each atom by a
vector and groups atoms of the same element whose vectors are close. Each group
represents one local environment.

ALF ranks frames one at a time. At each step, it picks the frame that adds
the most new environments, or the most per atom with ``max_atoms``. It breaks
ties at random. Once the list covers all environments, ALF appends the
remaining frames in random order. It then works down the list, skipping
frames that exceed the remaining budget. **The selected frames may cover
only some of the environments.**

.. code-block:: json

   {
     "training_selection": {
       "method": "environments",
       "max_structures": 10000,
       "features": {"method": "radial", "cutoff": 5.0, "radial_bins": 12},
       "tolerance": 0.4
     }
   }

* ``features`` (required) takes ``{"method": "radial"}``, with the ``cutoff`` and
  ``radial_bins`` of :ref:`training-fps` but no ``pooling``, or
  :ref:`a function of your own <extending-training-environments>`. The radial vector
  summarizes neighbor distances by element and contains no angles. A ``cutoff`` just
  beyond the bonded neighbors emphasizes local bonding. A larger cutoff also
  captures differences in conformation and packing.
* ``tolerance`` (positive, required) is the largest Euclidean distance from an atom's
  vector to the center of its group, in the units of the vector. Radial vectors have no
  units.
* By default, ALF ranks all training frames together. Set ``group_by`` to rank
  frames separately within each group. With ``group_by`` set, ``share`` works
  as for ``stratified``.

Two vectors in the same group can be up to **twice** the tolerance apart
because both are within the tolerance of the same center. For example, adding
one neighbor at half the cutoff changes a radial vector by about 0.67 with
the default 12 bins. At a tolerance of 0.4, both vectors can share a group
if its center lies near their midpoint. A tolerance of 0.3 guarantees
separate groups. Smaller tolerances can also separate thermal fluctuations
and increase the number of frames needed for full coverage.

The examples here use 0.4. Dense cells with many elements can need a
tolerance above 1, so choose it with your own data. The number of
environments can grow with every round of labels, so a tolerance that works
early in a run can exceed the limit of 50,000 environments later.

.. warning::

   Radial vectors grow with density, so dense cells tend to hold more distinct
   environments and rank first. If densities vary, the subset can hold too few
   open cells. Compare held-out errors with a ``"random"`` subset of the same
   size before relying on this method.

Check ``environments`` in the member's ``training_selection.json``. ALF reports
how many environments it found (``found``) and kept (``selected``). If
``selected`` is smaller, increase the budget for more coverage or increase
``tolerance`` to group more atoms together. ``element_sets`` gives the same
counts for each set of elements. ``found_only_here`` counts environments unique
to that set. ALF skips this report when all frames fit.

For mixtures, this block gives each set of elements an equal share of the
frame budget and prioritizes new environments within each set.

.. code-block:: json

   {
     "training_selection": {
       "method": "environments",
       "group_by": "elements",
       "share": "equal",
       "max_structures": 10000,
       "features": {"method": "radial"},
       "tolerance": 0.4
     }
   }

Each member computes descriptors in one CPU process. The cost of comparing
vectors grows with the number of atoms times the number of environments.
ALF processes atoms in blocks and retains one vector per environment.
It screens centers in single precision. For close matches or when any score
overflows, it subtracts the vectors directly in double precision. This keeps
large values in custom features from hiding a nearer center. If ALF finds
more than 50,000 environments, it stops with an error. Increase
``tolerance`` to reduce the number of groups. If all frames fit the limit,
ALF checks the descriptor on the first frame only.

HIPPYNN Interface
-----------------

Use the HIPPYNN interface when the workflow should train HIPPYNN model
ensembles during the ALF loop. A typical master configuration uses:

.. code-block:: json

   {
     "ML_task": "alframework.ml_interfaces.hippynn.train_HIPPYNN_ensemble_task",
     "ML_config_path": "hippynn_config.json"
   }

``train_HIPPYNN_ensemble_task`` trains each ground-state member in its own new process,
one member at a time on each visible GPU (one at a time in all on CPU). A member whose
process raises an error or dies is reported failed, and ALF doesn't promote an ensemble
with a failed member. So is a member whose trained parameters aren't all finite: HIPPYNN
keeps a first epoch whose loss is NaN as the best one and still reports training complete. A ``device_string`` listing GPUs numbers them within the devices the
scheduler made visible to the worker; ALF doesn't change those masks. The task's
``h5_test_dir`` reaches every member, and an ``h5_test_dir`` in ``ML_config`` that differs
from it is an error, as is an ``h5_test_dir`` that doesn't exist when ALF starts. The test set must hold
data training never reads: ALF refuses, at startup and
again before training, an ``h5_test_dir`` that is, contains or lies inside ``h5_dir``, or that holds
a link to a training shard or a training frame, one with a training frame's ``_id`` and coordinates,
as a copied shard does. Comparing frames reads every shard's ``_id`` column, so its cost grows with
the number of frames. A structure built from a test shard and labeled again gets a new ``_id``,
so don't list test shards among a builder's ``sources``. ``remove_existing=True`` isn't supported for ensemble training: give
each training a new model directory.

The sampler usually loads the trained ensemble with:

.. code-block:: json

   {
     "ase_calculator": "alframework.ml_interfaces.hippynn.HIPNN_ASE_load_ensemble",
     "MLMD_calculator_options": {"well_params": null}
   }

Important HIPPYNN configuration fields include:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Field
     - Meaning
   * - ``n_models``
     - Number of HIPPYNN models in the ensemble.
   * - ``hipnn_order``
     - The network: ``"scalar"`` (HIP-NN, the default), ``"vector"`` (HIP-NN-TS), ``"quadradic"``
       (HIP-NN-TS with second-order tensors), or ``"hiphop"`` (HIP-HOP-NN, which also takes ``l_max``,
       ``n_max`` and ``group_norm`` in ``network_params``; HIPPYNN marks it beta).
   * - ``energy_key``, ``force_key``, ``coordinates_key``, ``species_key``
     - HDF5 dataset names used for training.
   * - ``network_params``
     - HIPPYNN architecture settings, including ``possible_species``, feature
       counts, distance cutoffs, layer counts, sensitivity type, and residual
       options.
   * - ``cell_key``
     - HDF5 cell key for periodic training. Use ``null`` for nonperiodic data. With ``null``, training stops if a
       frame is periodic, since the model would fit its labels to an isolated cluster of the same atoms. ALF's shards
       mark a periodic frame by its ``cell``; a ``pbc`` dataset, where a shard has one, decides instead.
   * - ``stress_key``
     - The HDF5 dataset holding stress in eV/Å³ (see :ref:`qm-stress-labels`). The default,
       ``null``, disables the stress loss. To train on stress, set ``cell_key`` and supply stress
       for every frame in a fully periodic cell. ALF checks at startup that
       ``properties_list`` stores the stress under this name. The model predicts the stress as the strain
       derivative of its energy divided by the cell volume. Forces are the negative energy gradient
       with respect to atomic positions. Every cell must be
       right-handed (positive determinant) and periodic in all three directions, which ALF checks when it
       reads the shards, naming the shard, group and frame of a stress whose ``pbc`` says otherwise. A member
       trained on stress loads in every ALF loader, and HIPPYNN's ASE calculator reports its stress. The excited-state
       trainer takes only nonperiodic data, and refuses ``stress_key``.
   * - ``stress_mae_loss_weight``, ``stress_rmse_loss_weight``
     - Weights of the stress's mean absolute and root-mean-square errors in the loss, which are in eV/Å³.
       The default for both, ``100``, matches the per-atom energy weights, so a stress error of 1 GPa
       (about 0.0062 eV/Å³) costs as much as a per-atom energy error of 6.2 meV. Used only with
       ``stress_key``.
   * - ``first_is_interacting``
     - The energy head always has a per-species reference energy, in eV, fitted by linear regression on
       the training split and then frozen, so the network learns only what the references leave and
       every loader predicts total energies. HIPPYNN shrinks the interacting layers' readouts at
       initialization; ``true`` keeps them at their initial scale. The default is ``false``. A member
       that an older ALF trained with ``true`` predicts energies without its references; loading one
       warns, and retraining fixes it.
   * - ``*_loss_weight``
     - Relative weights for energy, force, regularization, and optional
       physics terms.
   * - ``valid_size``, ``test_size``
     - Fractions of all the frames left after cleaning, held out for validation and testing;
       training gets the rest, so ``0.1`` and ``0.1`` train on 80%. Each count is rounded to the
       nearest frame, halves up, with at least one. With ``h5_test_dir``, ``test_size`` is unused.
       If an element is only in held-out frames, one of them moves to training, since a model has no
       atomic energy for an element it wasn't trained on.
   * - ``learning_rate``
     - Initial optimizer learning rate.
   * - ``scheduler_options``
     - Learning-rate scheduler settings such as maximum batch size, patience,
       and decay factor.
   * - ``controller_options``
     - Training loop settings such as batch size, evaluation batch size,
       maximum epochs, and termination patience. ``fraction_train_eval``, by default
       0.1, is the share of the training split scored each epoch. Training on one GPU
       or the CPU stops with an error when that share is no frames, as it is for fewer
       than 10 training frames at the default; label more frames, or raise it.
   * - ``device_string``
     - Where members train. ``from_multiprocessing``, as in the examples, spreads them
       over the visible GPUs. A comma-separated list of GPU numbers uses those GPUs,
       counted within any mask the scheduler set, which ALF doesn't change. ``cpu``
       trains on the CPU. Multi-node training accepts only ``from_multiprocessing``,
       ``cuda``, or ``cpu``; see :ref:`ml-multinode-training`.
   * - ``gpus_per_member``
     - Optional, for the multi-node training tasks. How many GPUs each ensemble member
       trains on. The default is ``1``. See :ref:`ml-multigpu-members`.
   * - ``member_nodes``, ``member_launcher``
     - Optional. Train each member on ``member_nodes`` nodes, sharing ``gpus_per_member``
       evenly. ``member_launcher`` is the command, as a list of words, that starts one
       process on each of them. See :ref:`ml-multigpu-members`.
   * - ``remove_high_energy_*``, ``remove_high_forces_*``
     - Optional filters that leave structures with outlying energies (eV) or forces (eV/Å) out of the
       split, in either direction. ``_cut`` is the largest distance from the reference, and ``_std``
       the largest number of standard deviations; the cut comes first. A force component is compared
       with the mean of them all. An energy is compared with what the structure's elements give, from
       a fit of one energy per element, so structures of different sizes and compositions share one
       limit. For a single composition that is the mean energy.
   * - ``build_lammps_pickle``
     - Optional. ``true`` saves each member as ``lammps_model.pt`` in its directory, for your own LAMMPS inputs:
       ``pair_style mliap unified lammps_model.pt 0`` with ``units metal`` and
       ``pair_coeff * *`` followed by the element of each atom type. LAMMPS's Python ML-IAP package must be installed
       where the members train. In a periodic cell or on several MPI ranks, a model with more than one interaction
       layer needs ``1`` instead of ``0``, a ``comm_modify cutoff`` of the number of layers times ``dist_hard_max``
       plus the neighbor skin, and a HIPPYNN that includes
       `pull request 216 <https://github.com/lanl/hippynn/pull/216>`__: with earlier ones, such as the revision the
       ``full`` extra installs, some LAMMPS versions leave part of its forces out. ALF's own LAMMPS sampler doesn't
       need the file and applies those forces itself; see :doc:`samplers_lammps`.
   * - ``record_ntk_training_split``
     - Optional. ``true`` records each member's training rows, so that an NTK basis
       can be prepared after training; see :ref:`prepared-ground-state-hippynn-force-ntk`.
   * - ``hvp_key`` and ``hvp_probe_key``, or ``hessian_key``
     - Optional ground-state targets. See :ref:`hippynn-hessian-training`.

.. _hippynn-hessian-training:

Training HIPPYNN On Hessians
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For ground-state training, set ``force_key`` and choose one form of
:ref:`Hessian labels <qm-hessian-labels>`. Use the HIPPYNN revision installed
by ALF's ``full`` extra. See :ref:`water-hessian-training` for a worked example.

Both forms train on Hessian-vector products (HVPs). HIPPYNN predicts H·v as
the negative directional derivative of the forces along v. With full matrices,
ALF computes the target products during training. With projected labels, it
reads the products and directions from the training shards.

.. list-table::
   :header-rows: 1
   :widths: 20 36 44

   * - Stored form
     - ML settings
     - Directions used for training
   * - Projected
     - Set ``hvp_key`` to the dataset for ``hvp`` and ``hvp_probe_key`` to the dataset for ``hvp_probes``.
     - Reuse every stored direction. Keep the same probe count across all shards, including any external test set.
   * - Full
     - Set ``hessian_key`` to the dataset for ``hessian``.
     - Draw ``hessian_random_probes`` new directions per frame at each evaluation (default 1).

ALF draws Gaussian directions with unit variance per component. With a full
matrix, using more directions reduces the variation in validation loss from
redrawing probes. Each direction costs another derivative calculation and
increases training memory use. The :ref:`sampler's probe settings
<hessian-probe-settings>` are independent of the training count.

**Loss weights.** For each direction, ALF computes the mean absolute error
(``HVPMAE``) and root mean squared error (``HVPRMSE``) over the product
components of real atoms. It averages each metric over directions. Both
metrics use eV/Å². A direction with zero error contributes zero gradient.

- ``hvp_mae_loss_weight`` weights ``HVPMAE`` (default 0.1).
- ``hvp_rmse_loss_weight`` weights ``HVPRMSE`` (default 0.1).

Both weights must be nonnegative and at least one must be positive. A zero weight excludes a term
from the loss while keeping its metric in the validation report. The weighted errors contribute to
``Loss-Error``, which selects the checkpoint.
See :ref:`hippynn-hessian-fine-tuning` for how a checkpoint carries these weights into fine-tuning.

**Data checks.** Use the HDF5 dataset names from ``properties_list``. Matrices and products are in eV/Å².
Probes are dimensionless and each direction must be nonzero. For projected labels, reserve the names
ALF creates by appending ``_0``, ``_1`` and so on to each product and probe dataset name.

ALF checks shapes and numeric types at startup. Training and fine-tuning convert real derivative labels
and probes to float32 and check that the converted values are finite. For imported training or test shards
without the ``alf_label_properties`` attribute, the configured dataset keys identify which axes to pad
when frames have different atom counts. ALF pads both atom axes of a full Hessian and the single atom
axis of each product and probe.

Loading HIPPYNN Models For Sampling
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``HIPNN_ASE_load_ensemble(model_dir, device="cuda:0")`` loads each
``model-*`` subdirectory under the current model directory and returns a list
of ASE calculators. The generic MLMD sampler wraps that list with
``MLMD_calculator`` to compute mean predictions and ensemble uncertainties.

For the ``torchsim`` and ``alchemi`` dynamics engines, set ``batched_calculator`` in
the sampler config instead:

.. code-block:: json

   {
     "batched_calculator": "alframework.ml_interfaces.hippynn.load_hippynn_batched_ensemble"
   }

``load_hippynn_batched_ensemble(model_directory, device="cuda:0", energy_key=None,
force_key="forces")`` evaluates each ensemble member on a whole batch of structures
at once. It needs two or more ``model-*`` members for a run that chooses frames by their spread, and one is
enough for a run that uses only the model's own uncertainty (see :ref:`acquisition-own-uncertainty`). A
checkpoint trained with a cell requires fully periodic systems.

For the standard force calculation, ALF takes the negative energy gradient with respect to the input
positions. Sampling saves memory by skipping the graph needed to differentiate the forces themselves.
ALF preserves custom force outputs and gradient modules with forward hooks or forward pre-hooks.

The sampler accepts the following ``batched_calculator_options``.

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Option
     - Meaning
   * - ``energy_key``, ``force_key``
     - The energy key defaults to each member's training key. The force key defaults to ``"forces"``.
       If that output is absent, ALF differentiates the energy with respect to positions.
   * - ``hessian_probes``, ``hessian_probe_seed``, ``hessian_probe_method``
     - A positive probe count enables :ref:`ensemble curvature <ensemble-curvature>` at acquisition checks.
       The count and seed default to ``0``. The method defaults to ``"orthogonal"`` and also accepts
       ``"gaussian"``. Leave the method and seed at their defaults when scoring is off.
       Scoring requires at least two members, energy-derived forces and ``compile_networks`` set to ``false``.
   * - ``hippynn_kernel``
     - HIPPYNN's custom kernels, for the whole process. The default, ``"auto"``, is HIPPYNN's own
       choice of the fastest one installed. On AMD GPUs that is Triton, which also needs far less
       memory for large batches than ``"pytorch"``. Set ``"sparse"`` to use PyTorch with sparse
       message passing for ``envsum``, ``sensesum`` and ``featsum``.
   * - ``pair_skin``
     - Fully periodic systems only. All members share one neighbor list, which is kept until an atom
       has moved more than half of this distance (Angstrom, default ``1.0``) or the batch's atoms or
       cells change. ``0`` rebuilds it at every evaluation. A larger skin rebuilds less often but
       finds more pairs each time. ALF selects pairs once per evaluation for each distinct cutoff.
       Each worker should use its own evaluator so concurrent calls cannot replace each other's neighbor lists.
   * - ``neighbor_backend``
     - Fully periodic systems only. How that list is built, by one of ALF's batched neighbor searches; every
       one finds the same pairs. On the GPU, the sampler's distance screen reuses the list when it covers
       the batch. Otherwise it requests a fresh batched search with ``"auto"``. ASE checks any system whose
       minimum distance remains unknown. On the CPU, the screen uses ASE for each system by default.

       - ``"auto"`` (default): ``"alchemiops"`` when installed, else ``"torch_linked_cell"``; without TorchSim, ASE.
         PyTorch builds for AMD GPUs use ``"torch_linked_cell"`` even when ALCHEMI is installed.
       - ``"torch_linked_cell"`` or ``"torch_n2"`` (all pairs within each system): TorchSim's, on the GPU,
         on NVIDIA and AMD alike.
       - ``"alchemiops"``: ALCHEMI's cell list, on NVIDIA GPUs. PyTorch builds for AMD GPUs refuse it.
       - ``"ase"`` or ``"vesin"``: one system at a time on the CPU. Vesin is usually faster; install it
         with the ``vesin`` extra (:doc:`../getting_started/installation`).

       For a batch of systems on the GPU, a search on the device is much faster than ASE, which checks one
       system at a time on the CPU. ``"auto"`` never uses Vesin, whose thread pool can hang a forked process at
       exit on systems that add exit hooks to every process.
   * - ``compile_networks``
     - ``true`` compiles each member's HIP-NN network with ``torch.compile`` (default ``false``).
       The first evaluation on a worker pays the compilation cost. The worker reuses the loaded ensemble
       while the model, device and loader options stay the same. Large batches and long trajectories
       are most likely to benefit. Floating-point rounding can change energies and forces slightly.
       Leave it off for unsupported networks or PyTorch installations.
   * - ``warn_low_distances``
     - ``null`` (default) follows HIPPYNN's ``WARN_LOW_DISTANCES`` setting, including during compilation.
       ``true`` enables and ``false`` disables warnings from this evaluator's standard Gaussian and inverse
       sensitivity layers. The warning checks whether a distance falls below the learned sensitivity
       range. Checking it can make the CPU wait for the GPU in each layer. The sampler independently
       checks ``distcut`` at the configured ``Ncheck`` interval. That cutoff can miss distances that would
       trigger a sensitivity warning.

Both options belong to the batched ground-state HIPPYNN loader. For example, to compile the networks
and retain HIPPYNN's warning preference, use

.. code-block:: json

   {
     "batched_calculator": "alframework.ml_interfaces.hippynn.load_hippynn_batched_ensemble",
     "batched_calculator_options": {"compile_networks": true, "warn_low_distances": null}
   }

HIPPYNN keeps its kernel functions in the process. ALF temporarily wraps selected functions during
compiled evaluation and restores them on exit, including on errors. ALF serializes these calls with
other packed HIPPYNN evaluations and NTK kernel changes in the same process. Use separate worker
processes for parallel evaluations or for independent HIPPYNN calls outside ALF.

See :ref:`samplers-multi-trajectory`.

Ensemble Size
-------------

To spread an ensemble over several nodes, or to train a member on several GPUs, see
:ref:`ml-multinode-training`.

More members cost more than training time:

- More nodes make training faster, but not sampling. Every sampler task loads and evaluates every
  member, so MLMD with 40 members takes about 5 times as long per step as with 8.
- Every member reads all of the training data, so the load on shared storage grows with both the
  ensemble and the dataset.
- All members stay on the GPU during sampling, so check GPU memory before using a large ensemble.
- Uncertainty cutoffs may need adjusting. ALF uses the population standard deviation, which reads low
  for a small ensemble. For the same underlying spread, ``Es`` and ``Fs`` are on average about 23%
  higher with 40 members than with 4, and about 9% higher than with 8. Root-mean-square values such as
  ``Fsrms`` are about 14% and 6% higher. Cutoffs chosen for a smaller ensemble trigger earlier with a
  larger one.

Adding New ML Architectures
---------------------------

:ref:`extending-models` describes what a trainer and a model loader provide, with a
template for each.

ML Interface API Links
----------------------

You can link from this guide directly to API pages:

* :doc:`ML interfaces package API <../api_documentation/alframework.ml_interfaces>`
* :doc:`Training selection module <../api_documentation/alframework.ml_interfaces.training_selection>`
* :doc:`Structure features <../api_documentation/alframework.tools.structure_features>`
* :doc:`Farthest-point sampling <../api_documentation/alframework.tools.farthest_point>`
* :doc:`HIPPYNN interface module <../api_documentation/alframework.ml_interfaces.hippynn.interface>`
* :doc:`NeuroChem interface module <../api_documentation/alframework.ml_interfaces.neurochem_interface>`
* :doc:`Fine-tuning module <../api_documentation/alframework.ml_interfaces.fine_tuning>`, with its
  :doc:`HIPPYNN <../api_documentation/alframework.ml_interfaces.fine_tuning.hippynn>`,
  :doc:`MACE <../api_documentation/alframework.ml_interfaces.fine_tuning.mace>`, and
  :doc:`UMA <../api_documentation/alframework.ml_interfaces.fine_tuning.uma>` adapters
* :doc:`TorchSim ensemble module <../api_documentation/alframework.ml_interfaces.torchsim_ensemble>`
* :doc:`Ensemble inference module <../api_documentation/alframework.ml_interfaces.ensemble_inference>`
* :doc:`Uncertainty sources guide <uncertainty_sources>`
* :doc:`MLMD sampler guide <samplers>`
* :doc:`Parsl execution guide <parsl>`

Related Examples
----------------

- HIPPYNN trained from scratch: :doc:`../examples/simple_water`, :doc:`../examples/periodic_water`,
  :doc:`../examples/molten_salt`, and :doc:`../examples/reactive_sampling`.
- HIPPYNN for several electronic states: :doc:`../examples/acac_excited_pyseqm` and
  :doc:`../examples/cpp_excited_gpu4pyscf`.
- Fine-tuning: :doc:`../examples/fine_tuning` (HIPPYNN), :doc:`../examples/mace_fine_tuning`, and
  :doc:`../examples/uma_fine_tuning`.
- NeuroChem/ANI: :doc:`../examples/uo2`.

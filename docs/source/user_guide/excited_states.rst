Excited States
==============

ALF can run active learning over several electronic states of a molecule: it
labels every state with QM, trains one HIPPYNN ensemble with a head per state, and
runs dynamics on a chosen state.

Excited-state workflows use nonperiodic molecules. By default, all training
structures must have the same atomic numbers in the same order. Enable
``mixed_molecules`` to train on several molecular compositions, including
different atom counts. The stages fit together like this:

.. list-table::
   :header-rows: 1
   :widths: 22 78

   * - Stage
     - Task
   * - Initial geometries
     - Any builder. ``alframework.builders.external_geometry_builder.external_geometry_builder_task``
       imports existing geometries without their old labels; see :doc:`builders`.
   * - QM labels
     - ``alframework.qm_interfaces.pyscf.gpu4pyscf.gpu4pyscf_excited_state_task``,
       ``alframework.qm_interfaces.pyseqm_interface.pyseqm_excited_state_task``, or
       ``alframework.qm_interfaces.pyseqm_interface.pyseqm_excited_state_batch_task``
   * - Training
     - ``alframework.ml_interfaces.hippynn.train_excited_state_HIPPYNN_ensemble_task``,
       or ``train_excited_state_HIPPYNN_ensemble_multinode_task`` to train across several
       nodes; see :ref:`ml-multinode-training`.
   * - Sampling
     - ``alframework.samplers.batched_mlmd.mlmd_trajectories_task``

The snippets below are fragments. For complete runs, see
:doc:`../examples/acac_excited_pyseqm`, which uses PySEQM, and
:doc:`../examples/cpp_excited_gpu4pyscf`, which uses GPU4PySCF with an optional
solvent. The `SMILES-panel example <https://github.com/lanl/ALF/tree/development/examples/molecular_excited_states>`__
uses the mixed-molecule training mode.

Property Names
--------------

``properties_list`` in the master config declares the states, using these names:

.. code-block:: json

   {
     "properties_list": {
       "E0": ["E0", "system", 1.0],
       "E1": ["E1", "system", 1.0],
       "F0": ["F0", "atomic", 1.0],
       "F1": ["F1", "atomic", 1.0],
       "dE01": ["dE01", "system", 1.0]
     }
   }

.. list-table::
   :header-rows: 1
   :widths: 18 18 64

   * - Key
     - Scope
     - Meaning
   * - ``E0``, ``E1``, ...
     - ``system``
     - Total energy of each state. Numbering must start at 0 with no gaps, and all
       states must use the same conversion factor.
   * - ``F0``, ``F1``, ...
     - ``atomic``
     - Forces on each state. QM labeling, training, and sampling all need one for
       every state.
   * - ``dE01``, ``dE12``, ...
     - ``system``
     - Optional energy gap from the lower state to the upper state. Use the form
       ``dE0_10`` only when a state number has two digits; ``dE1_2`` is refused at
       startup, since ALF computes it as ``dE12``. Gaps must use the same
       conversion factor as the state energies.
   * - ``nacr``
     - ``pair_atomic``
     - Optional nonadiabatic coupling vectors, from GPU4PySCF only. They are stored
       but not used in training.
   * - ``transition_dipoles``, ``oscillator_strengths``, ``absolute_state_energies``
     - ``system``
     - Optional optical outputs, from GPU4PySCF only. Dipoles are in atomic units, and
       absolute energies are in eV with no offset removed. They are stored but not
       used in training.
   * - ``vertical_excitation_energies``, ``vertical_transition_dipoles``,
       ``vertical_oscillator_strengths``
     - ``system``
     - Optional vertical spectrum, from GPU4PySCF only; see
       :ref:`excited-states-solvent`. The energies must use the same conversion factor
       as the state energies. They are stored but not used in training.

Both labelers report eV and eV/Angstrom, so the conversion factors above are
``1.0``. See :doc:`units` for how those factors work.

The key names the state, and the first element is the name of the shard's dataset. They are
usually the same, but needn't be; see :ref:`configuration-property-names`.

Labeling With GPU4PySCF
-----------------------

``pyscf_task`` also labels singlet excited states with TDA, on the CPU with PySCF or on a GPU, for
molecules; see :ref:`qm-interfaces-pyscf`. It gives state energies, forces, and gaps. The task below adds
nonadiabatic couplings, optical properties, and implicit solvent, on the GPU.

With either backend, the TDA solver can miss an excited state of an exactly symmetric structure, such as an
optimized molecule, and still report that it converged. The states above it are then labeled one too low. Displace
such structures slightly, by a few thousandths of an angstrom, before labeling them. Frames sampled from dynamics
are already displaced.

``gpu4pyscf_excited_state_task`` runs singlet TDDFT within the Tamm-Dancoff
approximation (TDA) for one molecule per task, on a GPU. It needs a CuPy build
matching the worker's CUDA runtime, and each QM worker must see exactly one GPU, as
its local device 0; see :ref:`parsl-gpu4pyscf-workers`. To pack several molecules into
a job, use ``"mode": "sequential"``; see :doc:`batching`.

The number of states in ``properties_list`` must equal ``nroots + 1``.

``nroots: 0`` is a ground-state DFT calculation: the SCF energy and its gradient, with no TDA. It
labels only ``E0`` and ``F0``, and refuses gaps, couplings, and optical properties. To train a
ground-state model or fine-tune on these labels, store them under the names those readers use:

.. code-block:: json

   {
     "properties_list": {
       "E0": ["energy", "system", 1.0],
       "F0": ["forces", "atomic", 1.0]
     }
   }

.. list-table::
   :header-rows: 1
   :widths: 30 20 50

   * - Field
     - Default
     - Meaning
   * - ``xc``, ``basis``
     - ``cam-b3lyp``, ``6-31g*``
     - Functional and basis set.
   * - ``ecp``
     - ``null``
     - Effective core potential, passed to PySCF: a name, or a dictionary from element symbols to names. A basis
       set's name doesn't add the potential it was made for.
   * - ``charge``, ``multiplicity``
     - ``0``, ``1``
     - Each field uses ALF metadata first, then ASE ``atoms.info``, then the QM setting.
       Only even-electron singlets are supported, including when ``nroots`` is zero.
       See :ref:`charge and spin <pyscf-electronic-state>`.
   * - ``nroots``
     - ``5``
     - Number of excited states. ``0`` gives a ground-state calculation.
   * - ``density_fit``, ``auxbasis``
     - ``true``, ``null``
     - Density fitting and its auxiliary basis.
   * - ``grids_level``
     - ``3``
     - DFT integration grid level.
   * - ``ground_state_grid_response``
     - ``false``
     - Include the integration grid's response in the S0 forces only, on CPU and GPU.
       Excited-state forces never include it, so with ``true`` S0 and the excited
       states use slightly different conventions. Leave it off to match datasets made
       without it. Recorded in each label's metadata.
   * - ``scf_conv_tol``, ``scf_max_cycle``
     - ``1e-10``, ``100``
     - SCF convergence.
   * - ``tda_conv_tol``, ``tda_max_cycle``, ``tda_lindep``
     - ``1e-8``, ``200``, ``1e-20``
     - TDA convergence. ``tda_lindep`` is the squared norm below which the solver
       drops a trial vector. ``pyscf_task`` on the CPU defaults to ``1e-14``, which
       PySCF's solver needs to converge reliably.
   * - ``cphf_conv_tol``
     - ``1e-8``
     - Convergence of the coupled-perturbed equations for gradients.
   * - ``num_threads``, ``max_memory_mb``
     - ``8``, ``null``
     - CPU threads and memory limit.
   * - ``energy_offset_eV``
     - ``0.0``
     - Value subtracted from every state energy.
   * - ``compute_nacr``
     - ``false``
     - Also compute excited-excited coupling vectors. Requires ``nroots`` of at
       least 2 and a ``nacr`` entry in ``properties_list``. ALF records the state
       pair order in an HDF5 dataset named ``nac_pairs``.
   * - ``solvent``
     - ``null``
     - Optional implicit solvent; see :ref:`excited-states-solvent`.

Large molecules need a lot of GPU memory, and native cuTENSOR to stay within it; see
:doc:`../getting_started/installation`. Memory grows with the number of atoms, the basis,
and the number of states, and couplings add more. Before a production run, label the
largest geometry with ``--test_qm`` and watch its peak GPU memory;
:doc:`../examples/cpp_excited_gpu4pyscf` shows how to size a run.

.. _excited-states-solvent:

Implicit Solvent
^^^^^^^^^^^^^^^^

``solvent`` adds a C-PCM solvent to GPU4PySCF labels. Setting ``{"enabled": true}``
alone gives dichloromethane:

.. code-block:: json

   {
     "solvent": {
       "enabled": true,
       "name": "dichloromethane",
       "static_dielectric": 9.02,
       "optical_dielectric": 2.03
     }
   }

.. list-table::
   :header-rows: 1
   :widths: 36 20 44

   * - Field
     - Default
     - Meaning
   * - ``enabled``
     - ``true``
     - ``false`` runs in the gas phase. ALF rejects an empty ``solvent`` block, so a
       mistake can't silently label in vacuum.
   * - ``name``
     - ``dichloromethane``
     - Descriptive label, recorded in each molecule's metadata. It doesn't set any
       physical values, so also set the dielectrics for another solvent.
   * - ``static_dielectric``, ``optical_dielectric``
     - ``9.02``, ``2.03``
     - Must satisfy ``static_dielectric >= optical_dielectric >= 1``.
   * - ``method``, ``surface_discretization_method``
     - ``C-PCM``, ``SWIG``
     - The only supported values.
   * - ``lebedev_order``
     - ``29``
     - Cavity surface grid. Must be an order that PySCF supports.
   * - ``vdw_scale``, ``pcm_conv_tol``
     - ``1.2``, ``1e-7``
     - Cavity radius scale and PCM tolerance.

Two kinds of results come from a solvent calculation:

* **State energies, forces, couplings, and the ordinary optical properties** use
  equilibrium linear-response PCM. These are linear-response energies, not
  state-specific PCM energies. Each coupling pair is solved separately.
* **The ``vertical_*`` properties** come from a separate nonequilibrium TDA solve using
  the optical dielectric. Their roots are ordered on their own, so a vertical root
  isn't guaranteed to be the same state as the equilibrium root with that number.
  ``energy_offset_eV`` doesn't apply to excitation energies.

ALF computes the extra solve only if ``properties_list`` asks for a ``vertical_*``
property. In the gas phase, these properties come from the same TDA solve as the
state energies. Solvent calculations take longer than gas-phase ones.

Labeling With PySEQM
--------------------

The PySEQM tasks run AM1 with configuration interaction singles (CIS). They support
neutral, closed-shell molecules only.

* ``pyseqm_excited_state_batch_task`` solves several molecules in one call. Use it
  with ``"mode": "native"``; see :doc:`batching`.
* ``pyseqm_excited_state_task`` labels one molecule per task.

.. code-block:: json

   {
     "method": "AM1",
     "device": "cuda",
     "cis_tol": 1e-8,
     "batching": {"mode": "native", "batch_size": 64}
   }

.. list-table::
   :header-rows: 1
   :widths: 30 20 50

   * - Field
     - Default
     - Meaning
   * - ``method``
     - ``AM1``
     - Must be ``AM1``.
   * - ``device``
     - ``cpu``
     - Torch device. For GPU labeling, place ``alf_QM_executor`` on GPU nodes.
   * - ``cis_tol``, ``scf_eps``
     - ``1e-8``, ``1e-10``
     - CIS and SCF tolerances. The SCF tolerance used is at most a tenth of
       ``cis_tol``.
   * - ``timeout_seconds``
     - ``300``
     - Time limit for one PySEQM solve.
   * - ``num_threads``
     - ``1``
     - CPU threads.
   * - ``energy_offset_eV``
     - ``0.0``
     - Value subtracted from every state energy.

PySEQM only accepts ``E#``, ``F#``, and ``dE#`` properties. With only ``E0`` and ``F0``,
it runs a ground-state AM1 calculation instead of CIS. Within a batch, ALF only solves molecules with the same atoms together,
so a mixed batch runs as several smaller solves. If a batch solve fails, ALF retries
each member alone, and only converged members are stored.

Training
--------

Point the master config at the excited-state trainer. It reads the states from
``properties_list``:

.. code-block:: json

   {
     "ML_task": "alframework.ml_interfaces.hippynn.train_excited_state_HIPPYNN_ensemble_task",
     "ML_config_path": "hippynn_config.json"
   }

Its ML config follows the ground-state options in :doc:`ml_interfaces`, with these
differences:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Field
     - Meaning
   * - ``cell_key``
     - Must be ``null``, since training is nonperiodic.
   * - ``train_forces``, ``export_force_gradients``
     - Must be ``true`` (the default), so that sampling can use forces from every
       state.
   * - ``network_choice``
     - ``0`` for HipNN or ``1`` for HipHopNN (the default).
   * - ``energy_weight``, ``force_weight``, ``l2_weight``
     - Loss weights.
   * - ``gap_targets``
     - Optional gap training, such as ``{"enabled": true, "weight": 1.0, "pairs":
       [[0, 1]]}``. Each gap needs a ``dE##`` property, and gaps are derived from
       the state heads rather than trained as separate heads.
   * - ``gap_filter``
     - Optional. :ref:`Filter frames by reference gap <gap-filter>` before dividing
       them into training, validation and test sets.
   * - ``split``
     - Defaults to ``{"method": "random"}``. To balance the three sets by energy gap,
       use ``{"method": "gap_stratified", "bins": 20, "pairs": [[0, 1]]}``.
       ALF ranks the remaining frames by their smallest absolute gap over ``pairs``
       (all adjacent pairs by default). It distributes validation and test frames
       across bins of nearly equal size (default 20 bins). ALF computes gaps from
       stored energies before rounding to model precision, so small gaps between
       large energies can still affect the ranking.
   * - ``minibatch_sampling``
     - Optional. Use :ref:`gap-stratified-training` to control how often each
       range of reference gaps appears in optimization batches. Omit this
       setting to keep the usual shuffle.
   * - ``optimizer``
     - Must be ``AdamW``.
   * - ``batch_size``, ``eval_batch_size``, ``max_epochs``, ``termination_patience``,
       ``fraction_train_eval``
     - Training loop settings. Values in ``controller_options`` take precedence
       over the same settings at the top level.
   * - ``exports``
     - Optional plot output, such as ``{"pdf": true, "png": true}``. CSV export is
       not supported.
   * - ``hippynn_kernel``
     - HIPPYNN chooses the kernel implementation by default (``auto``). You can request
       ``pytorch``, ``triton``, ``numba`` or ``cupy`` explicitly. The ``sparse`` option uses
       PyTorch with sparse message passing for ``envsum``, ``sensesum`` and ``featsum``.
   * - ``mixed_molecules``
     - Train one model on several molecules with different atom counts, as the
       molecular collection builder supplies them. See :ref:`builders-rdkit-collection`
       for preparing the seed files and topology references from a SMILES panel. The default, ``false``,
       requires one atomic-number sequence. Mixed training leaves ``n_atoms`` unset and needs
       ``first_is_interacting`` false. ``possible_species`` must start with the padding species
       ``0`` and list every element; by default it is ``0`` and the elements in the shards.

The trainer preserves existing model data and doesn't support ``remove_existing``
or a separate ``h5_test_dir``. Set ``valid_size`` and ``test_size`` as fractions of
the frames left after filtering. Both default to 0.1, must be positive and must
sum to less than 1. At least three frames must remain, one for each set.

With either split method, ALF moves frames into training if needed to cover
every element. It warns if too few frames remain to do so. Optional
:ref:`training_selection <training-selection>` then applies only to the training
set. A checkpoint restart reuses the saved split.

With one device per member, ALF stops if ``fraction_train_eval`` selects no
frames for evaluation. At the default of 0.1, you need at least ten training
frames after filtering, splitting and selection. For a smaller training set,
set ``fraction_train_eval`` to 1.0 to evaluate every training frame each epoch.

.. _gap-filter:

Filtering Frames By Energy Gap
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Use ``gap_filter`` in the excited-state HIPPYNN ML config to limit **training,
validation and testing** to specific energy gaps. Omit it to keep all gap
ranges. This example limits the S0–S1 gap to 6 eV and every other gap to 9 eV.

.. code-block:: json

   {
     "gap_filter": [
       {"pairs": [[0, 1]], "max_eV": 6.0},
       {"pairs": "all", "max_eV": 9.0}
     ]
   }

ALF takes the absolute difference of the two stored reference energies
before rounding them to model precision. It divides by the shared positive
energy multiplier in ``properties_list`` to recover eV. You need at least two
states. Gap labels such as ``dE01`` and the ``gap_targets`` loss are optional.

Supply a nonempty list of rules. Each rule needs ``pairs`` and at least one limit.

* Set ``pairs`` to a list such as ``[[0, 1]]`` with the lower index first,
  ``"adjacent"`` for S0–S1, S1–S2 and so on, or ``"all"`` for every pair.
* ``min_eV`` is nonnegative and defaults to zero. ``max_eV`` must be positive
  if supplied. Omit it for no upper limit. Both limits are inclusive.

Every listed pair must satisfy all its rules. For each pair, the largest
minimum must be strictly below the smallest maximum. With ``mixed_molecules``,
the same limits apply to every molecule.

ALF first removes frames with any interatomic distance at or below
``network_params.dist_soft_min`` (Å), then applies ``gap_filter``. The
``remove_high_*`` filters compute outlier statistics only from the remaining
frames. All labels stay on disk and count toward ``maximum_stored_labels``.

Check ``filtering`` in each member's ``training_input_manifest.json``.
For frames that passed the distance check, ``gap_filter`` reports the limits
and failure count for each pair. One frame can fail several pairs.
``removed_gap_union`` counts that frame once. For mixed molecules, look
under ``filtering.by_molecule`` for each molecule's counts.

Setting ``min_eV`` above zero can exclude rare frames near state crossings.
Validation and test errors then cover only the gap ranges you kept. To
change how often the optimizer sees small gaps without excluding them,
use :ref:`gap-stratified-training`.

.. _gap-stratified-training:

Gap-Stratified Minibatch Sampling
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The ML ``split`` setting assigns labeled frames to training, validation and
test sets. Its ``gap_stratified`` method uses equal-count bins to keep gap
distributions similar across those sets. Use ``minibatch_sampling`` to change
how often the optimizer sees each gap range **within the training set**.
You can use either setting independently or combine them.
:ref:`gap-stratified-acquisition` reserves QM labels by predicted gap
before the split.

To draw half of each minibatch from frames with an S1–S2 gap below 0.1 eV,
add this block to the excited-state HIPPYNN ML config. All four fields
are required. List the lower state index first in ``pair``. This example
requires states 0, 1 and 2. For a two-state model use ``[0, 1]``.

.. code-block:: json

   {
     "minibatch_sampling": {
       "method": "gap_stratified",
       "pair": [1, 2],
       "gap_edges_eV": [0.1, 0.2],
       "gap_weights": [2, 1, 1]
     }
   }

ALF bins frames by the absolute difference between the reference energies
of the two states in ``pair``, in eV. Neither a stored gap nor ``gap_targets``
is required. Give one or more finite, positive edges in strictly increasing
order. A gap on an edge goes in the higher bin.

Supply one positive, finite weight per bin. ALF normalizes the weights to
get the target batch shares. Here a batch of 32 aims for 16 frames below
0.1 eV, 8 from 0.1 eV up to but excluding 0.2 eV and 8 at or above 0.2 eV.

ALF draws only from the training frames left after filtering, splitting and
optional ``training_selection``. Only optimization batches use these weights.
A frame can appear in several batches in one epoch, so another frame may go
unused. To avoid repeats within a batch, ALF redistributes unfilled places
among bins with frames left in proportion to their weights. If all training
frames fit in one combined batch, every frame appears and the weights
cannot change which frames are included.

Compare each bin's target share with its size before you raise its weight.
If **every** bin can fill its share, a frame in a given bin is drawn about
(share × training frames / frames in that bin) times per epoch. With 1,000
training frames and batches of 32, a half share for 20 frames gives about
25 draws per frame. If another bin runs short, those 20 frames can appear
even more often. Frequent repeats can lead to overfitting. Check
``bin_counts`` in ``training_input_manifest.json`` after training. To reduce
repeats, lower a bin's weight, adjust its edges or label more frames in it.

A larger share for one gap range leaves fewer draws for the others, so their
energies and forces can become less accurate. The validation loss does not
use the weights. Compare errors for each gap range on held-out frames with
those of a model trained without this setting.

ALF shuffles each bin at the start of every epoch and cycles through its
rows. Sampling preserves the number of draws per epoch and the scheduled
batch sizes, including the last partial batch. For fractional shares, ALF
randomly rounds the counts so their averages follow the target shares.
With :ref:`distributed training <ml-multinode-training>`, weights apply to
the combined batch. The last batch is padded to give each rank the same
number of rows. Padding can repeat a row if the entire training split fits
in one batch.

What Training Writes
^^^^^^^^^^^^^^^^^^^^

Each training creates one directory per ensemble, set by ``model_path``, with a ``model-*``
directory per member. Each member directory contains:

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - File
     - Contents
   * - ``experiment_structure.pt``, ``best_model.pt``
     - The model graph and best weights, which sampling loads.
   * - ``best_checkpoint.pt``
     - The best model with its training state, including the training database.
   * - ``training_log.txt``
     - The training log. ALF treats ``Training complete`` in it as a sign that the member
       finished, once its trained parameters are all finite.
   * - ``training_summary.json``
     - The full record of the member: its seed, device, states, metrics, epochs, and split
       counts, and its data, including every training frame's file, group, frame number, and ID.
       Because it lists every frame, it grows with the dataset.
   * - ``training_input_manifest.json``
     - What the member trained on: the HDF5 files and their hashes, every frame, the frames
       filtered out, and the train, validation, and test splits. With :ref:`gap_filter <gap-filter>`,
       ``filtering`` records the limits and removal counts. With training selection,
       ``unselected_indices`` lists frames that passed filtering but were left out of the training subset.
       With gap-stratified minibatch sampling, ``minibatch_sampling`` records the settings, seed
       and number of available training frames in each bin (``bin_counts``).
   * - ``member_composition.json``
     - Only the member's atomic numbers. Sampling reads this on every task, so it doesn't have
       to read the whole summary. Models without this file use the summary instead.
   * - ``training_metrics.pt``, ``training_metrics.pkl``, ``plots/``
     - The metric history and any training plots.
   * - ``training_error.json``
     - Why the member failed. It's only written after a failure.

Keep ``training_summary.json`` and ``training_input_manifest.json`` with any results you
publish or compare, because together they record how a model was made.

Sampling On A Selected State
----------------------------

Excited-state sampling uses ``mlmd_trajectories_task`` with
``"model_mode": "excited_state"``. A trajectory moves on the ensemble-mean forces of
its selected state, and ``Es`` and ``Fs`` uncertainty is measured on that state.

.. code-block:: json

   {
     "model_mode": "excited_state",
     "state_selection": {"mode": "batch_cycle", "states": [0, 1]},
     "gap_uncertainty": {"pair": [0, 1]},
     "gap_std_cut": 0.1,
     "batched_calculator": "alframework.ml_interfaces.hippynn.load_hippynn_excited_state_ensemble",
     "batched_calculator_options": {
       "properties_list": {
         "E0": ["E0", "system", 1.0],
         "E1": ["E1", "system", 1.0],
         "F0": ["F0", "atomic", 1.0],
         "F1": ["F1", "atomic", 1.0],
         "dE01": ["dE01", "system", 1.0]
       }
     },
     "driver": {"strategy": "batched", "engine": "torchsim"},
     "batching": {"batch_size": 32},
     "acquisition": {"eligibility": ["energy", "force_mean", "force_max", "gap"]}
   }

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Field
     - Meaning
   * - ``model_mode``
     - ``"excited_state"`` turns this on. The default is ``"ground_state"``.
   * - ``state_selection``
     - Which state each trajectory uses. ``{"mode": "fixed", "state": 1}`` uses one
       state. ``{"mode": "batch_cycle", "states": [0, 1]}`` assigns the listed
       states in turn as structures are admitted. Add ``"block_size": N`` to give each
       state to N structures in a row. See :ref:`batching-excited-state-batches`.
       The built-in loaders check the fixed state or the entire cycle at startup.
       A ``selected_state`` value in a molecule's metadata takes priority over either.
   * - ``batched_calculator``, ``batched_calculator_options``
     - The model loader, which must provide every state. Options must include the
       ``properties_list`` used in training, and can include ``hippynn_kernel``.
       To select frames by disagreement in :ref:`state and gap curvature
       <excited-ensemble-curvature>`, set ``hessian_probes`` and ``hessian_targets``
       in the ensemble loader options.
   * - ``gap_uncertainty``
     - Optional. ``pair`` names one lower and one upper state, and ALF records the
       standard deviation of their gap for each frame as ``gap_std``. Use
       ``{"pairs": "adjacent"}`` instead to watch every adjacent pair (S0-S1, S1-S2, ...)
       under one ``gap_std_cut``: ``gap_std`` is then the largest of their spreads, and
       ``gap_std_lower_state`` names the lower state of that pair.
   * - ``gap_std_cut``
     - Cutoff for the ``gap`` acquisition term. To trigger labeling on gap
       uncertainty, also add ``"gap"`` to ``acquisition.eligibility``. See
       :doc:`acquisition`.
   * - ``MLMD_calculator_options``
     - Optional ``well_params`` and ``udd_bias_weight``, as in :doc:`samplers`.
       The default bias signal ``Es`` follows the selected state. To keep
       the bias on one state or gap as the propagated state changes, set
       ``udd_bias_signal`` to a name such as ``E1_stdev`` or ``dE01_stdev``.
       See :ref:`samplers-udd-model-signal` for force and scale requirements.
       Screening and uncertainty still read unbiased predictions.

Limits:

* Each sampler task holds one state, so ALF batches trajectories by state.
* Structures must be nonperiodic.

To reserve QM labels by predicted energy gap, use
:ref:`gap-stratified-acquisition` with a single ``gap_uncertainty.pair``.
After labeling, :ref:`gap_filter <gap-filter>` checks reference gaps before the ML
``split`` setting divides frames into training, validation and test sets.
:ref:`gap-stratified-training` controls how often training frames appear in batches.

Cohorts can also be kept separate for each state, with
``selection.group_by_selected_state``; see :doc:`acquisition`. To end trajectories that
break a bond or develop unphysical forces on any state, see
:ref:`samplers-runtime-screens`.

Gap-Seeking
-----------

Gap-seeking samples geometries near a state crossing. Once a trajectory's gap to an
adjacent state is small enough, it permanently leaves its selected state and moves on a
penalty surface for that pair, which pushes it toward the crossing. The surface is the
one from Levine, Coe, and Martinez.

.. code-block:: json

   {
     "gap_seeking": {
       "enabled": true,
       "trigger_gap_threshold_eV": 0.05,
       "sigma": 3.5,
       "alpha_eV": 0.05
     }
   }

For states :math:`i` and :math:`j`, with ensemble-mean energies :math:`E_i` and
:math:`E_j` and :math:`\Delta E = E_j - E_i`, the surface is:

.. math::

   E_\mathrm{gap} = \frac{E_i + E_j}{2}
   + \sigma \frac{\Delta E^2}{\sqrt{\Delta E^2 + 10^{-12}} + \alpha}

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Field
     - Meaning
   * - ``enabled``
     - ``true`` turns this on. The default is ``false``. It requires
       ``"model_mode": "excited_state"``.
   * - ``trigger_gap_threshold_eV``
     - Required. A trajectory switches when its gap, in eV, is at or below this value.
   * - ``sigma``, ``alpha_eV``
     - Required. :math:`\sigma` and :math:`\alpha` in the surface above.
   * - ``mode``, ``switch_policy``, ``candidate_pairs``
     - Optional. The only supported values are ``levine_coe_martinez_switch``,
       ``stay_fixed``, and ``adjacent``.

How it runs:

* **Check:** at each ``Ncheck``, after the usual screening and uncertainty checks, each
  trajectory still running looks at the adjacent pairs containing its selected state,
  and takes the smallest absolute gap. On a tie, it takes the lower pair.
* **Switch:** only that trajectory switches, and it never switches back, even if the gap
  grows again. Each trajectory can pick its own pair.
* **What changes:** only the forces that move the trajectory. Screening, ``Es``, ``Fs``,
  and the rest of acquisition still read unbiased predictions on the selected state.
* **Wells and bias.** ``well_params`` adds on top of the surface. Gap-seeking
  requires UDD to be off for every signal. Omit both ``udd_bias_weight`` and
  ``udd_bias_signal`` or set the weight to zero.
* **Starting later:** to begin with ordinary sampling and turn this on after enough
  labels are stored, see :ref:`samplers-sampling-windows`.
* **Records:** each molecule's metadata has ``gap_seeking_current_mode`` and
  ``gap_seeking_switched``, plus ``gap_seeking_pair`` and the trigger gap, step, and time
  once it has switched. Frames sampled after a switch carry the same fields.

Uncertainty From One Model
--------------------------

An excited-state HIPPYNN member can report its own NTK uncertainty in the state-aware sampler. Use
``"model_mode": "excited_state"`` and the same ``state_selection`` settings as for ensemble sampling.
For the model loader, use ``"batched_calculator":
"alframework.ml_interfaces.hippynn.ntk.load_hippynn_excited_state_ntk"`` with ``batched_calculator_options``
giving ``properties_list`` and ``scores`` (see :doc:`uncertainty_sources`). The NTK loader derives
forces from each state's energy. Give each energy and its force the same positive
scale in ``properties_list``, including states you do not propagate. Use named NTK acquisition terms,
such as ``ntk_dE12``. ASE, TorchSim, and ALCHEMI evaluate these scores at acquisition checks. On its first
load, ALF fits the posterior on the exact training split in the member's ``training_input_manifest.json``.
It saves ``ntk_basis.npz`` in the member directory and reuses it when the model, training split, and fit
settings match. An older cache without a recorded split is rebuilt from the manifest. If the training
shards moved, pass their paths in manifest order as ``batched_calculator_options.shards``. ALF verifies
the file checksums.

To bias dynamics, set ``udd_bias_signal`` beside ``udd_bias_weight`` in
``MLMD_calculator_options``. Use ``ntk_dE12`` for the S1–S2 gap or ``ntk_force_rms_E1``
for S1 forces. See :ref:`samplers-udd-model-signal`.

Progress Plots
--------------

Progress plots work with excited-state runs, and draw one set per selected state when a run has
more than one. Screens usually end these trajectories, so the ``outcomes`` plot is often the most
useful. See :ref:`samplers-progress-plots`.

Excited-State API Links
-----------------------

* :doc:`Excited-state schema module <../api_documentation/alframework.tools.excited_state_schema>`
* :doc:`GPU4PySCF interface module <../api_documentation/alframework.qm_interfaces.pyscf.gpu4pyscf>`
* :doc:`PySEQM interface module <../api_documentation/alframework.qm_interfaces.pyseqm_interface>`
* :doc:`HIPPYNN interface module <../api_documentation/alframework.ml_interfaces.hippynn.interface>`
* :doc:`HIPPYNN NTK module <../api_documentation/alframework.ml_interfaces.hippynn.ntk>`
* :doc:`Multi-trajectory MLMD module <../api_documentation/alframework.samplers.batched_mlmd>`
* :doc:`Gap-seeking module <../api_documentation/alframework.tools.gap_seeking>`

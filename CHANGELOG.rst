ALF Changelog
=============

Unreleased
----------

Before resuming a run, check `Breaking Changes`_ and `Upgrading Your Environment`_.
For new features and corrections, see `Improvements`_ and `Bug Fixes`_.

Breaking Changes
~~~~~~~~~~~~~~~~

Python And Model Dependencies
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

- **Python 3.14 or newer is required** on the coordinator and every worker.
  If you use Python 3.12 or 3.13, create fresh environments and update the
  Python paths in your launch scripts and Parsl configuration. Use the same
  Python minor version and Parsl version throughout a run.
- **HIPPYNN 0.1.3 is unsupported as a runtime.** The ``full`` extra uses Git
  to install a pinned HIPPYNN development revision that requires PyTorch
  2.15 or newer. If you call HIPPYNN directly, review the
  `HIPPYNN API changes <https://github.com/lanl/hippynn/blob/cf978aacf4ff2f8e6e10b13c873d20fb7a63110b/CHANGELOG.rst>`_.
- **Reinstall HIPPYNN if you followed ALF's development branch.** The
  revision pinned by ``full`` moved from ``8edb99ad`` to ``cf978aac``.
  Update the coordinator and every worker together, with
  ``pip install -e ".[full]"``. Existing checkpoints load, predict and
  fine-tune as before. Refit prepared NTK bases of models that predict
  charges. New models with three or more interaction layers start training
  from less strongly reduced readouts of the third and later layers.
- **UMA workers need a separate environment.** FairChem 2.27 requires
  PyTorch 2.13. Install ``teacher-uma`` in the environment that runs UMA
  and keep ``full`` in the HIPPYNN environment.

Existing Labels And Electronic States
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

- **Check GPU4PySCF inputs that carry an ASE charge or multiplicity.** For each of
  ``charge`` and ``mult``, ``gpu4pyscf_excited_state_task`` now reads ALF
  metadata first, then ``atoms.info``, then the QM configuration. Earlier
  runs ignored ``atoms.info``. To reproduce them, put the previous charge
  and multiplicity in the ALF molecule metadata. If the resolved state
  changes, start a separate label directory. This task supports only
  even-electron singlets.
- **Relabel open-shell PySCF cells with more than one k-point.**
  ``pyscf_task`` passed the unpaired electron count for one cell to PySCF,
  which expects the count for the full mesh. Calculations could fail or
  use too few unpaired electrons. Keep ``mult`` at the multiplicity of one
  cell for every ``periodic.kpts`` mesh and relabel in a separate directory.
  Closed-shell cells, Γ-only calculations and molecules are unaffected.
- **Relabel open-shell PySCF cells with smearing.** With
  ``periodic.smearing_eV``, both spin channels shared one Fermi level and the
  calculation could change the number of unpaired electrons. ``pyscf_task``
  now uses separate Fermi levels to preserve the requested spin. If the QM
  configuration also sets ``multiplicity`` above 1, ALF blocks a restart.
  Use a separate label directory even if only the structures specify
  ``mult`` above 1. Closed-shell cells and unsmeared labels are unaffected.
- **Check forces and moments from the legacy Q-Chem task.** Q-Chem can
  rotate or translate a molecule before computing its properties.
  ``qchem_dft_calculator_task`` stored those results alongside the original
  coordinates. Compare the "Standard Nuclear Orientation" in ``qchem.out``
  with the input. Relabel rotated structures in a separate directory.
  For translations alone, check quadrupoles and the dipoles of charged
  molecules. Energies are unaffected. Both the legacy and ASE tasks reject
  forces when the output shows a rotation. To preserve the input frame,
  use ``NO_REORIENT TRUE`` in ``rem`` or, depending on the Q-Chem version,
  ``SYM_IGNORE TRUE`` or ``POINT_GROUP_SYMMETRY FALSE``.
- **Check VASP labels with explicit charge or spin settings.** VASP treats
  ``nupdown: -1`` as unset. If ``input`` specified ``charge``, ``nelect`` or
  a nonnegative ``nupdown``, ``ase_workflow_task`` and
  ``ase_calculator_task`` didn't store the charge or multiplicity these set,
  so the shards read as neutral singlets. Energies and forces are unaffected.
  The labels store the state VASP ran. If a model reads charge or spin, or a
  dataset mixes states, relabel these structures in a separate label
  directory. A structure whose own charge or multiplicity differs from the one
  ``input`` requests fails before VASP starts. Change ``input`` to match or use
  ``VASP_ase_calculator_task``.
- **Extended XYZ geometries keep their charge and multiplicity.**
  ``external_geometry_builder_task`` read ``charge`` and ``mult`` from HDF5
  sources and ignored them in ``.xyz`` and ``.extxyz`` files, whose frames
  were labeled with the QM configuration's values. If your files have
  either in their comment lines, labels change: start a separate label
  directory, or set ``keep_stored_state: false`` to reproduce earlier ones.
- **Check units and cells before training on imported labels.** HIPPYNN
  training and HIPPYNN, MACE and UMA fine-tuning reject declared units
  other than eV for energy, eV/Å for forces and eV/Å³ for stress. Older
  shards without unit declarations are still accepted. Check the values
  and convert them if needed. Stress targets require finite, nonsingular
  cells periodic in all three directions. HIPPYNN also requires a
  right-handed cell for stress.

Starting Structures And Example Settings
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

- **Check RDKit references for extra bonds.** Before generating a seed pool,
  ALF rejects references that fail the sampler's connectivity check, even
  with ``vdw_clearance`` off. Inspect the reported nonbonded pair and the
  reference geometry before lowering ``geometry_screen.connectivity_scale``.
- **Check adsorbate coverage and binding sites on open facets.** The surface
  builder counted second-layer atoms within ``surface_depth_A`` as binding
  sites. ``site_fraction`` then gave twice the requested coverage on
  fcc(100), fcc(110) and bcc(100), and about half of the ``ontop``
  molecules there sat over a buried atom. Only atoms an adsorbate can reach
  from above count now. On square and rectangular facets, ``hollow`` is the
  center of the four atoms; it was off center, and the true hollow was
  labeled ``bridge``. A build fails if higher atoms cover every atom of
  ``surface_elements``. Finish runs in progress first, or start a separate
  label directory. Existing labels remain valid for their structures, but
  recompute coverages from the atoms rather than ``site_coverage``. Sites on
  fcc(111) and bcc(110), and ``mode: random``, are unchanged.
- **Check polar surfaces built from a negative Miller index.** The surface
  builder dropped the overall sign of each ``miller_indices`` entry, so
  ``[0, 0, -1]`` built the (0 0 1) face. The sign now chooses the exposed
  face where the crystal's two faces differ. This affects entries whose first
  nonzero number is negative, on crystals such as wurtzite and zincblende
  compounds. To rebuild the earlier slabs, reverse the signs. Labels already
  computed are valid for the face that was built, which the metadata names
  correctly.
- **Check nanotubes rolled from a hexagonal sheet with a 120° cell.**
  The builder applied (n, m) to the vectors in ``sheet_file``, though the
  indices are defined for vectors 60° apart, so (6, 6) built a zigzag tube
  of a bit over half the armchair tube's radius. It now follows the
  convention. To build an earlier (n, m) tube again, ask for (n - m, m), or
  for (n, m - n) if m is larger. ``honeycomb`` sheets, and files with a 60°
  cell, are unaffected. Labels of earlier tubes remain valid.
- **Check custom bond limits before preparing RDKit seeds.** For a single
  molecule or a SMILES collection, ``geometry_screen`` must allow the
  reference bond lengths. Set ``0 < bond_min_scale <= 1 <= bond_max_scale``.
  Earlier preparations could produce limits that the sampler's
  ``topology_check`` refused.
- **Check runs that started from the UO2 example.** Its sampler drove the
  density toward 0.9 to 1.1 g/cm³, a tenth of the crystal's 11.3 g/cm³, so
  trajectories expanded the solid. ``end_dens`` in
  ``examples/UO2/mlmd_config.json`` is ``[10.0, 11.5]``. If you copied the
  file, set the range for your material and check the structures sampled.
- **Check runs that started from the molten salt example.** Its boxes were
  8.5 to 13 Å long for 100 atoms, about twice the density of the melts, and
  the sampler keeps the box, so runs sampled highly compressed salts.
  ``box_length_range`` in ``examples/molten_salt/builder_config.json`` is
  ``[12.5, 15]``. The labels are valid, but add structures near your target
  density.

HIPPYNN Training
^^^^^^^^^^^^^^^^

- **Specify the cell for periodic HIPPYNN training.** Without ``cell_key``,
  ground-state training and fine-tuning stop at the first periodic frame.
  They used to fit the labels of a periodic structure to an isolated cluster
  of its atoms. Set ``cell_key`` to ``"cell"`` and retrain. To fine-tune on
  periodic data, start from a model trained with ``cell_key``. If your labels
  do describe clusters, because the labeler ignored the box, the
  troubleshooting page shows how to mark the frames as nonperiodic.
- **Retrain HIPPYNN models fitted to quadrupoles.** With ``quadrupole_key``,
  ALF passed nine tensor components where HIPPYNN expects six in a specific
  order. The loss compared mismatched components. ALF now removes the trace
  and passes the six components in HIPPYNN's order.
- **Check HIPPYNN models trained with an energy filter on several
  compositions.** ``remove_high_energy_cut`` and ``remove_high_energy_std``
  compared total energies, which grow with the number of atoms. Large
  structures were left out for their size, and wrong labels within the spread
  of sizes were kept. Both settings compare the energy left after a fit of one
  energy per element, also when fine-tuning. That spread is much smaller, so
  review the limits you set, then retrain. Data with a single composition is
  filtered as before.

Teachers And Fine-Tuning
^^^^^^^^^^^^^^^^^^^^^^^^

- **Retrain UMA copies fine-tuned for fewer than about 5,000 steps.**
  The sampler loads a running average of each copy's weights. With
  fairchem's fixed decay of 0.999, the nearly random output head from the
  first step still contributed 96% of the average after 45 steps, 41% after
  900 and 1% after 4,500. ALF now derives ``fine_tune.ema_decay`` from the
  number of steps. Set it to ``0.999`` to reproduce earlier copies.
- **Name the head of a MACE teacher that has several.** Set
  ``teacher.options.head`` and remove ``teacher.task``. Earlier runs that
  omitted the head used the one called "default", or the first if none had
  that name. ``teacher.task`` had no effect. If you intended a different
  head, relabel in a separate directory. Otherwise, specify the original
  head. If the coordinator cannot inspect the checkpoint, the worker
  checks the head when it loads the model. A restart can still fail if
  stored labels record a ``task`` or ALF cannot verify the old head.
  Use ``teacher.allow_mixed_labels`` only after verifying the source of
  those labels. It permits mixing different reference methods.
- **MACE copies fine-tuned with** ``swa`` **are sampled from their second
  stage.** ALF loaded the first stage's ``mace.model`` and never used
  ``mace_stagetwo.model``, the model MACE trains last. This also applies to
  copies you already have. To keep sampling the first stage, move their
  ``mace_stagetwo.model`` files away. If you use ``fine_tune.ntk`` with
  ``swa``, refit each copy's basis with
  ``python -m alframework.ml_interfaces.ntk.mace <copy's directory>``.
- **Retrain copies of MACE models that read charge and spin.** Fine-tuning
  dropped the charge and multiplicity stored with each label, so ions and
  open-shell structures trained as neutral singlets. The batched ensemble
  applies one state to every structure. Set ``charge`` and ``spin``
  (multiplicity) in ``batched_calculator_options`` to change the defaults
  of 0 and 1. For these models, LAMMPS uses a neutral singlet and MACE
  NTK fitting requires neutral singlets. Models that read neither setting
  reject both options.
- **Rename** ``fine_tune`` **settings that belong to another model family.**
  A setting the chosen adapter doesn't read had no effect. With
  ``learning_rate`` set for UMA, which calls it ``lr``, copies trained at the
  default rate. ALF rejects settings specific to another family at startup
  and suggests equivalents when available. Other unrecognized names trigger
  a warning. Remove the ignored setting to keep earlier behavior.
- **Check MACE copies fine-tuned with a** ``replay_file``. MACE replaced
  ``learning_rate``, ``mace_options.ema_decay`` and ``mace_options.loss`` with
  1e-4, 0.99999 and ``"universal"``. ALF honors the first two settings and
  defaults the decay to 0.9999. To reproduce earlier copies, remove
  ``learning_rate`` and ``mace_options.loss`` and set ``mace_options.ema_decay``
  to ``0.99999``. Replay requires the ``"universal"`` loss and rejects
  ``fine_tune.E0s`` set to ``"average"``. Use ``"estimated"`` or supply
  isolated-atom energies.

NTK Bases And Force Scores
^^^^^^^^^^^^^^^^^^^^^^^^^^

- **Refit older HIPPYNN NTK bases.** The model check now includes distance
  cutoffs that were missing from saved model identities. For prepared bases,
  choose a new ``--basis-file`` and pass that filename as ``basis_file`` when loading.
  The original model checkpoint can be reused.
- **Check NTK force scores when using probes.** A positive ``force_probes``
  count alone selects projected RMS in ``score``, ``predict``, ``NTKASECalculator``
  and the generic ``NTKPackedEvaluator``. Pass ``forces=True`` for the previous
  exact RMS, maximum and per-atom scores. Recheck cutoffs calibrated on exact
  scores if you switch to projections. The prepared ground-state loader uses
  ``force_score="exact"`` for exact scores.
- **Check explicit null NTK force scales.** If ``fine_tune.ntk.rows`` includes
  forces or is omitted, ``force_scale: null`` previously produced an energy-only
  basis and now fails validation. Omit ``force_scale`` to use 0.1 eV/Å or
  supply a finite positive value. To reproduce the energy-only fit, set
  ``rows`` to ``["energy"]`` and omit ``force_scale``.

Sampling And Run Completion
^^^^^^^^^^^^^^^^^^^^^^^^^^^

- **Check saved species confirmations before restarting.** Run
  ``--check_config`` with the original charge, multiplicity and force limit.
  ALF stops if those settings conflict with saved checks or if an older
  check lacks ``max_force_eV_A``. To repeat the checks, move
  ``species_checks.json`` and any ``confirmed_species.xyz`` out of the
  tracking directory. Keep the counts and examples. For examples without
  cell information, ALF waits for a new observation.
- **Check neighbor searches in batched HIPPYNN and MACE runs.**
  ``batched_calculator_options.neighbor_backend`` defaults to ``"auto"``,
  including for ground-state HIPPYNN NTK. ALF uses ALCHEMI's cell list
  when available or TorchSim's linked cell list on the model's device.
  HIPPYNN falls back to ASE without TorchSim. The order of summation
  can change slightly. To keep the earlier search, set ``neighbor_backend``
  to ``"ase"`` for HIPPYNN or ``"torchsim"`` for MACE.
- **Check runs that sampled in several threads of one process.** This needs a
  Parsl ``ThreadPoolExecutor`` with ``max_threads`` above 1 for the samplers.
  Trajectories sampled side by side by the multi-trajectory sampler shared one
  set of calculators, so some steps used the forces and uncertainties of
  another trajectory. Labels are valid for their structures, but frames may
  have been selected by the wrong uncertainty. Each thread loads its own
  models. ``HighThroughputExecutor`` workers, and the thread executors of the
  shipped examples, which have one thread, are unaffected.
- **Size GPUs again for runs on periodic cells.**
  ``python -m alframework.benchmark`` treated every structure as an isolated
  cluster, where atoms have fewer neighbors, so it suggested training batches
  and trajectory counts that can run out of memory in a run on periodic
  cells. It uses the structure's cell and boundary in both measurements. A
  structure periodic in only one or two directions, or periodic with several
  electronic states, is refused, as in training.
- **Check LAMMPS trajectories of small structures with mixed masses.** With
  ``driver.engine: lammps`` and ``friction_per_fs`` above 0, the thermostat
  took the same share of the net random force from every atom, whatever its
  mass, and held structures without fixed atoms above the scheduled
  temperature. At 300 K, a water molecule ran near 765 K, and 96 atoms of
  water ran about 10 K too hot. ALF removes the center of mass's velocity
  instead, as the other engines do. ``kinetic_temperature_K`` of earlier
  trajectories shows their temperature, and their labels remain valid. To
  reproduce them, set ``friction_per_fs`` to 0 and add ``fix langevin`` with
  ``zero yes`` to ``lammps.commands``.
- **Check the location of UDD settings.** Put ``udd_bias_weight``,
  ``udd_bias_signal`` and ``udd_bias_eps`` inside ``MLMD_calculator_options``.
  ALF rejects them in ``batched_calculator_options`` or at the top level.
  Only ``simple_udd_sampling_task`` accepts a top-level weight and it rejects
  conflicting values. Removing previously ignored keys preserves the old
  behavior. An ignored weight could leave the bias off, and an ignored signal
  or threshold could leave the defaults in effect (``Es`` and ``1e-12``).
  To apply the intended settings, move the keys and check the weight and
  threshold units for the chosen signal.
  With NeuroChem, omit the bias or set the weight to zero. Use
  ``force_mean`` or ``force_max`` for acquisition. NeuroChem lacks ``force_rms``.
- **Check excited-state HIPPYNN runs biased by the energy spread.**
  With ``Es``, including when ``udd_bias_signal`` is omitted, the bias
  force could disagree with the negative gradient of the added energy.
  ALF checks that each propagated state's energy and force have matching
  scales and that its force is the negative energy gradient.
  Before restarting, check ``properties_list`` against the training data
  and the checkpoint's force outputs. If they disagree, disable the bias
  until you have a compatible model.
  Review affected trajectories before reusing them.
- **Rename custom uncertainties that match a state or gap statistic.** A
  state-aware evaluator of your own could report an uncertainty under a name
  that ALF computes, such as ``E1_stdev``, ``dE01_mean`` or ``gap_std``. ALF
  replaced the reported value without a warning, so acquisition read the
  ensemble's statistic. These runs stop with an error, as they do for
  ``Es``. Report the value under another name, and use that name in
  ``acquisition`` and ``udd_bias_signal``.
- **Check the final model when a run reaches its label budget.** ALF used
  to exit with code 0 at ``maximum_stored_labels`` even if the last training
  failed or was interrupted. Check the status file. If ``current_model_id``
  is less than ``current_training_id`` minus one, run the same command again
  to repeat the training. A failed final training now gives exit code 1.

Hessian Labels And Checkpoints
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

- **Check experimental finite-difference labels.** A displacement with a
  different charge or multiplicity fails the frame. The energy check uses
  10% of the harmonic displacement energy, correcting a factor of two,
  and reserves the single-precision rounding allowance for single-precision
  totals. Recheck existing labels if a displaced calculation may have
  switched electronic states. Relabel affected frames in a separate directory.
- **Use finite differences for periodic PySCF Hessians.** With a ``periodic``
  block, omitting the Hessian method could pass startup and fail every
  label. Set ``hessian.method`` to ``finite_difference`` or ``auto`` and give
  a positive ``hessian.finite_difference_step`` in Å.
- **Relabel isolated atoms with nonzero native PySCF Hessians.** For an
  isolated atom, the molecular Hessian and all its products are zero.
  Some methods previously returned nonzero values. ALF checks older
  experimental datasets on restart. Relabel affected frames in a separate
  directory.
- **Check experimental HIPPYNN checkpoints before fine-tuning.** If the
  source Hessian loss lacks recorded weights or used unit-length probes for
  full matrices, retrain on the labels or start from a checkpoint without a
  Hessian loss. Existing checkpoints remain usable for inference.
- **Use consistent Hessian labels within each NTK basis.** When you set
  ``hessian_scale``, ``NTKEstimator`` requires one label form and, for
  projected labels, one probe count. Fit separate bases for incompatible
  labels. Older bases with Hessian rows but no recorded label form still
  work for scoring. Refit them before using adaptive selection.
- **Recheck Hessian cutoffs for some UMA and MACE models.** PyTorch's
  ``layer_norm`` has a wrong third derivative, which changed ``ntk_hessian``
  and ``ntk_hvp_rms``. This affects UMA copies fine-tuned with LoRA, and MACE
  models built from ``RealAgnosticResidualNonLinearInteractionBlock`` when
  ``fine_tune.ntk.parameters`` is ``"trainable"``. ALF computes the norm from
  basic operations instead. Energy and force scores are unaffected.

Upgrading Your Environment
~~~~~~~~~~~~~~~~~~~~~~~~~~

For HIPPYNN training and sampling, run these commands from the ALF checkout.
Keep the old environment available until you have checked your models.

.. code-block:: bash

   python3.14 -m venv .venv-alf
   .venv-alf/bin/python -m pip install ".[full]"

If you also use UMA as a teacher, create a second environment. The polymer
teacher example uses ``ALF_QM_PYTHON`` to select its worker interpreter and
requires the ``topology`` extra on the coordinator.

.. code-block:: bash

   .venv-alf/bin/python -m pip install ".[topology]"
   python3.14 -m venv .venv-uma
   .venv-uma/bin/python -m pip install ".[teacher-uma]" --no-binary lmdb
   export ALF_QM_PYTHON="$PWD/.venv-uma/bin/python"

**Existing checkpoints.** ALF can load trusted HIPPYNN 0.1.3 checkpoints,
including Coulomb and Wolf models, without converting the files. Before
resuming a campaign, compare the energy and forces for a known structure
in the old and new environments.

**Sparse message passing.** Keep ``hippynn_kernel="sparse"`` in existing ALF
configurations. ALF selects sparse message passing within HIPPYNN's PyTorch
backend for training, sampling and benchmarks.

Improvements
~~~~~~~~~~~~

Selecting Training Data
^^^^^^^^^^^^^^^^^^^^^^^

Set ``training_selection`` in the ML configuration to limit each ensemble
member's training set after reserving its validation and test frames.
HIPPYNN training and HIPPYNN, MACE and UMA fine-tuning support selection.
Every label stays on disk for later rounds. Each member records its selection
in ``training_selection.json``.

For a built-in method, set either ``max_structures`` or ``max_atoms`` and
choose a ``training_selection.method``.

- ``"random"`` samples frames without replacement.
- ``"stratified"`` draws from groups defined by composition, set of elements
  or shard, with proportional or equal shares.
- ``"fps"`` uses farthest-point sampling to select diverse geometries.
  Compare pair distances or radial descriptors, or supply your own feature
  and distance functions.
- ``"environments"`` prioritizes frames that add distinct local environments
  at the specified ``tolerance``. If the full split exceeds the budget,
  the selection report shows how many environments the subset covers.

For a custom selector, set ``method`` to the function's dotted import path.

Both ``"fps"`` and ``"environments"`` use a faster neighbor search for periodic
radial features. Euclidean ``"fps"`` skips unnecessary distance calculations
and limits temporary memory for wide feature vectors. Exact ties still
favor the first eligible frame. When rounding or overflow could change
the nearest center, ``"environments"`` checks distances in double precision.
These improvements require no configuration changes.

For gap-stratified minibatch sampling in excited-state HIPPYNN, set
``minibatch_sampling.method`` to ``"gap_stratified"`` and supply ``pair``,
``gap_edges_eV`` and ``gap_weights`` in the same block. The weights set target
shares for reference gap ranges within the training split. ALF redistributes
unfilled places among bins with frames left to draw.

In excited-state HIPPYNN, set ``gap_filter`` in the ML configuration to
restrict training, validation and testing to chosen reference gap ranges.
Set inclusive limits with ``min_eV``, ``max_eV`` or both for specific state
pairs, adjacent pairs or all pairs. ALF computes absolute gaps from stored
state energies, so no gap labels are required. Excluded frames stay on disk.

Training Targets And Periodic Stress
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

- If one dataset holds several reference methods, give each method its
  own columns. Map stored column names to methods in ``label_references``
  in the master configuration. ``--check_config`` warns when the mapping
  includes several methods and reports the selected columns. ALF rejects
  training targets from different methods.
- To store stress from a supported labeler, including a MACE or UMA
  teacher, add ``"stress": ["stress", "system", 1.0]`` to ``properties_list``
  for labels in eV/Å³. Use a fully periodic cell and six finite components
  in ASE Voigt order (``xx, yy, zz, yz, xz, xy``). For CPU PySCF, set
  ``periodic.df`` to ``"fftdf"``. For VASP, use ``isif`` of at least 2.
- To train a ground-state HIPPYNN model on stress, set ``stress_key`` and
  ``cell_key`` to the corresponding dataset names. When fine-tuning, set
  ``fine_tune.stress_key`` only if the source model trained on stress and
  use that model's key. For MACE or a periodic UMA task, use
  ``fine_tune.stress_dataset``. NTK fits omit stress.

Batched Sampling
^^^^^^^^^^^^^^^^

- **Select frames by ensemble curvature.** For batched ground-state
  HIPPYNN ensembles, set a positive ``hessian_probes`` count in
  ``batched_calculator_options`` and use ``ensemble_hvp_rms`` or
  ``ensemble_hessian`` as a named acquisition signal in eV/Å².
  Scoring is off by default and needs no Hessian training labels. When
  enabled, it uses orthogonal directions. To reproduce a Gaussian run,
  set ``"hessian_probe_method": "gaussian"`` with the same count and seed.
- **Select frames by excited-state curvature.** Set ``model_mode`` to
  ``"excited_state"`` and use ``load_hippynn_excited_state_ensemble``. In
  ``batched_calculator_options``, set a positive ``hessian_probes`` count and
  list the ``hessian_targets``. Choose energies, gaps or half the squared gap.
  Each target has its own scores, independent of the state driving the
  trajectory. Both scores for half the squared gap use eV²/Å².
  All targets share orthogonal probes by default. Set
  ``"hessian_probe_method": "gaussian"`` for independent Gaussian draws.
- **Reserve QM labels by predicted gap.** In excited-state ``cohort_top_k``
  sampling, set ``selection.selector`` to ``"gap_stratified"`` and choose one
  ``gap_uncertainty.pair``. Set ``gap_edges_eV`` and ``gap_quotas`` in ``selection``.
  ALF fills unused places from the highest-ranked remaining eligible frames.
  With ``gap_uncertainty``, ALF checks the built-in loader and available states at startup.
- **Choose the uncertainty that drives dynamics.** Set ``udd_bias_signal``
  beside ``udd_bias_weight`` in ``MLMD_calculator_options``. The default is
  ``Es``, the ensemble energy spread. Choose ``Fsrms`` to follow force
  disagreement. HIPPYNN ensembles with ``hessian_probes`` also support
  curvature scores. A single HIPPYNN, MACE or UMA model with an NTK basis
  can use its own energy, force or Hessian uncertainty.
  For state and gap signals, set ``model_mode`` to ``"excited_state"``. Use
  the HIPPYNN ensemble loader for ``dE01_stdev`` or the HIPPYNN NTK loader
  for ``ntk_dE01``. State energy and gap spreads require matching energy
  and force scales for each state involved. You can also use
  ``local_novelty_max`` or supply a custom signal with ``evaluate_signal``.
  Ground-state batched loaders need TorchSim or ALCHEMI. ASE accepts
  ASE calculators and excited-state batched loaders. The single-structure
  samplers accept ensemble energy and force spreads and ASE calculator
  scores. LAMMPS accepts only ``Es``. Signals other than energy and gap
  spreads add work at every MD step.
- **Limit the uncertainty bias.** Set ``udd_bias_max`` in
  ``MLMD_calculator_options`` to the largest bias energy to allow, in eV per
  structure. The bias approaches it smoothly with a matching force, for every
  signal and engine. Without a limit, a negative weight moves atoms toward larger
  uncertainty, which strengthens the bias and can heat the structure. Runs
  that omit it are unchanged. ALF warns at startup if a negative weight for a
  Hessian score has no limit.
- TorchSim and ALCHEMI compute the ensemble's force spread once per batch.
  For periodic HIPPYNN models, ensemble members with the same cutoff share
  the selected pairs. Distance checks reuse the neighbor list when it
  covers the batch. Batched HIPPYNN inference uses less memory to compute
  forces from energy gradients and preserves custom force outputs.
- Optimize several ground-state reaction paths together with
  ``alframework.samplers.batched_reactive.batched_reactive_task``. Each path
  proposes at most one image for labeling, the highest-ranked eligible
  image in the first round with a match. The sampler supports HIPPYNN,
  MACE and UMA ensembles. Install the ``neb`` extra for the required TorchSim
  revision. The existing ``reactive_sampling`` task remains available.
- For ground-state HIPPYNN sampling with TorchSim or ALCHEMI, set
  ``ntk_batch_size`` in ``batched_calculator_options`` to score several
  structures together at acquisition checks. The default of 1 preserves
  single-structure scoring. This setting is independent of the MD batch size.
- For batched ground-state HIPPYNN sampling, set ``compile_networks`` to
  ``true`` in ``batched_calculator_options`` to compile each member's network
  on first use. Compilation is off by default. The optional
  ``warn_low_distances`` setting controls sensitivity warnings for this
  evaluator independently of compilation.

Building And Labeling Structures
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

- Build a nonperiodic coordination complex with ``metal_complex_builder_task``.
  Omit ``parameters.crest_sampling`` or set it to ``false`` so energies
  match the returned geometries.
  ALF draws a weighted Architector input and selects the lowest-energy
  successful conformer by default. It passes the complex's charge and
  multiplicity to the labeler. Preview both examples in
  ``examples/structure_builders``. Set ``architector_python`` to run
  Architector and its xTB bindings in a separate environment.
- Set ``geometry_screen.vdw_clearance`` during RDKit seed preparation or
  ``topology_check.vdw_clearance`` during dynamics to reject close contacts
  between atoms three or more bonds apart or in separate molecules. At
  ``0.5``, the minimum distance is half the sum of the van der Waals radii
  (1.20 Å for H···H). Both checks default to off. Ligand placement on
  surfaces, quantum dots and nanotubes keeps its default of ``0.5``.
- Use ``adaptive_builder_task`` to favor recipes that send more frames to
  QM per trial. Recipes can change a builder's settings or select different
  builders. Use factors to adjust choices independently. ALF records
  the draws on each structure and restores the counts on restart.
- Start new trajectories with ``revisit_builder_task``, a recipe of the
  adaptive builder. It draws recent sampled frames that more than half of
  the ensemble members trained on, after filtering and selection. If an
  older model lacks these records, other recipes handle all draws until a
  new model has eligible frames. Set ``min_time`` explicitly in the sampler
  configuration. Single-structure and multi-trajectory samplers record
  ``ranking_score`` for selected frames.
- Set ``selection_mode: "shuffled"`` in the external geometry builder to use
  every frame once before repeating any, across the bootstrap and all later
  models in an uninterrupted run. A restart can skip frames as ALF advances
  past molecule IDs it may have used. ``--test_builder`` reports how many
  structures repeat a source frame. The default, ``"deterministic_hash"``,
  can repeat frames.
- Set ``skip_failed_molecules`` to ``true`` to omit molecules that fail RDKit
  preparation from a SMILES collection. Check ``skipped_molecules`` in
  ``panel_manifest.json`` for the split and reason. The bootstrap count
  reflects the training molecules that remain. By default the first failure
  stops preparation.
- Prepare several molecules at once with ``processes`` in the collection
  configuration. Each worker uses up to ``threads`` RDKit embedding threads.
  Both default to 1. For multiple processes, use the command line or an
  importable script with an ``if __name__ == "__main__":`` guard.
- Use ``ase_calculator_task`` with the ``ams`` extra to label molecules with
  ADF or fully periodic cells with BAND, including stress. The PLAMS adapter
  passes each structure's charge and multiplicity and checks electronic
  convergence. Changing the capitalization of PLAMS keywords alone does
  not block a restart. ALF rejects two spellings of the same keyword in
  one block. QM workers need a licensed AMS installation.

Run Diagnostics And Tests
^^^^^^^^^^^^^^^^^^^^^^^^^

- Set ``species_tracking.directory`` in the master configuration to count
  how many frames contain each species and save examples of new molecules.
  By default, ``common_species.xyz`` lists new species seen in at least 1%
  of recorded frames. Adjust ``species_tracking.common_fraction`` to change
  that threshold. Tracking alone leaves sampling and label selection unchanged.
- Add ``confirm`` to ``species_tracking`` to check recurring new species with
  QM during the run. ALF relaxes eligible molecules with the current model.
  Only converged relaxations that preserve the bonds proceed to a QM
  calculation. ALF saves molecules with small QM forces in
  ``confirmed_species.xyz``. Usable labels enter training and count toward
  label limits even if the forces are too large for confirmation.
  ALF waits for pending checks across model changes. It rejects a changed
  geometry or a missing or mismatched charge or multiplicity. Use nonzero
  energy and force conversion factors. Only labels accepted by storage can
  confirm a species. On restart ALF reconciles pending checks with held
  labels and can rebuild an interrupted XYZ export from the check record.
- When retraining produces no model, ALF lists the incomplete members or
  reports the task error and increments ``lifetime_failed_ML_tasks``.
  Sampling continues with the previous model while the run is still
  collecting labels.
- ``--check_config`` catches missing arguments and misplaced options for
  built-in batched loaders. Set ``device`` at the top level of the sampler
  configuration. The worker passes it to built-in and custom loaders.
  For local novelty, put the wrapped loader's options in ``base_options``.
- Use ``python -m pytest -m "not real_qm and not real_model"`` to check
  ALF without solving a QM problem or running a neural network potential.
  The full suite retains real solver, training and checkpoint tests.
- Pull requests run shared checks once in the base job and HIPPYNN
  benchmarks in the HIPPYNN job. Tests reuse trained models and render
  training plots as PNG by default.

Curvature Scoring And Hessian Training
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

- **Score curvature uncertainty without Hessian labels.** With the ground-state
  NTK loaders for HIPPYNN, MACE and UMA, set
  ``batched_calculator_options.hessian_probes`` to a positive integer. The
  sampler reports uncertainty per Hessian element (``ntk_hessian``) and per
  Hessian-vector product component (``ntk_hvp_rms``), both in eV/Å².
- **Label ground-state Hessians.** Store full matrices or Hessian-vector
  products and their directions. Set ``hessian.method`` to choose native
  derivatives or finite differences of forces. Molecular PySCF on CPU and
  compatible ASE calculators can compute products directly. ALF checks
  native PySCF derivatives for translational invariance and displaced
  calculations for changes of electronic state.
- **Train ground-state HIPPYNN on curvature.** Set ``hessian_key`` for full
  matrices or both ``hvp_key`` and ``hvp_probe_key`` for stored products and
  directions. To continue an existing Hessian loss, match the source
  checkpoint's label form, dataset names, probe count and loss weights.
  Imported derivatives use the training precision. For shards without
  ``alf_label_properties``, the configured keys tell ALF how to pad full
  matrices and products across structures of different sizes.
- **Update curvature uncertainty after each adaptive pick.** HIPPYNN can
  include Hessian rows in the NTK basis when training and QM use matching
  Hessian labels. The ``adaptive_ntk`` selector then accounts for the
  curvature information each chosen frame would add.

Bug Fixes
~~~~~~~~~

Startup, Storage And Restarts
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

- On restart, ALF rebuilds version 1 and 2 revisit indexes from saved
  frames and member training records. Earlier indexes could include
  held-out rows or exclude frames that a strict majority trained on.
  Keep the member records with the model. If any are missing, other
  recipes supply the structures until a later model has eligible frames.
- ALF checks stored label settings at startup and with ``--check_config``.
  If the method or label schema conflicts with the stored one, restore
  the original settings or start a separate label directory.
- Before Parsl starts, ALF checks for a nonempty ``status_path``, numbered
  paths for ``model_path`` and ``h5_path``, and a ``plotting_utility`` that
  loads if specified. ``minimum_QM`` must be a number. ``parallel_samplers``
  and ``target_queued_QM`` must start above zero. Setting either to zero
  during active learning still pauses the run.
- A run starting with neither labels nor a model needs a positive
  ``bootstrap_set``. For a finite bootstrap this must be an integer.
  ``finite_bootstrap`` must be a Boolean. The string ``"false"`` used to
  turn it on.
- ALF keeps the previous configuration if an edit removes a required
  setting, gives a nonnumeric limit or fails a task's validation. Changes
  to startup settings such as ``h5_path``, ``status_path`` and
  ``maximum_stored_labels`` trigger a warning and leave their values unchanged.
- A bootstrap whose labels all fail to converge stops before storing
  anything, and a restart labels it again. ALF stored an empty shard, or
  kept the failed results of a finite bootstrap, so every restart failed
  too. To recover a run with an empty ``data-0000.h5``, delete that file and
  set ``current_h5_id`` to 0 in the status file.
- An ordinary bootstrap stops launching new seeds after ``bootstrap_set``
  failures without a converged label. ALF waits for work in progress and
  excludes builders lost with their worker or allocation from this count.
  A finite bootstrap can replace failed seeds with up to ``bootstrap_spares``
  extra seeds.
- A bootstrap with ``"partial_policy": "full_only"`` QM batches no longer
  stalls when periodic and nonperiodic structures wait in separate batches
  that can't fill. ALF submits them partly filled, as it does in active
  learning.
- Sequential QM batches and sampled frames passed by reference work with a
  custom labeler that uses a plain ``@python_app``. ALF looked for executors
  named after the letters of ``all``, and every such task failed.
- With ``label_storage_batch_size``, publishing a shard succeeds even when
  only some labels carry a ``molecule_id``. Missing IDs read as empty text.
  This also applies after a restart and when passing labels by reference,
  for example with
  ``{"label_storage_batch_size": 10, "data_by_reference": {"labels": true}}``.
- On Ctrl-C, ``SIGTERM`` or an error, ALF tries to save labels and training
  results completed since the last poll. It allows about 10 seconds to
  collect finished QM results. Check the shutdown message for the number
  of completed tasks whose results were lost.
- With ``retraining.counts`` set to ``"sampled"``, a trajectory with several
  selected frames counts once, when the last QM task finishes, even if
  some tasks failed or earlier frames were already stored. After a restart,
  a partially recovered trajectory does not count as complete.
- Species tracking skips a malformed frame and keeps counts and examples
  from other results. For new species, ``first_model`` records the sampling
  model's number, using the number in the molecule ID only as a fallback.
  Lowering ``species_tracking.common_fraction`` on restart updates
  ``common_species.xyz`` from saved examples.

Builders And Reaction Paths
^^^^^^^^^^^^^^^^^^^^^^^^^^^

- The polymer builder keeps stereocenters and double-bond geometries written
  next to an attachment point. It inverted some of these stereocenters, so a
  cellulose repeat unit built amylose, and a double bond written there, as in
  ``[*]/C=C/[*]``, ended the builder process without a message. Labels of
  such chains are right for the structures that were built. Units without
  this stereochemistry build the same boxes.
- RDKit seed preparation could stop when the reference angles conflicted
  with RDKit's distance bounds. If triangle smoothing fails, ALF expands
  the bounds to include the reference distances and retries. A distortion
  level with accepted frames can continue after an empty round, up to
  ``max_embedding_rounds``. For SMILES collections, ALF also retries once
  with random starting coordinates if RDKit embeds no reference. Ctrl-C
  stops preparation before a retry, though the current embedding call
  may finish first on POSIX.
- The reactive builder displaces every structure differently. It applied one
  fixed set of displacements, so each reaction gave the same few structures
  however often it was built. ``rattle_stdev_A`` sets their size, 0.001 Å by
  default as before. ``seed`` and the molecule ID set each random choice.
- The reactive and defect-crystal builders run on Parsl workers again. They
  relied on another module to load ``ase.io`` and ``ase.build``, so every
  task failed in a fresh worker while ``--test_builder`` passed.
- ``reactive_sampling`` starts its NEB band across a periodic boundary when
  that is the shorter way. An atom that crossed one was moved back through
  the whole cell. NEB also checks the reactant, not just the product and the
  images between them. Reactions without periodic boundaries keep their paths.
- ``batched_reactive_task`` names the end of a reaction whose atom positions
  are not finite. With some neighbor searches, the path failed with an
  unrelated indexing error.
- The defect-crystal builder searches the whole cell for interstitial sites.
  Its old grid used only the diagonal entries of the cell matrix, so it
  could miss sites in skewed or rotated cells. In a primitive fcc cell it
  put the interstitial on an atom. Discard such structures. The grid is
  unchanged for cells aligned with the coordinate axes.

PySCF, GPU4PySCF And PySEQM
^^^^^^^^^^^^^^^^^^^^^^^^^^^

- ``pyscf_task``, ``gpu4pyscf_excited_state_task`` and the coupled cluster
  calculator accept ``ecp``, PySCF's effective core potential, for
  molecules. ALF had no way to set one, so basis sets made for a potential,
  such as def2 from Rb on, ran without it. Check earlier labels of molecules
  with these elements. Runs that leave ``ecp`` out are unchanged.
- Excited states from ``pyscf_task`` on the CPU converge more reliably.
  ``tda_lindep`` defaults to ``1e-14`` there instead of ``1e-20``, which let
  rounding noise into PySCF's solver, so valid structures could run through
  every cycle and fail. The GPU default stays ``1e-20``.
- When reusing a PySCF or coupled-cluster ASE calculator at fixed geometry,
  changing the charge or spin multiplicity triggers a fresh calculation.
  Check labels from earlier runs that changed only the electronic state
  while reusing a calculator. The PySCF tasks reject malformed gradients
  and stress tensors. GPU4PySCF reports a preloaded multi-GPU backend as
  a device configuration error.
- On Apple Silicon, the ``pyscf`` and ``full`` extras exclude PySCF 2.15.1
  because its source distribution lacks a file required for the build.
- PySEQM checks each molecule's ``charge`` and ``mult`` before labeling.
  Use an integer charge and a positive integer multiplicity consistent
  with the electron count. Invalid metadata fails only that molecule,
  so the rest of the batch can proceed.
- ``pyseqm_task`` labels open-shell molecules with its default settings.
  ALF asked for Pulay DIIS, which PySEQM refuses for unrestricted solves, so
  every such label failed. ALF leaves the converger of these solves to
  PySEQM unless the configuration sets ``scf_converger``. Singlets are
  unchanged.

VASP And Quantum ESPRESSO
^^^^^^^^^^^^^^^^^^^^^^^^^

- ALF installs ASE below 3.30. With ASE 3.30.0, VASP labels fail for
  structures with a charge, even 0, or a multiplicity, and ``ispin: 2``
  without moments starts nonmagnetic. If you have 3.30.0, install 3.29.0
  and check spin-polarized VASP labels made with it.
- ``VASP_ase_calculator_task`` applies ``initial_magnetic_moments``. It
  ignored the setting without a warning, so magnetic structures started from
  VASP's defaults. A run whose configuration has it stops at a restart,
  because its stored labels were made without it. Remove the setting to
  continue the same way, or start a separate label directory to use it.
- ``VASP_ase_calculator_task`` starts each calculation in an empty directory
  and moves an earlier attempt to ``<molecule>.previous-N``. If VASP failed
  without an error status, the earlier attempt's ``OUTCAR`` was stored as the
  new label, even for another geometry with the same ID.
- With ``kpoint_spacing_A_inv``, ``VASP_ase_calculator_task`` labels molecules
  in a box at the Γ point, so one run can label them beside crystals and
  slabs. These structures failed.
- ``VASP_ase_calculator_task`` checks charged structures before starting
  VASP. A charged molecule needs a cubic box when ``ldipol`` is enabled.
  To disable the automatic correction, set ``molecule_dipole_correction``
  to ``false`` and omit ``ldipol`` from ``input``. For charged slabs from the
  surface builder, use a separate run with ``slab_dipole_correction`` set
  to ``false``.
- With Quantum ESPRESSO, a structure whose ``mult`` is 1 fails if
  ``input_data`` sets a nonzero ``tot_magnetization``, as other conflicts
  between a structure's state and ``input_data`` do. It ran with the
  configured magnetization, and its label was stored as a singlet. Relabel
  such structures.
- ASE cannot read the final energy of a Quantum ESPRESSO hybrid calculation.
  ALF rejects recognized hybrids such as ``"hse"`` in ``input_dft`` at startup.
  If only the output identifies the hybrid, the label fails after ``pw.x``
  runs. Use a functional without exact exchange.
- Quantum ESPRESSO's ``CONTROL`` and ``SYSTEM`` sections in ``input_data``
  work in any letter case. ALF dropped them unless they were lower case,
  without a warning, so settings such as ``tefield`` never reached ``pw.x``.
  A run whose configuration has an upper-case section stops at a restart,
  because its stored labels were made without it. Use a separate label
  directory.

Sampling And Uncertainty
^^^^^^^^^^^^^^^^^^^^^^^^

- Periodic sampling with TorchSim runs on AMD GPUs when ALCHEMI's kernels are
  installed, as recent TorchSim releases do on every machine. With
  ``neighbor_backend`` at ``"auto"``, ALF chose ALCHEMI's search, which needs
  an NVIDIA GPU, and stopped with ``Invalid device identifier``. MACE
  teachers, and MACE sampling with ``"torchsim"``, avoid it too. PyTorch builds
  for AMD GPUs refuse ``"alchemiops"`` when the model loads.
- Packed ``local_novelty_max`` could apply a bias force to a structure
  identical to a reference. ALF sums the radial descriptors in double
  precision. Tied nearest references share the gradient equally, independent
  of reference order and ``distance_block_size``. Scores near a cutoff can
  differ slightly from earlier runs.
- ASE discards incomplete results after a failed bias calculation. A retry
  at the same geometry recomputes the bias. A score at or below ``udd_bias_eps``
  adds zero force even when its gradient is undefined. Selected-state ASE
  rejects a single gradient vector supplied for a multi-atom structure.
- ALF checks ground-state NTK ``force_score``, ``force_probes`` and
  ``energy_score`` before launching workers. Use a positive probe count
  for projected forces. Excited-state HIPPYNN NTK checks the energy and
  force scales of all states at startup.
- The multi-trajectory sampler checks the fixed state or the full
  ``state_selection`` cycle against the built-in excited-state loader's
  ``properties_list`` at startup. This also works when the configuration
  names ``HippynnExcitedStateEnsemble`` directly.
- ALF rejects misplaced probe settings in ``MLMD_calculator_options``,
  including sampling window overrides. Move them to
  ``batched_calculator_options`` on a compatible loader.
- The single-structure MLMD and UDD tasks reject probe settings they would
  otherwise ignore. To score ensemble curvature, use ``mlmd_trajectories_task``
  with a compatible batched loader. ALF's ASE loaders and NeuroChem reject
  curvature terms at startup. Custom calculators can supply their own scores.
- The ensemble curvature helper requires a positive probe count and handles
  constant and linear energy terms with trainable parameters. A sampler
  probe count of zero still disables scoring.
- A custom uncertainty score can share a prefix with an ensemble curvature
  signal without requiring a second model. ALF still checks the member
  count for its own state and gap scores.
- ``check_evaluator`` returns packed observer scores alongside the signals
  from ``predict``, including state energies and gap spreads.
- Frame metadata reports each of ``Ecrit``, ``Fcrit`` and ``Fmcrit`` when
  its signal and cutoff are available. Omitting ``Escut`` used to clear both
  force flags, and omitting ``Fscut`` cleared the energy flag. Eligibility
  and ranking are unchanged.
- HIPPYNN NTK rejects unrecognized elements before they can be treated as
  padding. Prepared bases verify both checkpoint files on load, and models
  trained without force labels can supply forces for packed dynamics.
- A single-state energy-only ``NTKPackedEvaluator`` honors explicit force
  requests and preserves the adaptive energy row. Without a request or
  separate force diagnostics it continues to score energy only. ALF checks
  for these scores before starting a force-biased trajectory.
- Acquisition and UDD compute energy spreads from differences between
  members. When total energies nearly coincide on a large common offset,
  rounding their mean could push the spread above ``udd_bias_eps`` and
  apply a spurious bias force. To reproduce earlier trajectories affected
  by this rounding, use the ALF revision that generated them.
- Prepared packed HIPPYNN inference checks atomic numbers and periodicity
  together once per evaluation. The single-structure MLMD sampler accepts
  missing or null calculator options as an empty dictionary.
- Ensemble UDD keeps its signed weight convention. Use a negative
  ``udd_bias_weight`` for exploration. Earlier examples used a positive
  weight, which favors agreement.
- ALF rejects invalid UDD settings and checks for at least two members
  when using ensemble disagreement for acquisition or a nonzero bias.
  A zero weight also disables the bias when using gap-seeking.
- ALF stops at startup if ``topology_check`` has an option it doesn't know
  or an ``enabled`` other than ``true`` or ``false``. A misspelled
  ``enabled`` left the bond check off without a message, and ``"false"``
  turned it on. Runs with either mistake may have labeled broken molecules
  or skipped valid ones. ``topology_check`` limits and ``anomaly_check``
  settings are also checked at startup, not by each sampler task.
- With ``acquisition.strategy: "random"``, a trajectory whose predictions
  become infinite or NaN fails. The ASE engine and the single-structure
  sampler could send its broken geometry to QM. The other strategies and
  engines already stopped such trajectories.
- The single-structure sampler supports ``force_rms`` with ASE. ASE computes
  spreads and UDD in double precision to avoid spurious disagreement
  between identical single-precision predictions. ALF keeps the confining
  well separate from the list of ASE calculators so reusing the list
  cannot add the well as an ensemble member.
- HIPPYNN ensembles reject elements missing from a member's one-hot
  encoder. A zero-radius well now gives zero force at its origin.
- Frames chosen by ``cohort_top_k`` and by ``reactive_sampling`` keep a
  ``charge`` and ``mult`` set in ``atoms.info``. ALF dropped them, so a
  labeler that reads them there used its configured state instead: triplet
  O2 was labeled as a singlet. Check labels of charged or open-shell
  structures from builders or reaction files that set the state this way.
  States in ALF's metadata, where its own builders put them, were kept.

LAMMPS
^^^^^^

- LAMMPS runs with KOKKOS on several MPI ranks finish when a rank owns no
  atoms, as in a slab with vacuum. With HIPPYNN models of more than one
  interaction layer, that rank skipped an exchange the others waited for,
  and the run hung. This needs the HIPPYNN revision pinned by ``full``.
- LAMMPS ensembles count forces from pairs centered on ghost atoms once,
  including during uncertainty-driven dynamics. HIPPYNN versions that add
  these forces directly to ``data.f`` could cause a startup force mismatch
  or incorrect dynamics on CPUs without KOKKOS. HIPPYNN ``8edb99ad`` and
  earlier are unaffected. Rerun affected periodic or multi-rank
  trajectories with the updated ALF. LAMMPS's per-atom
  stress leaves these pairs out with every LAMMPS release; the global
  pressure includes them.
- The density schedule (``end_dens``) works with ``driver.engine: lammps``.
  Most trajectories stopped at the first check after the cell changed. The
  few that continued through a large compression used incomplete periodic
  images, so their forces were wrong. Rerun those.
- HIPPYNN models trained with ``electrostatics_flag`` run in periodic cells
  and on several MPI ranks with ``driver.engine: lammps``, without KOKKOS.
  ALF kept too few ghost atoms for their charges. The check at the start of
  each trajectory usually stopped these runs. Forces of trajectories that
  passed it were off by less than 1e-3 eV/Å on the starting structure.
  KOKKOS, which every GPU uses, can't run these models where there are ghost
  atoms. ALF says so, at startup if the configuration shows it, instead of
  reporting that LAMMPS and the evaluator load different models. A finite
  molecule on one rank still runs.
- When the standard deviation of member energies is at or below
  ``udd_bias_eps`` (default 1e-12 eV), LAMMPS sets the UDD force to zero
  and retains the bias energy. The initial model consistency check rejects
  nonfinite values.
- LAMMPS can load the ``lammps_model.pt`` that ``build_lammps_pickle``
  saves. Every load failed, and for models trained with
  ``electrostatics_flag`` the file left out the Coulomb energy. Rebuild the
  file for a trained member with ``hippynn_mliap_member`` from
  ``alframework.ml_interfaces.hippynn.mliap`` and ``torch.save``; the
  members themselves are unaffected. If LAMMPS's Python ML-IAP package is
  missing, training stops at the start rather than at the end.

Model Training And Checkpoints
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

- Excited-state HIPPYNN computes gaps for ``"gap_stratified"`` splits before
  rounding stored energies to model precision. Rounding first could make
  distinct gaps tie and skew the validation and test sets. A new split can
  differ even with the same seed. Restore the checkpoint to reuse the saved
  split. Random splitting is unchanged.
- ALF loads HIPPYNN models that predict charges, including those trained with
  ``electrostatics_flag``, when a newer HIPPYNN than the one that saved them
  is installed. HIPPYNN's charge layer has since gained inputs, and it can't
  run the older models by itself. ALF adds the inputs on loading and keeps
  the weights and predictions. Refit prepared NTK bases for these models. To
  load a checkpoint in your own scripts, use ``load_checkpoint`` from
  ``alframework.ml_interfaces.hippynn.compat``.
- Ground-state HIPPYNN training reads shards where only some groups have
  ``topology_atom_ids``.
- When fine-tuning a ground-state HIPPYNN checkpoint, ALF uses the
  ``energy_key`` and ``force_key`` columns chosen in ``fine_tune`` even when
  the original model's columns are also present. Check which targets
  earlier copies used and retrain any that used the wrong reference method.
- HIPPYNN training and HIPPYNN, MACE and UMA fine-tuning try to keep every
  element in each copy's training set. If a rare element appears only in
  held-out frames, ALF moves or swaps a frame into training. If this
  would empty a split or leave another element uncovered, ALF warns and
  continues. The missing atomic energy can cause large disagreements
  between copies. Label more structures containing that element and retrain.
- HIPPYNN members trained with ``gpus_per_member`` above 1 train until
  ``max_epochs`` or until they stop improving, as on one GPU. They stopped
  after ``termination_patience`` + 1 epochs even while still improving, or
  56 epochs with the defaults. Retrain members whose
  ``training_summary.json`` shows that number of epochs.
- A batch that a HIPPYNN model already fits exactly no longer makes its
  parameters NaN. The derivative of a root mean square error is infinite at
  zero. This happened most easily with one structure in the last batch and
  large total energies, which single precision rounds to steps of about
  1e-3 eV, and ALF kept the best model from before it. Other losses are
  unchanged. A fine-tuned copy keeps the loss its source model was saved
  with, so sources trained by an earlier ALF can still show this.
- With ``compile_networks``, a new batch size no longer compiles HIPPYNN
  networks again. HIPPYNN can time two orders of summation for each batch
  size, and switching between them could trigger another compilation.
  Predictions are unaffected.
- MACE arguments in ``fine_tune.mace_options`` that need a value of true or
  false, such as ``foundation_model_elements`` and ``pin_memory``, accept
  JSON ``true`` and ``false``. ``true`` stopped training, and ``false`` was
  ignored. ``amsgrad: false``, which MACE can't do, is refused. At startup,
  ALF also checks the labels of a ``replay_file`` and, where MACE is
  installed, the names and values in ``mace_options``.
- A HIPPYNN copy whose fine-tuning diverged to NaN parameters counts as
  failed. It counted as complete, and its round's model was used.
- Fine-tuning a HIPPYNN model trained with ``electrostatics_flag`` accepts
  ``"E0s": "average"``, which previously stopped with a ``KeyError``. The
  fit compares the labels with the model's total energy, including its
  Coulomb energy.
- Prepared NTK bases for these models load reliably. ALF could refuse a
  matching basis because the order of the model's two networks varied
  between loads. If ALF still refuses one, prepare it again with a new
  ``--basis-file``. Scores from bases that loaded are unaffected.

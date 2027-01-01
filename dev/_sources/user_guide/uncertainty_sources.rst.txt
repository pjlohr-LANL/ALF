Uncertainty Sources
===================

By default, acquisition measures how much the ensemble members disagree on
energies and forces. You can also select frames by disagreement on curvature,
a model's own uncertainty, local-environment novelty, or the neural tangent
kernel (NTK) of one model. Each enters acquisition as a
:ref:`named term with its own cutoff <acquisition-named-terms>`.

.. _ensemble-curvature:

Ensemble Curvature
------------------

Two models can predict the same force at a geometry and disagree on how
quickly that force changes nearby. To find these frames, compare the
members' projected Hessians. An ensemble trained on energies and forces
is sufficient. Scoring needs no Hessian labels, QM calls or NTK basis.
The QM configuration still determines which labels a selected frame receives.

For the multi-trajectory sampler (``mlmd_trajectories_task``), use the
batched ground-state HIPPYNN loader with at least two members and a packed
engine such as TorchSim. The single-structure MLMD and UDD tasks reject
probe settings even when you only want to record scores. ALF's ASE ensemble
loaders and NeuroChem do not supply these scores. A custom ASE calculator
can report its own scores through ``alf_uncertainty``.

Put the probe settings in ``batched_calculator_options``. They apply to
every sampling window. This sampler fragment selects a frame when either
the force spread or the curvature score passes its cutoff.
For a model with several states, see :ref:`excited-ensemble-curvature`.

.. code-block:: json

   {
     "driver": {"engine": "torchsim"},
     "batched_calculator": "alframework.ml_interfaces.hippynn.load_hippynn_batched_ensemble",
     "batched_calculator_options": {"hessian_probes": 8},
     "Fscut": 0.1,
     "acquisition": {
       "strategy": "largest",
       "terms": {"curvature": {"uncertainty": "ensemble_hvp_rms", "cutoff": 10.0}},
       "eligibility": ["force_max", "curvature"]
     }
   }

Keep a force term beside curvature. The curvature scores average over every
atom, so in a large structure one badly described bond barely changes them.
``force_max`` reads the largest spread of any force component and can still
find that frame. The two also answer different questions. The force spread is
the more direct guide to force errors. Curvature adds frames whose vibrations
or restoring forces are uncertain.

Both cutoffs are illustrative: ``force_max`` passes above three times
``Fscut`` (see :doc:`acquisition`), here 0.3 eV/Å, and curvature above
10 eV/Å². Don't reuse a force cutoff for curvature. Stretching a covalent bond
has a force constant of tens of eV/Å², so the members can differ by several
eV/Å² where their forces nearly agree. Compare scores with errors on held-out
frames before choosing a cutoff. Members can agree and still be wrong.

What The Scores Measure
~~~~~~~~~~~~~~~~~~~~~~~

For N atoms at fixed cell, the energy Hessian H has 3N rows and 3N columns.
Entry :math:`H_{ij} = -\partial F_i / \partial x_j` measures how force
component i responds to a displacement of coordinate j. A probe along a
single Cartesian axis reads one column. A general direction v combines
columns into a Hessian-vector product,
:math:`(Hv)_i = \sum_j H_{ij} v_j`. This includes couplings between atoms.

At each acquisition check, every member and target uses the **same** directions.
Different directions would produce apparent disagreement even for identical
models. ALF takes the population variance across members for each signed
product component, then averages over directions and components.

- ``ensemble_hvp_rms`` is the square root of that mean variance. It measures
  disagreement per product component. Try it first when comparing structures
  of different sizes with mostly local interactions.
- ``ensemble_hessian`` estimates the root mean square spread per Hessian element.
  It equals ``ensemble_hvp_rms`` divided by √(3N), where N counts real atoms.

For energies, both scores have units of eV/Å². They rank equal-sized frames identically
and need different cutoffs. A high score measures disagreement and gives
no information about the sign of the curvature. Scoring leaves the forces
used for MD unchanged.

With ``top_k``, curvature can rank the frames in a cohort. With ``fps``, it
can filter candidates before farthest-point sampling chooses among them by
pair-distance diversity. This selector requires nonperiodic molecules of
one composition. Ensemble scores provide no update rows for ``adaptive_ntk``.

.. _excited-ensemble-curvature:

State And Gap Curvature
~~~~~~~~~~~~~~~~~~~~~~~

With ``load_hippynn_excited_state_ensemble``, scoring is off by default.
To enable it, set a positive ``hessian_probes`` count and list distinct
``hessian_targets``. The multi-trajectory sampler can use the ASE, TorchSim
or ALCHEMI engine to score each target at acquisition checks, independently
of the state driving the trajectory.

This sampler fragment selects a frame when either the force spread on the
propagated state or the curvature score of the gap passes its cutoff.
The returned frame also carries scores for half the squared gap. To track a
score's maximum over the trajectory, name it in ``acquisition.terms``.
Leave it out of ``eligibility`` if it should never trigger selection.

.. code-block:: json

   {
     "model_mode": "excited_state",
     "state_selection": {"mode": "fixed", "state": 1},
     "driver": {"strategy": "batched", "engine": "torchsim"},
     "batching": {"batch_size": 32},
     "batched_calculator": "alframework.ml_interfaces.hippynn.load_hippynn_excited_state_ensemble",
     "batched_calculator_options": {
       "properties_list": {
         "E0": ["E0", "system", 1.0], "F0": ["F0", "atomic", 1.0],
         "E1": ["E1", "system", 1.0], "F1": ["F1", "atomic", 1.0],
         "E2": ["E2", "system", 1.0], "F2": ["F2", "atomic", 1.0]
       },
       "hessian_probes": 8,
       "hessian_targets": ["dE12", "half_squared_dE12"]
     },
     "Fscut": 0.1,
     "acquisition": {
       "strategy": "largest",
       "terms": {"gap_curvature": {"uncertainty": "ensemble_hvp_rms_dE12", "cutoff": 10.0}},
       "eligibility": ["force_max", "gap_curvature"]
     }
   }

The example uses eight orthogonal probes by default. For independent
Gaussian probes, add ``"hessian_probe_method": "gaussian"`` alongside
``hessian_probes``. All members and targets share the same directions.
See `Choosing Directions`_ for the seed and how the probe count affects accuracy.

Append the target name to either score, for example ``ensemble_hessian_E1``
or ``ensemble_hvp_rms_dE12``. Use the state names in ``properties_list``.
For a pair, put the lower state index first and follow the gap naming
rules in :doc:`excited_states` (for example, ``dE0_10``). Each member
computes its own gap from its energies before ALF compares products.
No gap label is required. For each state involved, the force must be the
negative gradient of its energy and both must use the same conversion factor.

- ``E1`` measures disagreement in the curvature of state 1, in eV/Å².
- ``dE12`` uses the curvature of Δ = E₂ − E₁, also in eV/Å².
- ``half_squared_dE12`` uses the curvature of Δ²/2, in **eV²/Å²**.
  To express either score for Δ², multiply it by two.

The example uses a force threshold of 0.3 eV/Å (three times ``Fscut``) and
a gap curvature threshold of 10 eV/Å². Calibrate a cutoff for each target.

Near a crossing, state and gap curvatures can grow as the gap closes.
The half-squared gap can remain smooth for an isolated pair. Its Hessian is
:math:`g g^\mathsf{T} + \Delta (H_2 - H_1)`, with :math:`g = F_1 - F_2`.
If members predict similar gaps and agree on the first term, a large gap
can amplify disagreement in gap curvature. Use ``dE12`` to compare frames
over a wide range of gaps. The half-squared gap is useful for frames that
already have small gaps, such as those from gap-seeking dynamics
(see :doc:`excited_states`).

At a zero of a smooth predicted gap only the first term remains, so the
Hessian has rank at most one. A score alone cannot identify a conical
intersection. ALF does not track state identity or mask small gaps.

Choosing Directions
~~~~~~~~~~~~~~~~~~~

Set ``batched_calculator_options.hessian_probes`` to a positive count to
enable both scores. They use the same products. The default count of zero
disables scoring. Set ``hessian_probe_method`` in the same options block
to choose the directions.

- ``"orthogonal"`` (default) uses mutually perpendicular directions of length
  √(3N). Below 3N probes, ALF orthogonalizes Gaussian draws with a QR
  factorization on the CPU. This usually reduces sampling noise. At 3N or
  more probes, ALF uses each scaled Cartesian axis once. The spread is then
  exact up to numerical precision and independent of the seed.
- ``"gaussian"`` draws each component independently from a standard normal
  distribution. The lengths vary and directions can overlap. ALF draws
  them in blocks without a QR factorization and uses the entire count even
  above 3N. To reproduce a Gaussian run, keep the same count and seed.

Both methods give each coordinate the same weight on average.
For a member's deviation :math:`A = H_m - \bar H` from the mean Hessian,
the expected squared response :math:`\mathbb{E}\lVert Av\rVert^2 = \sum_{ij} A_{ij}^2`
counts every entry, including off-diagonal terms. Averaging over a complete
orthogonal basis gives this sum exactly.

``hessian_probe_seed``, in the same options block, defaults to zero and
accepts integers from 0 through 2⁶³ − 1. Frames of the same size reuse the
same directions for a given method, count and seed, including after a batch split.
With a partial set of directions, check whether the selected frames change
across seeds. Increase the count if rankings are sensitive to seed, atom
ordering or orientation.

The sampler's directions are independent of the :ref:`Hessian label settings
<hessian-probe-settings>`. For ground-state runs with projected QM labels, set
``hessian_probes.count`` in the QM file for the number of products to
store. The training and scoring counts can differ.

Each direction costs a product per member and target, so one check can take
as long as many MD steps. Request only the targets you need.
``Ncheck`` sets the number of steps between checks. Raise it, or lower the
probe count, if scoring dominates the sampling time.

ALF processes one member at a time in blocks of up to 16 directions
without storing full Hessians. It uses plain PyTorch kernels for the
second derivatives.

For the ground-state loader, leave ``compile_networks`` off. The selected
forces must be the negative gradient of the selected energy. If the
checkpoint has a custom force output, set ``force_key`` to ``null`` only if
you also want to use the energy gradient for propagation.

.. _acquisition-own-uncertainty:

A Model's Own Uncertainty
-------------------------

An ensemble's spread is one measure of uncertainty. A model can also report
uncertainty of its own, as one number per structure: from MC dropout, an evidential
or mean-variance head, last-layer, Laplace or Gaussian-process variance, a neural
tangent kernel, a distance in its latent space to the training data, or a committee
of different architectures.

**What the model reports.** A batched evaluator (``batched_calculator``) adds
``"uncertainty"`` to what ``predict`` returns: one dict of named numbers per structure.
From ``evaluate``, which the packed engines call, it sets ``last_uncertainty`` to the
same list. An ASE calculator (``ase_calculator``) puts the dict in
``results["alf_uncertainty"]``; an ensemble of calculators averages what its members
report. Each value is one number per structure, so reduce per-atom values first, for
example to their maximum. See :mod:`alframework.ml_interfaces.ensemble_inference`.

**Atom scores.** For diagnostics, the calculator can also report
``results["alf_atomic_uncertainty"]``, a mapping from score name to a finite,
nonnegative array with one value per atom in input order. A batched evaluator
uses ``"atomic_uncertainty"`` from ``predict`` or ``last_atomic_uncertainty``
after ``evaluate``, as a list of mappings in structure order. Supply arrays
on the host and use an empty mapping for any structure with no atom scores.
ASE ensembles average each named array over the members that report it.

Packed providers with expensive scoring can instead define
``observe_uncertainty(numbers, positions, cell, pbc)``. ALF calls it with the
current device tensors of one structure at an acquisition check. Return a
mapping with optional ``uncertainty`` and ``atomic_uncertainty`` mappings for
that structure. Use distinct names for any scores also returned from
``evaluate``.

To score the active structures together, a packed evaluator can instead implement
``observe_uncertainty_batch(numbers, positions, cells, pbc, counts, energies, forces)``.
The inputs use the same packed geometry as ``evaluate``, with unbiased energies
and forces on the engine device. Return one observation mapping per structure in
the same order. This hook takes precedence if both observation hooks are present.

A packed evaluator or ASE calculator can also bias the dynamics with its scores. See
:ref:`samplers-udd-model-signal` for the sampler settings and
:ref:`extending-models` for the method it needs.

A provider can expose multiple scores, for example:

.. code-block:: python

   self.results["alf_atomic_uncertainty"] = {
       "force_spread": force_spread_by_atom,
       "embedding_distance": embedding_distance_by_atom,
   }
   self.results["alf_uncertainty"] = {
       "force_spread_max": float(max(force_spread_by_atom)),
       "embedding_distance_max": float(max(embedding_distance_by_atom)),
   }

Configure each scalar reduction you want to use as an acquisition term.
For ground-state MLMD, selected frames carry the score arrays under
``atomic_uncertainty`` in their sampling metadata. With cohort selection, each
retained candidate carries its own arrays and the selected frame inherits them.
Enable the sampling metadata writer to keep these records on disk.

Try the :download:`two-source CPU replay <../../../examples/atom_resolved_uncertainty/replay.py>`
from the repository root. The two score sources trigger independently on
synthetic structures.

.. code-block:: sh

   python -m pip install -e .
   python examples/atom_resolved_uncertainty/replay.py

To use these values, name them as acquisition terms; see :ref:`acquisition-named-terms`.

.. _uncertainty-local-novelty:

Local Environment Novelty
-------------------------

Local novelty compares each atom's element-resolved radial descriptor with
reference environments of the same element. It reports the nearest distance
as ``local_novelty`` for each atom and ``local_novelty_max`` for the frame.
It needs geometry and an ASE-readable reference file containing structures from
the potential's training data. Include every element the model will sample.
The score is dimensionless and describes radial novelty. Choose a cutoff using
held-out QM force errors for the potential in use.

For TorchSim or ALCHEMI, wrap any single-member packed potential with the
loader below. It uses TorchSim's device neighbor search and scores at
acquisition checks. The example uses a HIPPYNN loader for the underlying
potential. Preserve any options for that loader under ``base_options``.

.. code-block:: json

   {
     "batched_calculator": "alframework.samplers.local_novelty.load_local_novelty_batched",
     "batched_calculator_options": {
       "base_loader": "alframework.ml_interfaces.hippynn.load_hippynn_batched_ensemble",
       "reference_path": "/path/to/training-reference.xyz",
       "cutoff": 5.0,
       "radial_bins": 12
     },
     "acquisition": {
       "terms": {"novel": {"uncertainty": "local_novelty_max", "cutoff": 0.2}},
       "eligibility": ["novel"],
       "strategy": "largest"
     }
   }

``batched_calculator_options.cutoff`` is the descriptor radius in Å, and the
acquisition cutoff of 0.2 is illustrative. Packed periodic cells must have three
linearly independent cell vectors. Reference comparisons run in blocks to bound
temporary GPU memory. Start with a representative reference subset, since scoring
time and reference storage grow with the number of reference environments.

For ASE, a custom ``ase_calculator`` loader can return a list with one
``LocalNoveltyCalculator(base_calculator, novelty)``. Build ``novelty`` with
``LocalEnvironmentNovelty(reference_structures, device=device)`` from
``alframework.samplers.local_novelty``. The ASE wrapper uses the same radial
descriptor and nearest-reference scoring with ASE's neighbor search.

To steer dynamics toward unfamiliar environments, set ``udd_bias_signal``
to ``local_novelty_max`` and use a negative weight in eV. Both wrappers
then compute the score and its gradient at every step. An exact match
with a reference contributes zero gradient. Equidistant nearest references
share the gradient equally across all comparison blocks. You can tune
``distance_block_size`` (default 1024) to limit memory without giving
later blocks more weight. See :ref:`samplers-udd-model-signal`.

.. _uncertainty-ntk:

Neural Tangent Kernel
---------------------

To choose frames by curvature uncertainty, you can start with a model trained
on energies and forces. See :ref:`hessian-workflows` for a worked example and
:ref:`hessian-probe-settings` for the settings at each stage.

These loaders give a ready NTK for a model trained or fine-tuned by ALF. Use one as
the sampler's ``batched_calculator``:

.. list-table::
   :header-rows: 1
   :widths: 22 44 34

   * - Model
     - ``batched_calculator``
     - Setup
   * - HIPPYNN, ground state
     - ``alframework.ml_interfaces.hippynn.ntk_basis.load_hippynn_ground_state_ntk``
     - Prepare a basis after training; see :ref:`prepared-ground-state-hippynn-force-ntk`.
   * - HIPPYNN, excited states
     - ``alframework.ml_interfaces.hippynn.ntk.load_hippynn_excited_state_ntk``
     - Fits on first load; see :doc:`excited_states`.
   * - MACE fine-tuned by ALF
     - ``alframework.ml_interfaces.ntk.mace.load_mace_ntk``
     - ``fine_tune.ntk``; see :doc:`fine_tuning_mace`.
   * - UMA fine-tuned by ALF
     - ``alframework.ml_interfaces.ntk.uma.load_uma_ntk``
     - ``fine_tune.ntk``; see :doc:`fine_tuning_uma`.
   * - Any other model
     - A loader of your own
     - Fit an estimator with an adapter, as described below.

The optional ``alframework.ml_interfaces.ntk`` package estimates the uncertainty of one frozen
potential. It linearizes the model in its weights and fits a posterior on the training geometries; see
:ref:`ntk-how-it-works`. The score of any quantity that is linear in the energies is its posterior standard deviation. Those
quantities are energies, forces, Hessian-vector products, and energy gaps. Adapters connect models:

- ``alframework.ml_interfaces.hippynn.ntk`` takes HIPPYNN graphs, molecular or periodic (with a
  ``CellNode`` input), with one ``[batch, 1]`` energy output per state.
- ``alframework.ml_interfaces.ntk.mace`` takes MACE models, molecular or periodic. It needs
  ``mace-torch``.
- ``alframework.ml_interfaces.ntk.uma`` takes UMA models fine-tuned by ALF, molecular or periodic. It
  needs ``fairchem-core``.

The posterior covers the model's trainable parameters. For a model fine-tuned with frozen layers or LoRA,
the frozen parameters stay out, and the training geometries are the fine-tuning data. The MACE adapter
also takes ``parameters="all"``, or a function of each parameter's name.

In your ``ase_calculator`` loader, load the model and the geometries that supplied its training labels,
fit one estimator, and return a list containing its calculator:

.. code-block:: python

   from alframework.ml_interfaces.hippynn.ntk import (
       EnergyForceNTK, NTKASECalculator, NTKPackedEvaluator,
   )

   estimator = EnergyForceNTK(energy_graph, training_atoms,
                              energy_scale=0.1, force_scale=1.0, seed=7,
                              device=device)
   calculators = [NTKASECalculator(estimator, hessian_probes=4)]

For a MACE copy fine-tuned by ALF, ``fine_tune.ntk`` fits the basis for you; see
:doc:`fine_tuning_mace`. For another MACE model, use
``NTKEstimator(MACENTKAdapter.from_checkpoint(path, device=device), training_atoms, ...)``
from ``alframework.ml_interfaces.ntk``. The estimator always fits energy rows.
Supply ``force_scale`` in eV/Å to include force rows. To include Hessian rows,
supply ``hessian_scale`` in eV/Å² and identify the labels on the training geometries.
Use the model's validation RMSE for each scale, with total energy in eV.

For a full Hessian, set ``atoms.info["hessian"] = True``. For projected labels,
put the stored directions in ``atoms.info["hessian_probes"]`` in ``[k, N, 3]``
order. Swap the first two axes of the per-frame ``[N, k, 3]`` array from an ALF
shard. One basis accepts one Hessian label form and, for projections, one
probe count. Prepare separate bases for incompatible labels. An older basis
with Hessian rows but no recorded label form can still score frames. Refit
it before using :ref:`adaptive-ntk-selection`.

Fit a new estimator after retraining the model. Pass the ``device`` argument supplied by ALF to the loader.
The estimator defaults to float64 on CPU and float32 on GPU. Use ``dtype=torch.float64`` to request
double precision on CUDA or ROCm; MPS uses float32. HIPPYNN scoring switches to plain-PyTorch
message-passing kernels and then restores the active ones, so MD forces can keep using Triton.
Recalibrate cutoffs for the deployed model and precision.

For HIPPYNN, supply real atoms only. ALF checks atomic numbers against the
graph's one-hot encoders before inserting any padding. Custom encoders must
check their own element sets. Use nonperiodic structures with a molecular
graph and fully periodic cells with a periodic graph. The prepared ground-state
loader checks both the elements and the boundary conditions once per packed
evaluation.

For TorchSim or ALCHEMI, return ``NTKPackedEvaluator(estimator)`` from a ``batched_calculator``
loader. It computes ordinary batched energies and forces at each step, and NTK scores only at
acquisition checks. The graph and sketch use the estimator's precision; the engines keep their
integration precision. Use TorchSim for ROCm, TorchSim or ALCHEMI for NVIDIA CUDA, and ASE for Apple MPS.

The following options select the scores for ``NTKASECalculator`` and the
generic ``NTKPackedEvaluator``. The :ref:`prepared-ground-state-hippynn-force-ntk`
loader has its own ``force_score`` setting.

.. list-table::
   :header-rows: 1
   :widths: 30 25 45

   * - Option
     - Reports
     - Meaning and cost
   * - always
     - ``ntk_energy``
     - Energy standard deviation in eV. Periodic cells also report ``ntk_energy_per_atom``
       except in the generic packed evaluator's adaptive energy report.
   * - ``forces=True``
     - ``ntk_force_max``, ``ntk_force_rms``, ``ntk_force`` (per atom)
     - Exact scores from every force component's row: 3N rows.
   * - ``force_probes=k`` with k > 0
     - ``ntk_force_rms``
     - The RMS force-component uncertainty from k random projections wᵀF, using E‖δF‖² = E[(wᵀδF)²]: k rows.
   * - ``hessian_probes=k`` with k > 0
     - ``ntk_hessian``, ``ntk_hvp_rms``
     - RMS uncertainty per Hessian element and per component of the Hessian-vector product H·v, both in
       eV/Å². Both estimates share k rows from k projections uᵀHv, without forming the full Hessian.
       See :ref:`ntk-curvature-scores`.
   * - ``hvp_probes=k``
     - ``ntk_hvp`` (per atom)
     - Per-atom uncertainty from k Hessian-vector products, at 3N rows per probe.
       The generic packed evaluator skips this diagnostic for a single-state,
       energy-only basis.

Use ``forces=True`` for exact RMS, the maximum, and per-atom force scores
in eV/Å. A positive ``force_probes`` count alone selects projected RMS.
Explicit ``forces=True`` takes precedence over probes. With ``forces=False``
and no probes, ALF skips force uncertainty. Physical forces are available
in all cases.

With both force options omitted, ``score``, ``predict`` and ``NTKASECalculator``
use exact force rows. The generic packed evaluator follows this default
except for a single-state basis fitted only on energies. In that case,
``NTKPackedEvaluator(estimator)`` reports energy uncertainty and the energy
row for :ref:`adaptive-ntk-selection`. To request projected RMS from the
same basis, use ``NTKPackedEvaluator(estimator, force_probes=8)``. The
energy row and the force scores share one derivative pass. Only the energy
row contributes to the adaptive update.

To take force scores from a separate force-fitted estimator, pass it as
``force_diagnostics``. It must use the same model, device and precision.
It supplies exact scores by default and honors the same force options.
The energy uncertainty, energy row and any ``hessian_probes`` scores come from
the energy basis.

A model with several states adds the state name to each score (``ntk_energy_E1``, ``ntk_hessian_E1``).
It reports adjacent gaps by default. To score specific pairs, give ``gap_pairs`` to ``predict`` or in
``batched_calculator_options.scores``. For example, ``{"gap_pairs": [[1, 2], [1, 3]], "forces": false}``
reports ``ntk_dE12`` and ``ntk_dE13`` for a four-state model. An ``NTKASECalculator`` can bias the dynamics
with the gaps it reports. An ``NTKPackedEvaluator`` can bias with any state pair independently of the
pairs requested for acquisition.

The ``ntk_near_crossing_E1`` flag still uses
adjacent gaps. It is 1.0 when a predicted gap
next to that state is below ``crossing_gap_eV``, an option of the calculator and evaluator (default
0.1 eV). Adiabatic energies are not smooth where states cross. Their Hessians and Hessian scores grow
like 1/gap there, so don't use per-state Hessian scores inside that window. The gap scores stay
meaningful through a crossing.

``predict(atoms, **options)`` returns the same scores as tensors, and
``predict_energy_forces(atoms)`` returns the force-component scores. For example, configure a force
trigger with ``"terms": {"force_ntk": {"uncertainty": "ntk_force_max", "cutoff": 0.2}}``,
``"eligibility": ["force_ntk"]`` and ``"strategy": "largest"`` inside ``acquisition``. The cutoff is
illustrative. Choose thresholds using independent reference energies, forces, or Hessians, and check them
on held-out structures.

Rows come from forward-mode differentiation (``torch.func``), which costs about one evaluation per sketch
dimension whatever the atom count, or from batched reverse mode, which costs about one backward pass per
row. HIPPYNN uses forward mode when it has many rows to compute. MACE uses reverse mode, because MACE's
forward pass can't run inside ``torch.func``.

The :download:`NTK replay example <../../../examples/atom_resolved_uncertainty/ntk_replay.py>`
generates an analytic bond dataset in memory, trains HIP-NN from scratch, and
compares standalone scores with ALF replay on six held-out structures. It
also runs two short trajectories and checks the saved atom scores at the
selected geometries. Run these checks from the repository root after
installing PyTorch and HIPPYNN.

.. code-block:: sh

   python examples/atom_resolved_uncertainty/ntk_replay.py
   PYTORCH_ENABLE_MPS_FALLBACK=0 python examples/atom_resolved_uncertainty/ntk_replay.py --device mps

For a native GPU run on Linux, use a PyTorch build for the target
hardware and install ALF's ``torchsim`` extra, plus ``alchemi`` for NVIDIA
ALCHEMI checks. PyTorch uses the device spelling ``cuda`` for both CUDA and
ROCm. Run the first two commands on NVIDIA and AMD, and the third on NVIDIA.

.. code-block:: sh

   ALF_TEST_NTK_DEVICE=cuda:0 python -m pytest tests/test_ntk.py -k hippynn
   python examples/atom_resolved_uncertainty/ntk_replay.py --device cuda:0 --engine torchsim
   python examples/atom_resolved_uncertainty/ntk_replay.py --device cuda:0 --engine alchemi

.. _ntk-curvature-scores:

Curvature Scores
~~~~~~~~~~~~~~~~

The NTK estimates curvature uncertainty from one model. For an ensemble,
choose one member and prepare its basis. To measure disagreement across
members instead, use :ref:`ensemble-curvature` with the ensemble loader.

Set ``batched_calculator_options.hessian_probes`` to a positive integer
to get two estimates of curvature uncertainty from the same projections.
Both scores use eV/Å². For a frame with N atoms,

* ``ntk_hessian`` takes the square root of the mean variance over the
  (3N)² Hessian elements.
* ``ntk_hvp_rms`` takes the square root of the mean variance over the 3N
  components of H·v for a standard Gaussian direction v.

``ntk_hvp_rms`` equals √(3N) times ``ntk_hessian``. The scores rank frames
the same way at fixed atom count, but their cutoffs differ. Across sizes,
``ntk_hvp_rms`` can help when most distant pairs have negligible interactions.
Calibrate the cutoff for the score you use. See :ref:`water-curvature-score`
for a sampler configuration and :ref:`adaptive-ntk-selection` for the
corresponding variances in eV²/Å⁴.

.. _hessian-probe-settings:

Hessian Probe Settings
~~~~~~~~~~~~~~~~~~~~~~

A probe is a direction in the atoms' Cartesian coordinates. Each stage
has its own count. Changing a sampler count leaves the stored labels and
trained model unchanged.

.. list-table::
   :header-rows: 1
   :widths: 21 33 46

   * - Stage
     - Setting
     - Default and purpose
   * - QM labeling
     - ``hessian_probes.count`` in the QM file
     - Required for projected labels. Store that many products and directions
       per frame. Omit the block for a full Hessian.
   * - HIPPYNN training
     - ``hessian_random_probes`` in the ML file or inside ``fine_tune``
     - 1 new direction per frame and evaluation for a full Hessian. With
       projected labels, training uses all the stored directions.
   * - Fitting a basis
     - ``hessian_fit_probes`` in the Python ``NTKEstimator`` constructor
     - 4 random directions per full matrix when fitting Hessian rows.
       Projected labels use the stored directions.
   * - Scoring a frame with a HIPPYNN ensemble
     - ``hessian_probes`` in ``batched_calculator_options``
     - 0. A positive count enables :ref:`ensemble curvature <ensemble-curvature>`
       with orthogonal probes by default. Set ``hessian_probe_method`` to
       ``"gaussian"`` for independent draws. For excited states, also set
       ``hessian_targets``.
   * - Scoring a frame with the NTK
     - ``hessian_probes`` in ``batched_calculator_options``
     - 0. Set a positive integer to report both NTK curvature scores.
   * - Updating after a pick
     - ``pick_hessian_probes`` in ``batched_calculator_options``
     - 8 projections per adaptive pick for a basis with Hessian rows.
       These can also rank candidates when the scoring count is zero.

For per-atom diagnostics, see the ``hvp_probes`` score option above. The
``hvp_probes`` dataset holds the directions used for QM labeling.

.. _ntk-how-it-works:

How The NTK Works
~~~~~~~~~~~~~~~~~

**Rows.** Near its trained weights θ, the model is close to linear in a small
weight change δ: E(x, θ + δ) ≈ E(x, θ) + jᵀδ, where j = ∂E/∂θ is the energy row
of structure x. Every quantity that is linear in the energy has a row of its own,
its derivative with respect to the weights: each force component, a Hessian
projection uᵀHw, a Hessian-vector product, and an energy gap. The inner product
of two structures' energy rows is the `neural tangent kernel
<https://arxiv.org/abs/1806.07572>`__ (Jacot, Gabriel and Hongler).

**Posterior.** Each training geometry contributes the rows selected for the
basis. A model trained on energies, forces and Hessians can use an energy-only
basis, for example. Each included row r has an observation scale s. The rows form the
information matrix A = Σ r rᵀ / s². The posterior variance of a quantity with row
q is λ qᵀ(A + λI)⁻¹q. The ridge λ is ``ridge_factor`` times the mean diagonal of
A, so it follows the size of the training rows. With a small ridge, the variance
is close to the squared distance of q from the span of the training rows: a
quantity is uncertain when its row points in weight directions that the training
data leave unconstrained.

The scales act as observation noise. A smaller scale gives a row more
weight. Use validation RMSE as a starting point for each scale. When the
basis includes forces, a frame's 3N force rows usually constrain many
more directions than its single energy row.

**Sketch.** A model has far more weights than there are rows. Each row is
projected onto ``sketch_dim`` random directions in weight space before it enters
A, so A is a ``sketch_dim`` × ``sketch_dim`` matrix whatever the model's size.
The sketch width bounds how many independent directions the posterior can
resolve.

**Probes.** Scoring every force component takes 3N rows, and the full Hessian
has 9N² elements. Random Gaussian projections estimate the total uncertainty
from a few rows. For a force error δF and a Gaussian vector w,
E[(wᵀδF)²] = ‖δF‖². For a Hessian error δH and independent Gaussian vectors u
and v, E[(uᵀδHv)²] = ‖δH‖²_F. This is `Hutchinson's trace estimator
<https://doi.org/10.1080/03610918908812806>`__. ``force_probes`` and
``hessian_probes`` set the number of rows.

**Choosing a batch.** The variance depends on which rows a frame's labels would
add, not on the label values. A selector can therefore add a chosen frame's rows
to A before any label exists and score the remaining frames again. A frame that
repeats what a chosen frame supplies loses score, so the batch covers different
uncertain directions. The ``adaptive_ntk`` selector works this way, as does
`AdaptNTK <https://arxiv.org/abs/2609.00488>`__; see
:ref:`adaptive-ntk-selection`. `Holzmüller et al.
<https://arxiv.org/abs/2203.09410>`__ compare batch selection methods built on
these gradient kernels.

**Scores and choices.** A score measures uncertainty in a quantity. A choice
adds the rows a refit with that frame would include. With
``hessian_probes``, a selector can rank frames by Hessian
uncertainty while each choice adds only its energy and force rows. A chosen
frame then lowers the Hessian scores of other frames only as far as its energy
and force labels constrain the same weights.

For a basis fitted with Hessian rows, a choice also adds m projections uᵀHw.
Before scaling, the sum of their row outer products estimates m times the
information of a full Hessian. ALF divides each row by
``hessian_scale``·√(m / k) to match the expected contribution of the new labels.
Use k = 1 for a full matrix. For `Projected Hessian Learning
<https://arxiv.org/abs/2603.04523>`__, k is the number of stored products.

**Compared with an ensemble.** One model gives this estimate, where an ensemble
trains several. The estimate covers only the weights the posterior includes, such
as a fine-tuned model's trainable weights, and describes the model near its
trained weights. It ranks structures by how little the training data constrain
them. It is not a calibrated error, so choose cutoffs using independent reference
data.

.. _prepared-ground-state-hippynn-force-ntk:

Prepared Ground-State HIPPYNN Force NTK
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For packed ground-state HIPPYNN, set ``record_ntk_training_split`` to ``true`` in
the ML configuration before training. Each member records its training rows
after filtering and splitting. Prepare the basis once after training. Use the
validation RMSE of total energy in eV and of force components in eV/Å for
the two scales. The numbers below are illustrative.

.. code-block:: sh

   python -m alframework.ml_interfaces.hippynn.ntk_basis prepare models/model-0000 \
       --member 0 --device cuda:0 --energy-scale 0.05 --force-scale 0.10

Omit ``--force-scale`` for an energy-only basis (see :ref:`adaptive-ntk-selection`).
This is required for a checkpoint trained without force labels. ALF still derives
physical forces from the energy gradient and can score force uncertainty.
For a checkpoint trained on :ref:`Hessian labels <qm-hessian-labels>`, supply
both ``--force-scale`` and ``--hessian-scale`` (eV/Å²) to include the corresponding
Hessian rows. Preparation writes ``ntk_basis.npz`` beside that
member's checkpoint and ``ntk_training_split.json``. Keep both files with the checkpoint. The
default device is CPU, sketch width is 64, and seed is 0. Use the target GPU when
preparing a basis in GPU precision. If the training shards moved, specify their
paths in manifest order with ``--shards`` and keep any backing parts alongside
them in their original relative layout. Use ``--basis-file`` to prepare a separate
artifact for different fit settings.

This sampler uses an illustrative cutoff of 0.05 eV/Å for the projected RMS.

.. code-block:: json

   {
     "driver": {"strategy": "batched", "engine": "torchsim"},
     "batching": {"batch_size": 8},
     "batched_calculator": "alframework.ml_interfaces.hippynn.ntk_basis.load_hippynn_ground_state_ntk",
     "batched_calculator_options": {
       "member": 0, "force_score": "projected", "force_probes": 8, "ntk_batch_size": 2
     },
     "acquisition": {
       "terms": {"force_ntk": {"uncertainty": "ntk_force_rms", "cutoff": 0.05}},
       "eligibility": ["force_ntk"],
       "strategy": "largest"
     }
   }

The same loader works with ALCHEMI. One chosen member evaluates the physical
energies and forces during packed MD. At acquisition checks, ``projected`` uses
eight force probes by default and reports only frame-level RMS uncertainty. For
exact atom scores, set ``force_score`` to ``"exact"`` and use ``ntk_force_max``
as the acquisition signal. Both modes use the same basis.

For the ground-state HIPPYNN, MACE and UMA NTK loaders, ``force_score``
accepts ``"projected"``, ``"exact"`` or ``"selected"``. If you supply
``force_probes``, use a positive integer. Omit it for exact or selected
scores. ``energy_score`` takes a Boolean and defaults to ``false``.
The excited-state HIPPYNN loader uses the separate ``scores`` options
of ``NTKEstimator.score``, where zero force probes default to exact rows.

To replay the projected example on a held-out ASE structure ``atoms``, load the
same member and basis and match the sampler's probe count.

.. code-block:: python

   from alframework.ml_interfaces.hippynn.ntk_basis import load_hippynn_ground_state_ntk_estimator

   estimator = load_hippynn_ground_state_ntk_estimator("models/model-0000", member=0)
   replay = estimator.predict(atoms, force_probes=8)
   ntk_force_rms = replay["force_rms_uncertainty"][0].item()

Keep the atom order and orientation fixed when comparing projected scores.
Finite probes can change the RMS and which frames cross a cutoff. Calibrate the
chosen score against held-out force errors. For exact replay, use
``estimator.predict(atoms, forces=True)`` and compare with ``force_score="exact"``.

Loading checks both checkpoint files against the training manifest and verifies
the basis against the split without reopening label shards. If a file changed,
restore the matching checkpoint and manifest or prepare a basis for the new run.
For a basis saved before HIPPYNN distance cutoffs were included in the model
identity, refit using a new ``--basis-file`` and set ``basis_file`` to that name
in both the sampler and replay.

To compare derivative performance on the same basis, set ``ntk_engine`` in
``batched_calculator_options`` to ``"reverse"`` or ``"forward"``. The default
``"auto"`` chooses the differentiation backend from the number of requested rows
in each group.

For ground-state HIPPYNN, set ``ntk_batch_size`` in ``batched_calculator_options``
to limit how many active structures share a derivative calculation at an
acquisition check. Use a positive integer. The default of 1 scores each
structure separately. In the example above, the physical evaluator can
advance eight trajectories together and score them in groups of two.
If five trajectories remain, ALF scores two pairs and then the last structure.

Structures in a group share the model, basis and periodicity. They may have
different atom counts, cells and selected atoms. The model must recognize
every element in the group. Each trajectory keeps its own scores, local
atom indices and rows for adaptive selection. The setting leaves the
MD forces and the interval between acquisition checks unchanged. In
:ref:`dynamics biased with an NTK score <samplers-udd-model-signal>`, the same
groups share the derivatives of the bias at every step.

Larger groups can share work in forward mode and require more memory.
Changing the group size can change which engine ``"auto"`` selects.
As with other batched operations, floating-point rounding can change scores
slightly, especially near an acquisition cutoff.
Reverse mode differentiates each requested output and can slow down with
larger groups. Compare throughput and peak memory on representative frames.
Reduce ``ntk_batch_size`` if the derivative calculation exceeds device memory.

To combine exact selected-atom forces and total-energy uncertainty, use the
same prepared basis and change the calculator options and acquisition block.

.. code-block:: json

   {
     "batched_calculator_options": {"member": 0, "force_score": "selected", "energy_score": true},
     "acquisition": {
       "force_atoms": {"indices": [12, 47]},
       "terms": {
         "site_force": {"uncertainty": "ntk_force_selected_max", "cutoff": 0.20},
         "total_energy": {"uncertainty": "ntk_energy", "cutoff": 0.10}
       },
       "eligibility": ["site_force", "total_energy"],
       "strategy": "largest"
     }
   }

At each check for this example, two selected atoms and the total energy need
seven sensitivity rows. Either term can trigger labeling. The energy cutoff
is in eV, and periodic frames also report ``ntk_energy_per_atom`` when energy
scoring is enabled. Use ``energy_score`` with projected or exact force modes as
well. It defaults to false. Set ``hessian_probes`` to a positive count to report
``ntk_hessian`` and ``ntk_hvp_rms`` at each check, with or without Hessian labels. Each projection
requires another derivative of the forces and increases memory use. See
:ref:`adaptive-ntk-selection` for how these scores affect selection.

Uncertainty Source API Links
----------------------------

* :doc:`NTK package <../api_documentation/alframework.ml_interfaces.ntk>`
* :doc:`MACE NTK module <../api_documentation/alframework.ml_interfaces.ntk.mace>`
* :doc:`UMA NTK module <../api_documentation/alframework.ml_interfaces.ntk.uma>`
* :doc:`HIPPYNN NTK module <../api_documentation/alframework.ml_interfaces.hippynn.ntk>`
* :doc:`Prepared HIPPYNN NTK basis module <../api_documentation/alframework.ml_interfaces.hippynn.ntk_basis>`
* :doc:`Local novelty module <../api_documentation/alframework.samplers.local_novelty>`
* :doc:`Ensemble inference module <../api_documentation/alframework.ml_interfaces.ensemble_inference>`

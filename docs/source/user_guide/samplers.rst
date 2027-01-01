Samplers
========

Samplers explore configuration space and decide whether a structure should be
sent to QM labeling. In most ALF workflows, the sampler receives a
``MoleculesObject`` from the builder, evaluates it with an ensemble ML
calculator, and returns either a selected high-uncertainty configuration or a
marker that no QM calculation is needed.

In a master configuration, the selected sampler is specified with the
``sampler_task`` import string:

.. code-block:: json

   {
     "sampler_task": "alframework.samplers.mlmd_sampling.simple_mlmd_sampling_task",
     "sampler_config_path": "mlmd_config.json"
   }

Sampler tasks usually run on the ``alf_sampler_executor`` Parsl executor.

Supported Sampler Tasks
-----------------------

.. list-table::
   :header-rows: 1
   :widths: 40 34 26

   * - Sampler task
     - What it does
     - Typical use
   * - ``alframework.samplers.mlmd_sampling.simple_mlmd_sampling_task``
     - Runs Langevin molecular dynamics with an ensemble ML calculator,
       monitors energy and force uncertainty, and returns the frame acquisition
       selects, by default the first past a cutoff. Close contacts are rejected
       by default; see :doc:`acquisition`.
     - General active-learning loops based on MD exploration.
   * - ``alframework.samplers.udd_sampling.simple_udd_sampling_task``
     - Runs MLMD with an uncertainty-driven dynamics bias that steers
       trajectories toward high ensemble energy uncertainty while retaining the
       usual QM-selection threshold checks.
     - Exploration runs where biasing MD toward model disagreement is desired.
   * - ``alframework.samplers.batched_mlmd.mlmd_trajectories_task``
     - Runs one or more MLMD trajectories in one task, with a choice of dynamics
       engine and of how frames are selected for QM. See
       `Multi-Trajectory Sampling`_.
     - Running many trajectories on one GPU, ranking frames before labeling, or
       excited-state sampling.
   * - ``alframework.samplers.reactive_sampler.reactive_sampling``
     - Uses NEB and/or dimer-style searches from reaction metadata, monitors
       ensemble uncertainty along reaction pathways, and returns uncertain
       structures for QM labeling.
     - Reaction-pathway active learning with reactant, transition-state, and
       product structures.
   * - ``alframework.samplers.batched_reactive.batched_reactive_task``
     - Optimizes several NEB paths together with TorchSim and returns at most
       one image per path for labeling. See `Batched Reactive Sampler`_.
     - Many reactions on one GPU.
   * - ``alframework.samplers.pool_sampling.pool_scoring_task``
     - Scores stored geometries with the current model and sends selected
       frames to QM without running dynamics. See `Pool Scoring`_.
     - Relabeling stored structures at a more expensive level of theory.

Choosing A Sampler
------------------

Use ``mlmd_trajectories_task`` for new MLMD workflows. It runs one trajectory per
task or many in a batch, on the ASE, TorchSim or ALCHEMI engine, and it is the
sampler with runtime screens, frame selection across trajectories
(:doc:`acquisition`), sampling windows, and excited states.

Use ``simple_mlmd_sampling_task`` for NeuroChem models, which need
``use_potential_specific_code``, or to keep an existing configuration. It runs one
trajectory per task with ASE. ``simple_udd_sampling_task`` is the same task with an
uncertainty bias; see `Uncertainty-Driven Dynamics`_.

Use ``reactive_sampling`` to search reaction paths with the nudged elastic band (NEB) or dimer method,
starting from reactant, transition-state, and product structures. Use
``batched_reactive_task`` to run NEB for several reactions in one task.

Use ``pool_scoring_task`` to choose among existing structures, for example
when only a subset can be labeled with a more expensive method.

How MLMD Sampling Works
-----------------------

Every MLMD sampler task runs each structure from the builder the same way:

#. It draws the trajectory's temperature schedule, and optionally a density
   schedule, from the configured ranges.
#. It runs Langevin dynamics with the ensemble's mean forces. Every ``Ncheck``
   steps it compares the ensemble's spread with the cutoffs. Before ``min_time``
   no frame is selected.
#. By default, the trajectory ends at the first frame whose spread passes a cutoff, which
   goes to QM; when two atoms come closer than ``distcut``; or at ``maxt``,
   with nothing to label. With frame selection, trajectories can continue past
   a trigger; see :doc:`acquisition`.

The sampler config sets these fields:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Field
     - Meaning
   * - ``dt``
     - MD timestep in femtoseconds.
   * - ``maxt``
     - Longest simulated time per trajectory, in picoseconds. A trajectory runs to the
       first step at or past it, ``ceil(1000 * maxt / dt)`` steps, and that final step
       is checked too, so a trajectory always ends on a checked frame. Both samplers
       and every engine count steps this way.
   * - ``Ncheck``
     - Number of MD steps between uncertainty checks, after a first step. ALF refuses a
       ``dt`` or ``maxt`` that isn't positive, or an ``Ncheck`` that isn't a positive
       integer, at startup.
   * - ``friction_per_fs``
     - Optional. Langevin friction per femtosecond, as for the multi-trajectory sampler.
   * - ``min_time``
     - Simulated time in picoseconds before a check can select a frame.
       The default, ``0``, allows selection at the first check. With a
       :ref:`revisit recipe <builders-revisit>`, set ``min_time`` explicitly
       at the top level of the sampler configuration. It applies to all recipes.
   * - ``distcut``
     - Shortest allowed interatomic distance in angstroms. The default is ``1.2``, longer
       than most bonds to hydrogen, so set a smaller value, such as ``0.7``, for structures
       that contain hydrogen. Otherwise every frame is too close and nothing is labeled.
       A closer pair ends the trajectory without labeling that frame by default. To label
       close contacts, set ``acquisition.distcut_frames`` to ``"label"``; see
       :doc:`acquisition` for supported selection modes.
   * - ``Escut``
     - Cutoff for ``Es``, the standard deviation of the members' total energies, in
       eV. It is a total, not a per-atom value, so it grows with the size of the
       structure. Compare it with the ``Es`` that sampling records: a cutoff far above
       those values never selects a frame, and leaves the choice to ``Fscut``.
   * - ``Fscut``
     - Cutoff for ``Fs``, the mean over atoms and components of the members' force
       standard deviation, in eV/Angstrom. ``Fsmax``, the largest of these, is
       compared with ``3 * Fscut``. :doc:`acquisition` describes the other signals,
       such as scores over chosen atoms.

Temperature Schedule
~~~~~~~~~~~~~~~~~~~~

The sampler randomly chooses temperature schedule parameters from configured
ranges for each task.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Field
     - Meaning
   * - ``srt_temp``
     - Range for the starting temperature, in K.
   * - ``end_temp``
     - Range for the ending temperature, in K.
   * - ``amp_temp``
     - Range for sinusoidal temperature fluctuation amplitude, in K.
   * - ``per_temp``
     - Range for temperature fluctuation period, in ps.
   * - ``velocity_initialization``
     - Optional MLMD starting-momenta policy. Defaults to ``"preserve"``.
       See :ref:`samplers-initial-velocities` for the thermal option and
       supported tasks.
   * - ``initial_velocity_temperature_K``
     - Optional Kelvin target for the starting-momenta draw. Requires
       ``"maxwell_boltzmann_if_missing"``. Defaults to the initial thermostat
       target and leaves the thermostat schedule independent.

Density Schedule
~~~~~~~~~~~~~~~~

Density changes are optional. Use ``null`` for ``end_dens``, ``amp_dens``,
and ``per_dens`` to disable density changes.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Field
     - Meaning
   * - ``end_dens``
     - Range of final densities, in g/cm³. Each trajectory draws one and scales the cell from the
       structure's own density to it over the trajectory. ``null`` disables cell rescaling.
   * - ``amp_dens``
     - Range for density fluctuation amplitude, in g/cm³.
   * - ``per_dens``
     - Range for density fluctuation period, in ps.

ML Calculator
~~~~~~~~~~~~~

These fields control how sampler tasks load and wrap ML models.
See :ref:`ml-interface-extension-points` and
:ref:`ml-interface-new-architecture-template` for the corresponding ML
interface requirements.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Field
     - Meaning
   * - ``ase_calculator``
     - Import string for the ML calculator or model-loader function.
   * - ``MLMD_calculator_options``
     - Options passed to ``MLMD_calculator``: ``well_params`` (see `Well Potential`_)
       and ``udd_bias_weight`` with its options (see `Uncertainty-Driven Dynamics`_). Omitting the
       block or setting it to ``null`` is equivalent to an empty dictionary.
   * - ``translate_to_center``
     - Whether to translate the incoming structure so its center of mass is
       near the origin before sampling.

Every HIPPYNN ensemble member must recognize every element in a structure.
ALF checks the one-hot encoders for ASE and packed inputs. An element can
be missing even if its atomic number falls within the encoder's range.
Supply only real atoms. ALF adds padding for batches of different-sized molecules.

.. _samplers-multi-trajectory:

Multi-Trajectory Sampling
-------------------------

``mlmd_trajectories_task`` uses the same MLMD settings as
``simple_mlmd_sampling_task`` (see `How MLMD Sampling Works`_), and takes several trajectories in one
task. Each trajectory stops on its own, and the task returns one result per input
once its last trajectory finishes.

Select it in ``master_config.json``, then add its settings to the sampler config:

.. code-block:: json

   {
     "sampler_task": "alframework.samplers.batched_mlmd.mlmd_trajectories_task"
   }

.. code-block:: json

   {
     "driver": {"strategy": "batched", "engine": "torchsim"},
     "batching": {"batch_size": 32, "partial_policy": "timeout", "max_wait_seconds": 5.0},
     "batched_calculator": "alframework.ml_interfaces.hippynn.load_hippynn_batched_ensemble",
     "random_seed": 1234,
     "device": "cuda"
   }

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Field
     - Meaning
   * - ``driver.strategy``
     - ``"single"`` runs one trajectory per task. ``"batched"`` groups
       trajectories using the required ``batching`` block; see :doc:`batching`. The
       default is ``"batched"`` when the config has a ``batching`` block, else
       ``"single"``.
   * - ``driver.engine``
     - Chooses how trajectories advance. Use ``"ase"`` (default), ``"torchsim"``,
       ``"alchemi"``, ``"lammps"``, or the import path of an engine class of your own, such as
       ``"my_package.engines.MyEngine"`` (see :mod:`alframework.samplers.engines.factory`
       for what the class provides). See below.
   * - ``driver.threads``
     - Optional. The CPU threads each task's dynamics use, in every engine. Without it, they use the
       threads the sampler worker has: torch's default, which follows ``OMP_NUM_THREADS``, as Parsl's
       ``cpu_affinity`` sets it for each worker's share of a node's cores.
   * - ``batched_calculator``
     - Import string for a loader that evaluates many structures at once, used by
       the ``torchsim`` and ``alchemi`` engines in place of ``ase_calculator``. For
       HIPPYNN, use
       ``alframework.ml_interfaces.hippynn.load_hippynn_batched_ensemble``.
       The MACE and UMA examples use model loaders backed by
       ``alframework.ml_interfaces.torchsim_ensemble``.
       With only ``ase_calculator`` configured, these engines evaluate the ensemble
       one structure at a time.
   * - ``batched_calculator_options``
     - Keyword arguments for that loader. The worker supplies the model directory and
       ``device``. Set ``device`` only at the top level of the sampler configuration,
       even when using an external loader. Include any arguments the loader requires, such as ``task`` for
       ``load_uma_batched_ensemble`` or ``properties_list`` for excited-state HIPPYNN.
       When using local novelty, put the underlying loader's options in ``base_options``.
       For :ref:`prepared-ground-state-hippynn-force-ntk`, ``ntk_batch_size``
       controls how many active structures to score together at acquisition checks (default 1).
   * - ``random_seed``
     - Optional. Derives each trajectory's random numbers from this seed and its
       molecule ID, so results don't depend on how trajectories are grouped.
   * - ``acquisition``
     - Optional. How frames are chosen for QM; see :doc:`acquisition`.
   * - ``MLMD_calculator_options``
     - As in `ML Calculator`_. ``udd_bias_weight`` here turns on
       `Uncertainty-Driven Dynamics`_.
   * - ``friction_per_fs``
     - Optional. Langevin friction per femtosecond. It must
       be zero or more. Without it, the engines use a friction of ``0.02`` in ASE
       units, about ``0.002`` per femtosecond.
   * - ``topology_check``, ``anomaly_check``, ``max_force_cutoff``, ``screen_audit_dir``
     - Optional. End trajectories that break or develop unphysical forces; see
       :ref:`samplers-runtime-screens`.

Dynamics engines
   The engines use the same checks, schedules, stopping rules, and
   acquisition. They differ in how trajectories are advanced:

   .. list-table::
      :header-rows: 1
      :widths: 16 34 24 26

      * - Engine
        - How it runs
        - Hardware
        - Install
      * - ``ase``
        - One ASE Langevin integrator per trajectory.
        - Whatever the calculator supports.
        - Included.
      * - ``torchsim``
        - All trajectories in one packed TorchSim state.
        - CPU, NVIDIA, and AMD.
        - ``torchsim`` extra.
      * - ``alchemi``
        - All trajectories in one packed state, using ALCHEMI kernels.
        - CPU and NVIDIA. For ROCm, use TorchSim.
        - ``alchemi`` extra. Versions 0.2.0 and 0.3.0 are supported.
      * - ``lammps``
        - One trajectory per task in LAMMPS, which propagates the members' mean through ML-IAP.
        - CPU with threads or MPI ranks, or GPUs through KOKKOS, one per trajectory or MPI rank: NVIDIA, or AMD
          with the source fix :doc:`samplers_lammps` describes.
        - LAMMPS with Python ML-IAP; see :doc:`../getting_started/installation`.

   The ``lammps`` engine runs one trajectory per task in LAMMPS, through LAMMPS's ML-IAP Unified pair style,
   and adds LAMMPS's own sampling methods, such as metadynamics and applied fields, and per-atom model outputs
   inside LAMMPS. Select it with ``"driver": {"strategy": "single", "engine": "lammps"}``.
   :doc:`samplers_lammps` describes how it works, what it supports, and how to configure it.

   The ``torchsim`` and ``alchemi`` engines must be installed in the sampler worker
   environment; see :doc:`../getting_started/installation`. They support ASE's
   ``FixAtoms`` with at least one mobile atom, a fixed cell (``end_dens: null``),
   and ``translate_to_center: false``. Their ``MLMD_calculator_options``, like the ``lammps`` engine's, are limited
   to ``well_params``, ``udd_bias_weight``, ``udd_bias_eps``, ``udd_bias_signal``, ``udd_bias_max``, and ``debug_print``, with the
   same formulas as the ``ase`` engine. The ``lammps`` engine can bias only with the ensemble energy spread; see
   :ref:`samplers-udd-model-signal`.

   The ``ase`` engine and ``simple_mlmd_sampling_task`` integrate with ASE's ``Langevin``; ``torchsim`` and
   ``alchemi`` with a BAOAB splitting (Leimkuhler and Matthews, 2013). Those engines sample the same canonical
   distribution for the mobile degrees of freedom. Unconstrained systems use ``FixCom`` during dynamics
   and their recorded ``kinetic_temperature_K`` counts 3N-3 degrees of freedom. With ``FixAtoms``, fixed
   atoms stay at their original positions and every mobile atom contributes three degrees of freedom.
   The ``ase`` engine and ``simple_mlmd_sampling_task`` also take ``FixCartesian``: atoms fixed along some
   axes anchor the structure the same way, and the temperature counts the axes left free. ``torchsim``
   and ``alchemi`` refuse it.
   The original constraints are carried through to the returned geometry. Screening and uncertainty
   use raw model forces, including forces on fixed atoms.

   See :ref:`water-batched-dynamics` for a complete example with TorchSim on CPU or GPU.
   ``examples/simple_water_multi_builder`` also includes ``mlmd_config_alchemi.json`` for ALCHEMI.

Other differences from ``simple_mlmd_sampling_task``:

* ``use_potential_specific_code`` isn't supported, so NeuroChem workflows need
  ``simple_mlmd_sampling_task``.
* ALF stops at startup if a single-structure sampler task is given ``driver``,
  ``batching``, or ``acquisition.selection``, or has ``topology_check``,
  ``anomaly_check`` or ``max_force_cutoff`` enabled. For those screens with ASE
  dynamics, use ``mlmd_trajectories_task`` with
  ``"driver": {"strategy": "single", "engine": "ase"}``.
* For excited-state sampling, see :doc:`excited_states`.

.. _samplers-well:

Well Potential
--------------

``well_params`` keeps the pieces of a cluster together during MD. Each atom farther than ``r_start`` from
``origin`` feels a constant force toward it. Atoms inside feel nothing.

.. code-block:: json

   {
     "MLMD_calculator_options": {
       "well_params": {"r_start": 8.0, "force": 0.1}
     }
   }

.. list-table::
   :header-rows: 1
   :widths: 24 76

   * - Setting
     - Meaning
   * - ``r_start``
     - Required. The radius in angstroms where the force begins. A radius smaller than the cluster keeps pushing its
       outer atoms inward, so the run samples a compressed cluster. Choose one a little larger than the cluster.
   * - ``force``
     - Required. The size of the force. With ``mass_weighted``, it is in eV/Å per atomic mass unit: ``0.1`` pushes
       a hydrogen atom with 0.1 eV/Å and an oxygen atom with 1.6 eV/Å. Otherwise it is in eV/Å on every atom.
   * - ``mass_weighted``
     - Multiply the force by each atom's mass. The default is ``true``, which gives every atom outside
       ``r_start`` the same acceleration.
   * - ``origin``
     - The center of the well in angstroms. The default is ``[0, 0, 0]``. Set ``translate_to_center`` to ``true``
       to start with the cluster's center of mass there.

The well adds ``force`` times the distance beyond ``r_start`` to the energy, times the mass when mass-weighted. QM
labels don't include it. Distances don't use periodic images, so use a well for finite structures only.

.. _samplers-udd:

Uncertainty-Driven Dynamics
---------------------------

Use a **negative** ``udd_bias_weight`` to explore structures where ensemble
members disagree. A positive weight favors agreement. The following setting
lowers the propagation energy by 0.45 eV when the energy spread is 1 eV.

.. code-block:: json

   {
     "MLMD_calculator_options": {
       "udd_bias_weight": -0.45
     }
   }

With the default signal, ALF adds ``udd_bias_weight`` times the population
standard deviation of member **total energies** to the mean energy at
each step. For this signal the weight is dimensionless. The bias force
is the negative gradient of the added energy. At or below ``udd_bias_eps``
(default ``1e-12`` eV), ALF sets the bias force to zero and keeps the energy
term. Use a finite weight and a finite, nonnegative threshold. Set the
weight to zero to run without a bias.

ASE computes spreads and the bias in double precision even when members
return single-precision predictions. This avoids rounding the ensemble
mean back to single precision before subtracting it from large energies.

**Limiting the bias.** With a negative weight, the bias moves atoms toward
larger uncertainty, which strengthens the bias. A smaller weight slows this
growth but doesn't stop it. Set ``udd_bias_max`` to the largest bias energy
to allow, in eV per structure:

.. code-block:: json

   {
     "MLMD_calculator_options": {
       "udd_bias_weight": -0.45,
       "udd_bias_max": 0.1
     }
   }

ALF then adds ``udd_bias_max * tanh(udd_bias_weight * uncertainty / udd_bias_max)``
and the matching force. The bias is nearly unchanged while it is much smaller
than the limit. As it approaches the limit, its force falls to zero. The limit
applies to every ``udd_bias_signal`` and engine, and to weights of either sign.
It must be positive. Omit it for an unlimited bias.

The limit bounds the energy that the bias can add, not its force. A signal that
changes steeply with the positions can still exert a large force below the
limit. A time step that is too long for this force can heat the structure by more
than the limit. If the trajectories heat up, shorten ``dt`` or lower the limit.
Compare the limit with the thermal energy ``kT``, which is about 0.026 eV at 300 K.

Acquisition still uses the unbiased predictions at the sampled geometry.
You can keep existing ``Escut``, ``Fscut`` and ``well_params`` settings.
Changing which signals select frames for QM leaves the bias unchanged.
The default signal needs at least two members, including in later
`Sampling Windows`_. To bias with the uncertainty of forces, gaps or
Hessians, or with one model, see :ref:`samplers-udd-model-signal`.

For the single-structure sampler (``simple_mlmd_sampling_task``) and the
multi-trajectory sampler (``mlmd_trajectories_task``), put the weight inside
``MLMD_calculator_options`` in the sampler JSON. A numeric top-level weight
fails validation, even if zero. To turn off UDD, omit both the weight
and the signal, or set the weight to zero.

Only ``simple_udd_sampling_task`` accepts a top-level ``udd_bias_weight``.
If your sampler JSON already has ``"udd_bias_weight": -0.45`` at the top
level for this task, you can keep it. The task requires a weight and
accepts both locations if their values agree. Put ``udd_bias_signal``,
``udd_bias_eps`` and ``udd_bias_max`` inside ``MLMD_calculator_options`` in
either case. ALF rejects these keys at the top level and all four bias settings in
``batched_calculator_options``. That block configures the model loader.

The NeuroChem sampler path and gap-seeking require the bias to be off.

.. _samplers-udd-model-signal:

Choosing The Uncertainty That Biases The Dynamics
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Set ``udd_bias_signal`` in ``MLMD_calculator_options`` using the name that
acquisition reads. The default is ``"Es"``, the ensemble energy spread.

.. list-table::
   :header-rows: 1
   :widths: 14 43 43

   * - Uncertainty of
     - Spread of an ensemble
     - Neural tangent kernel (NTK) of one model
   * - Energy
     - ``Es``, or ``E1_stdev`` for a state
     - ``ntk_energy``, or ``ntk_energy_E1`` for a state
   * - Gap
     - ``dE01_stdev``, or ``gap_std`` for the pair in ``gap_uncertainty``
     - ``ntk_dE01``
   * - Forces
     - ``Fs`` (mean over force components), ``Fsmax`` and ``Fsrms``, or ``F1_stdev_mean``, ``F1_stdev_max`` and
       ``F1_stdev_rms`` for a state
     - ``ntk_force_rms``, and ``ntk_force_max`` with exact force scores, or ``ntk_force_rms_E1`` for a state
   * - Hessian
     - ``ensemble_hessian`` and ``ensemble_hvp_rms`` of a HIPPYNN ensemble with ``hessian_probes``, with the suffix of
       a target in ``hessian_targets`` (``ensemble_hessian_dE01``)
     - ``ntk_hessian`` and ``ntk_hvp_rms`` with ``hessian_probes``, or ``ntk_hessian_E1`` for a state
   * - Anything else
     - Names in ``bias_signals`` of your own evaluator or ASE calculators (see :ref:`extending-models`)
     - ``local_novelty_max`` from :ref:`local-environment novelty <uncertainty-local-novelty>`

The table shows state 1 and the gap between states 0 and 1. The bias can use a
different state from the one that moves the trajectory. For example, this
multi-trajectory sampler favors structures where the members' forces disagree.

.. code-block:: json

   {
     "driver": {"strategy": "batched", "engine": "torchsim"},
     "batching": {"batch_size": 32},
     "batched_calculator": "alframework.ml_interfaces.hippynn.load_hippynn_batched_ensemble",
     "MLMD_calculator_options": {
       "udd_bias_weight": -0.5,
       "udd_bias_signal": "Fsrms"
     }
   }

This one follows the NTK energy uncertainty of one ground-state HIPPYNN model,
and labels frames by the same score:

.. code-block:: json

   {
     "driver": {"strategy": "batched", "engine": "torchsim"},
     "batching": {"batch_size": 32},
     "batched_calculator": "alframework.ml_interfaces.hippynn.ntk_basis.load_hippynn_ground_state_ntk",
     "batched_calculator_options": {"energy_score": true, "ntk_batch_size": 8},
     "MLMD_calculator_options": {
       "udd_bias_weight": -0.5,
       "udd_bias_signal": "ntk_energy"
     },
     "acquisition": {
       "terms": {"energy_ntk": {"uncertainty": "ntk_energy", "cutoff": 0.2}},
       "eligibility": ["energy_ntk"],
       "strategy": "largest"
     }
   }

**Where each signal works.** The multi-trajectory sampler accepts model signals
with ``ase``, ``torchsim`` and ``alchemi``. For a ground-state model, use
``ase_calculator`` with ASE. Ground-state ``batched_calculator`` loaders need
TorchSim or ALCHEMI. With ``model_mode`` set to ``"excited_state"``, all three
engines can use a state-aware ``batched_calculator``. The single-structure sampler
and ``simple_udd_sampling_task`` accept ``Es``, ``Fs``, ``Fsmax``, ``Fsrms`` and scores
from ASE calculators. LAMMPS accepts only ``Es``.

Ensemble spreads need at least two members. Enable the relevant probes and
targets for Hessian scores. :ref:`Neural tangent kernel <uncertainty-ntk>` lists
the NTK loaders, basis preparation and gap options. ALF checks the engine and
built-in loader settings in each sampling window at startup. The worker checks
the available signals when it loads the models.

**Forces must be conservative.** ALF uses the members' forces to differentiate
energy and gap spreads. For an excited-state HIPPYNN ensemble, each state
in the spread must supply the negative gradient of its energy. Give its
energy and force entries the same scale in ``properties_list``.

* ``Es`` follows the propagated state. On S1 it gives the same bias as
  ``E1_stdev``. ALF checks the fixed state or every state in a cycle at
  startup. The worker checks the state selected for each task, including
  a state supplied by the seed's metadata.
* A named spread such as ``E1_stdev`` always uses the specified state.
  A gap such as ``dE01_stdev`` uses both states. With ``gap_std`` and
  adjacent pairs, the check covers every state.

Force spreads rely on the symmetry of each member's Hessian.
Avoid force and Hessian signals with models that predict forces directly.

**Choosing the weight.** The weight times the signal is an energy in eV, and
``udd_bias_eps`` has the signal's unit. A weight for ``Fsrms`` is therefore in Å,
and one for ``ensemble_hessian`` in Å². The Hessian spread of half the squared gap,
``ensemble_hessian_half_squared_dE01``, is in eV²/Å² and needs a weight in Å²/eV.
NTK scores are uncalibrated and their size depends on the basis, so
choose their weight again after refitting with other scales. Start with short runs
at a small weight, and check that the trajectories stay physical. A strong bias can
push atoms together, because models are often least certain at short distances.
Set ``udd_bias_max`` with the Hessian scores (``ensemble_hessian``, ``ensemble_hvp_rms``,
``ntk_hessian`` and ``ntk_hvp_rms``). Third derivatives of the model drive their bias, which
can grow within a few steps. ALF warns at startup when a negative weight for one has no limit.

**Rotation.** For an isolated molecule with rotationally invariant member
energies, ``Fsrms`` preserves that symmetry by summing squared force spreads
over all three axes. ``Fs`` and ``Fsmax`` use individual Cartesian components.
Rotating the molecule can change their bias energy, so the bias can exert
a torque.

**Mean or maximum.** ``Fs``, ``Fsrms`` and ``ntk_force_rms`` average over the whole
structure, so one uncertain site feels a weaker bias in a larger cell. ``Fsmax``,
``ntk_force_max`` and ``local_novelty_max`` act on the most uncertain site. Their bias
force jumps when another site takes over, which can heat the system between
thermostat steps. ``gap_std`` for adjacent pairs jumps in the same way.

**Cost.** Acquisition computes its scores only at checks. A bias needs the signal
and its gradient at **every MD step**, on top of the physical forces:

* Ensemble spreads of energies and gaps reuse the forces that the members already
  computed.
* For a force spread, ALF uses the evaluator's ``force_response`` when available.
  The HIPPYNN ensemble can differentiate each member's energy once more.
  Without this method, including HIPPYNN with ``compile_networks``, ALF uses two
  more force calculations per member with displacements of at most 0.003 Å.
* An ensemble Hessian signal takes third derivatives for every member and probe.
  ALF computes the mean Hessian products for a block of probes, then revisits
  each member to differentiate its deviation. Start with few ``hessian_probes``.
* An NTK energy or gap signal differentiates the energy twice, in the weights and then
  in the coordinates. Force and Hessian signals repeat that for each probe at higher
  order. ``ntk_force_max`` and exact force scores need it for many force components, so
  prefer ``ntk_force_rms`` with a few ``force_probes``.

NTK signals treat one structure at a time. With ``load_hippynn_ground_state_ntk``,
``ntk_batch_size`` structures share the calculation, at each step as well as at
checks. Larger groups can be faster on a GPU and need more memory. Compare a few
sizes on your own structures. ALF keeps the NTK's random directions on the device if
they take at most 1 GiB, about four million trainable parameters with 64 directions
in single precision. Beyond that, it regenerates them at every step, which is slow.

**Records.** The bias doesn't add its signal to the metadata. In the NTK example,
``energy_score`` makes each check report ``ntk_energy``. Omit that option if
only the bias uses this score. Screening, cutoffs and recorded energies and
forces still read the unbiased predictions.

.. _samplers-initial-velocities:

Initial Velocities And Temperature
----------------------------------

``velocity_initialization`` is a top-level sampler setting for
``simple_mlmd_sampling_task``, ``simple_udd_sampling_task``, and
``mlmd_trajectories_task``. ``simple_udd_sampling_task`` is the single-structure sampler with a bias. The
multi-trajectory sampler initializes velocities before creating its ASE, TorchSim or ALCHEMI
engine, subject to that engine's hardware and constraint requirements.
Reactive NEB and dimer searches are geometry optimizations and ignore this
setting. Custom sampler tasks need their own support for it.

The MLMD tasks preserve their input momenta by default. A positions-only
structure starts at rest. The thermostat exchanges energy with the system
during dynamics, so setting its temperature alone leaves the initial momenta
unchanged.

Preserving the input momenta suits continuations and deliberate cold starts, and
starting from rest gives gentle perturbations of seed structures. An
active-learning sample need not be an equilibrium sample.

For a 600 K initial draw with a 400 K thermostat, use these sampler settings:

.. code-block:: json

   {
     "velocity_initialization": "maxwell_boltzmann_if_missing",
     "initial_velocity_temperature_K": 600.0,
     "srt_temp": [400.0, 400.0],
     "end_temp": [400.0, 400.0],
     "amp_temp": [0.0, 0.0],
     "random_seed": 42
   }

``velocity_initialization`` accepts two values:

* ``"preserve"`` (default): never change the input momenta. This consumes no
  random numbers and retains the existing dynamics.
* ``"maxwell_boltzmann_if_missing"``: when the input has no ``momenta`` array,
  draw Gaussian momentum components with variance :math:`m k_B T_0`, where
  :math:`T_0` is ``initial_velocity_temperature_K`` when supplied and the
  initial thermostat target otherwise. The override accepts a finite,
  nonnegative number in Kelvin and requires the thermal policy. It changes
  the initial draw only. The temperature schedule still controls the
  thermostat from the first step. Explicit momenta, including an array of
  zeros, are preserved.

The sampler calls ``alframework.tools.velocities`` to initialize momenta before
constructing an engine. The draw uses an independent molecule-ID random stream,
so ``random_seed`` reproduces it without changing the temperature-schedule or
Langevin noise streams. Without a seed, the generated seed is recorded as
``initial_velocity_seed``. The single-structure sampler still draws Langevin noise from
the global random stream.

The draw removes its center-of-mass momentum, since every engine holds each
structure's center of mass at rest: the momenta that remain follow the Maxwell
distribution at :math:`T_0` over the :math:`3N-3` degrees of freedom the dynamics
integrate, and ``initial_kinetic_temperature_K`` counts those, as a molecular
dynamics code's temperature does. The draw does not rescale to an exact kinetic
temperature or remove angular momentum, which retains the finite-system
temperature fluctuations. ASE constraints are applied when momenta are assigned;
the packed engines' existing constraint restrictions still apply. For prescribed
translation or rotation, supply the desired momenta instead. Thermal velocities
alone do not equilibrate the starting positions.

A cold start heats toward the thermostat temperature over a time of about
:math:`1/\gamma`, where :math:`\gamma` is the friction, when it begins near an energy
minimum: about half of the heat goes into the potential energy. Atoms that barely
interact heat twice as fast. With the default friction this time is about 0.5 ps, so
short trajectories can end colder than their target. Temperature cycling helps only when trajectories
last long enough for it to act.

Trajectory metadata and the coordinator's ``trajectory_summary_path`` record
``initial_kinetic_temperature_K``, ``kinetic_temperature_K`` (at the returned
frame), and ``thermostat_temperature_K`` (the last applied target). Cohort
candidates record their own instantaneous temperature. Metadata also records
``velocity_initialization``, ``velocities_initialized``, and
``initial_velocity_temperature_K`` (the draw target, or ``null`` when no draw
was made). The temperature
scalars survive compact returned metadata. Undefined kinetic temperatures are
``null``. Older trajectory-summary rows have no such measurements, and HDF5
label shards do not automatically store momenta or these temperature fields.

.. _samplers-runtime-screens:

Runtime Screens
---------------

``mlmd_trajectories_task`` can end a trajectory that has left the chemistry you
meant to sample, so that its broken geometries never reach QM. The screens are off
by default, work with all three engines and both driver strategies, and run when a
trajectory starts and at each uncertainty check, every ``Ncheck`` steps. The
single-structure tasks, such as ``simple_mlmd_sampling_task``, don't run them and
refuse them at startup.

.. code-block:: json

   {
     "topology_check": {
       "enabled": true,
       "reference_conformer_path": "seeds/reference.xyz",
       "reference_charge": 0,
       "bond_min_scale": 0.85,
       "bond_max_scale": 1.5,
       "connectivity_scale": 1.25
     },
     "max_force_cutoff": 16.0,
     "screen_audit_dir": "sampling/screen_audit"
   }

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Field
     - Meaning
   * - ``topology_check.enabled``
     - ``true`` turns the bond check on. The default is ``false``. Any other value, and any
       option not listed here, stops ALF at startup.
   * - ``topology_check.reference_conformer_path``
     - Required. XYZ, MOL, or SDF file that defines the expected bonds. A relative
       path starts from the master directory.
   * - ``topology_check.references``
     - In place of ``reference_conformer_path``, for a run with several molecules: an object
       that maps each ``molecule_id`` to its reference file.
   * - ``topology_check.reference_format``
     - ``"xyz"``, ``"mol"``, ``"mdl"``, or ``"sdf"``. The default, ``"auto"``, uses
       the file extension.
   * - ``topology_check.reference_charge``
     - Molecular charge, used to work out bonds from an XYZ file. The default is
       ``0``.
   * - ``topology_check.bond_min_scale``, ``topology_check.bond_max_scale``
     - Required. Limits on each bond's length as a fraction of its length in the
       reference. They must satisfy ``0 < bond_min_scale <= 1 <= bond_max_scale``.
   * - ``topology_check.connectivity_scale``
     - Required. Two atoms that aren't bonded in the reference count as a new bond
       when they come within this multiple of the sum of their covalent radii.
   * - ``max_force_cutoff``
     - Largest allowed force on any atom, in eV/Angstrom, using the ensemble-mean
       forces from unbiased predictions. In excited-state mode, it applies to every
       state, not only the selected one. Forces that aren't finite always fail.
   * - ``screen_audit_dir``
     - Where each task writes one JSON file with the initial, last valid, and rejected
       frames of its trajectories. It doesn't record whole trajectories. Without it,
       ALF stores the same record in each molecule's metadata.

When a frame fails, ALF ends that trajectory, records why in the molecule's metadata
as ``screen_reject_reason``, and doesn't label the frame. Earlier frames from the
same trajectory stay eligible if ``"trajectory_policy": "continue"`` kept them in a
cohort; see :doc:`acquisition`. A run whose screens reject many trajectories can retrain
after each round of trajectories rather than a number of labels, so the rejections
don't hold it back; see :ref:`batching-retraining`.

The bond check has these requirements:

* Structures must be nonperiodic.
* Each structure's atoms must carry ``topology_atom_ids``, which map them to the
  reference. ``rdkit_molecule_builder_task`` provides them, and
  ``external_geometry_builder_task`` keeps them when its source files have them. Without
  them, every trajectory fails with ``topology_identity``. See :doc:`builders`.
* Sampler workers need the ``topology`` extra, because RDKit reads the reference; see
  :doc:`../getting_started/installation`.

Surface Anomaly Check
~~~~~~~~~~~~~~~~~~~~~

For adslabs, and quantum dots and nanotubes with ligands, enable ``anomaly_check`` in
the sampler config. It uses the original ligand atom groups and ASE tags
to recognize adsorbates (``2``) and exposed substrate (``1``). Pristine
slabs skip the ligand checks.

.. code-block:: json

   {
     "anomaly_check": {
       "enabled": true,
       "connectivity_scale": 1.5,
       "desorption_distance_A": 4.0
     }
   }

At step zero and at each uncertainty checkpoint, atoms within each ligand
count as connected if their minimum-image distance is at most
``connectivity_scale`` times the sum of their covalent radii. A ligand that
splits into separate components ends its trajectory with
``adsorbate_fragmentation``. Use a smaller ``Ncheck`` to check more often.
The check catches a ligand coming apart, not a rearrangement that keeps it in
one piece, a bond between ligands, or a change in the substrate.

The screen needs the builder's ligand atom groups and tags to agree. When
the builder's metadata lists groups that don't cover every atom
tagged ``2`` exactly once, or the tags are missing, the structure is
rejected before dynamics with ``adsorbate_identity``, and
``anomaly_check_error`` says why.

For a ligand that starts within ``desorption_distance_A`` of the exposed
substrate, the screen records the first checked step where it is intact
and farther away than that threshold. Intact desorption only adds a
diagnostic in ``surface_adsorbates``. This screen uses distances and needs
no RDKit reference. Use ``topology_check`` for isolated molecules with a
fixed set of bonds.

.. _samplers-sampling-windows:

Sampling Windows
----------------

A run can start on ordinary sampling and move to UDD or gap-seeking later, once it has
enough labels. It stays one run: the same dataset, with the ensemble continuing to
retrain. ``sampling_windows`` goes in the sampler config, and requires
``mlmd_trajectories_task``.

.. code-block:: json

   {
     "sampling_windows": [
       {"until_stored_labels": 40000},
       {
         "until_stored_labels": 50000,
         "MLMD_calculator_options": {"udd_bias_weight": -0.1}
       },
       {
         "gap_seeking": {
           "enabled": true,
           "trigger_gap_threshold_eV": 0.1,
           "sigma": 3.5,
           "alpha_eV": 0.05
         }
       }
     ]
   }

Here, sampling is unchanged up to 40,000 stored labels, uses UDD up to 50,000, and then
uses gap-seeking.

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Field
     - Meaning
   * - ``until_stored_labels``
     - The window applies while the stored label count is below this value. Limits must
       increase. The last window must not set one. The count includes bootstrap labels,
       and is kept in ``status_path`` as ``lifetime_stored_labels``.
   * - ``MLMD_calculator_options``, ``gap_seeking``
     - Optional. These replace the same settings in the rest of the sampler config for
       this window. Windows don't build on each other, so a setting from one window
       doesn't carry into the next.

Things to know:

* ALF checks every window at startup, so a window that combines gap-seeking with UDD,
  for example, stops the run before it starts. The list can't change during a run.
* A switch happens on the first loop after stored labels reach the limit, so a run can
  go past the limit by up to one batch. A batch holds the labels of at least one round
  (:ref:`batching-retraining`), and more still when labels converged while a training ran.
* Tasks already running finish under the old window. A batch uses the window current when
  it's submitted, and each molecule's metadata records its ``sampling_window``.
* A cohort that spans a switch pools frames from both windows. Selection still works,
  because scores use unbiased predictions.
* Gap-seeking also needs ``"model_mode": "excited_state"``; see :doc:`excited_states`.

GPU Selection
-------------

Every sampler task selects its GPU automatically within the worker's scheduler/Parsl allocation. ALF doesn't change the CUDA, HIP,
or ROCr visibility variables it finds.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - ``device``
     - Behavior
   * - not set
     - ``simple_mlmd_sampling_task``, ``simple_udd_sampling_task``, and
       ``reactive_sampling`` use a GPU automatically and fail if none is available.
       ``mlmd_trajectories_task`` and ``batched_reactive_task`` use a GPU automatically
       and fall back to CPU if none is available.
   * - ``"cuda"``
     - Assign a GPU automatically. Fails if none is available.
   * - ``"cuda:N"``
     - Use visible device ``N``. Fails if it isn't available. With
       ``CUDA_VISIBLE_DEVICES=2,5``, ``cuda:1`` is the second exposed GPU, not
       physical GPU 1.
   * - ``"cpu"``
     - Use the CPU, without looking for a GPU.

Automatic assignment spreads workers over the visible devices by
``PARSL_WORKER_RANK``, so a worker restricted to one GPU uses that GPU. Without a
visibility variable, ``gpus_per_node`` limits how many devices are used. A worker
with no rank uses the first device. The chosen GPU becomes the worker's current CUDA
device before models load, so a library call that names no device doesn't open a
context on GPU 0.

NeuroChem inference supports CUDA only, and its ``model_details['gpu']`` value is a
local device number passed to its constructor. HIPPYNN training with
``"device_string": "from_multiprocessing"`` puts each ensemble member on its own
visible device, also without changing those variables. To train across several nodes,
see :ref:`ml-multinode-training`.

What The Sampler Returns
------------------------

If uncertainty or another selection criterion triggers, the returned
``MoleculesObject`` keeps its atoms. ALF then passes that structure to the QM
task queue for labeling.

If sampling completes without selecting a configuration, the sampler sets the
atoms to ``None`` on the returned ``MoleculesObject``. ALF treats this as a
successful sampling attempt that does not need QM labeling.

With ``cohort_top_k`` selection, a trajectory's frames wait in a pool, and ALF sends
only the selected frames to QM once the cohort finishes; see :doc:`acquisition`.

Sampler metadata records the relevant diagnostics, including uncertainty
values, temperature and density schedule history, distance checks, selection
flags, final positions, and cell information. MLMD metadata is commonly written
to files such as ``sampling/metadata-<moleculeid>.p`` when ``meta_dir`` or a
compatible metadata path is configured; the multi-trajectory sampler puts them in
``sampling/task-<first moleculeid>/`` by default (``metadata_files``, ``meta_dir_layout``).

With the multi-trajectory sampler:

* ``Es``, ``Fs``, and ``Fsmax`` are from a trajectory's last valid check. If a screen
  rejects a trajectory, they come from the check before, because the rejected frame is
  physically suspect. A trajectory rejected on its first check has none.
* ``peak_Es``, ``peak_Fs``, and ``peak_Fsmax`` are the highest values across its valid
  checks.
* ``realtime_simulation`` is the time from the start of the task until that trajectory
  finished.

These fields control sampler metadata and optional trajectory output.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Field
     - Meaning
   * - ``meta_dir``
     - Directory for sampler metadata files. A ``meta_path`` key also works: ALF
       turns any ``*_path`` key into a ``*_dir`` key that names the directory
       holding that path.
   * - ``metadata_files``
     - Multi-trajectory sampler only. What a task writes to ``meta_dir``: ``"per_trajectory"``
       (default) writes ``metadata-<moleculeid>.p`` per trajectory; ``"per_task"`` writes one
       ``metadata-task-<first moleculeid>.p`` per task, a list of the same dicts, each with a
       ``moleculeid`` key; ``"none"`` writes no metadata file. Either way the metadata returns with
       each structure, and ``trajectory_summary_path`` still records it.
   * - ``returned_metadata``
     - Multi-trajectory sampler only. What metadata each returned structure carries: ``"full"``
       (default) or ``"compact"``, which leaves out the per-trajectory arrays and lists the metadata
       file keeps (``positions``, ``chemical_symbols``, ``temps``, ``denss``, ``system_comp``), about two
       thirds of a trajectory's metadata in the coordinator's memory. Compact needs ``meta_dir`` and
       ``metadata_files`` ``"per_trajectory"`` or ``"per_task"``; the coordinator refuses it otherwise,
       and for other sampler tasks. See :ref:`running-at-scale-coordinator-memory`.
   * - ``returned_momenta``
     - Multi-trajectory sampler only. ``false`` returns each structure's final positions and cell without
       its MD momenta, which labeling and storage don't read; the default ``true`` keeps them. They
       are a sizable part of what each returned structure costs the coordinator and Parsl's
       interchange. The coordinator refuses it for other sampler tasks.
   * - ``meta_dir_layout``
     - Multi-trajectory sampler only. Where per-trajectory files (metadata and trajectories) go:
       ``"per_task"`` (default) gives each task its own subdirectory,
       ``meta_dir/task-<first moleculeid>/``; ``"flat"`` writes them into ``meta_dir`` itself, for
       readers that expect one directory. Progress plots read every layout. Subdirectories don't
       reduce the number of files: at scale, write fewer of them with ``metadata_files``, as
       described in :ref:`running-at-scale-small-files`.
   * - ``trajectory_frequency``
     - Probability of writing a trajectory for a sampling task.
   * - ``trajectory_interval``
     - MD-step interval for trajectory writes when trajectory output is
       enabled.

Progress plots of a run's sampling are described in :ref:`samplers-progress-plots`.

Reactive Sampler
----------------

These fields are used by ``reactive_sampling``.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Field
     - Meaning
   * - ``reactive_sampling_method``
     - Reactive search mode. Values containing ``NEB`` run NEB; values
       containing ``DIMER`` run dimer sampling.
   * - ``N_neb``
     - Number of intermediate NEB images. The band uses ASE's improved-tangent
       NEB (Henkelman and Jónsson, 2000) with every ASE version.
   * - ``max_iter``
     - Maximum number of rounds for each method. Each round optimizes, then
       checks the result, and the search stops at the first structure whose
       spread passes a cutoff. NEB checks its images from the reactant to the
       product, both included. Its first round starts from a linear band between
       them, in which each atom of a periodic cell moves to the nearest image of its
       final position, and each later round continues that band. The dimer starts
       from the transition state and continues likewise.
   * - ``neb_steps``
     - Optimizer steps for each NEB round. Each dimer round runs up to 50 steps.
   * - ``Escut``, ``Fscut``
     - Thresholds for the ensemble's energy spread (eV) and mean force spread (eV/Å).
   * - ``Fmmult``
     - Multiplier applied to ``Fscut`` for maximum force uncertainty. The
       default is ``3.0``.

For charged or open-shell reactions, set ``charge`` and ``mult`` in ``atoms.info``
of the reactant, transition state and product, for example as ``charge=1 mult=2``
in the comment line of an extended XYZ file. The frame to label keeps them, along
with any initial magnetic moments: NEB images between the endpoints take the
reactant's, and dimer frames the transition state's. ORCA, Q-Chem, PySCF and
Quantum ESPRESSO read the state there.

.. _samplers-batched-reactive:

Batched Reactive Sampler
------------------------

``batched_reactive_task`` runs NEB for a batch of ground-state reactions from ``load_reactive_task``.
TorchSim optimizes the intermediate images using the ensemble's mean energies and forces.
Install the ``neb`` extra on sampler workers (see :ref:`installation instructions <neb-install>`).
Set ``batched_calculator`` to an ensemble loader such as those for HIPPYNN, MACE and UMA.
This example handles up to eight paths per task.

.. code-block:: json

   {
     "batched_calculator": "alframework.ml_interfaces.hippynn.load_hippynn_batched_ensemble",
     "driver": {"strategy": "batched", "engine": "torchsim"},
     "batching": {"batch_size": 8},
     "N_neb": 9,
     "neb_steps": 50,
     "max_iter": 20,
     "Escut": 0.5,
     "Fscut": 0.3
   }

After each round, ALF scores every image, including the reactant and product. Each path
stops at the first round with an eligible image and returns the highest-ranked eligible
image from that round. Ties go to the image closest to the reactant in the sequence.

If no image qualifies, optimization continues from the current path unless the path
has converged, reached ``max_iter`` rounds or failed the distance check for every image.
In those cases the path stops without a candidate. Convergence requires the NEB force
on every atom to fall below 0.04 eV/Å.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Field
     - Meaning
   * - ``N_neb``
     - Number of intermediate images, at least one. The two endpoints are extra.
   * - ``neb_steps``
     - Maximum number of optimizer steps per round.
   * - ``max_iter``
     - Maximum number of rounds per path.
   * - ``neb_interpolation``
     - How a path starts. ``"idpp"`` (default) uses the image-dependent pair
       potential (`Smidstrup et al., 2014 <https://doi.org/10.1063/1.4878664>`__) to
       reduce close contacts. ``"linear"`` moves each atom along
       a straight line. Both take the nearest periodic image of each atom.
   * - ``neb_through_ts``
     - Set to ``true`` to start each path through the builder's transition state. It becomes
       the middle image, or the first of the two middle images for even ``N_neb``. It moves
       during optimization. This option requires ``N_neb`` of at least 3 and defaults to ``false``.
   * - ``Escut``, ``Fscut``, ``acquisition``
     - By default, an image qualifies if the energy spread exceeds ``Escut`` (eV), the
       mean force spread exceeds ``Fscut`` (eV/Å) or the maximum force spread exceeds
       ``3 * Fscut``. The largest ratio of spread to cutoff sets the rank. See
       :doc:`acquisition` for other eligibility and ranking options. Only ``first_trigger``
       selection is supported. Omit ``acquisition.force_atoms`` and ``Fmmult``.
   * - ``distcut``
     - Optional minimum interatomic distance in Å. With this setting, ALF rejects images
       with a closer pair and stops the path if it rejects every image in a round.
       Set ``acquisition.distcut_frames`` to ``"label"`` to make close contacts eligible
       even below the uncertainty cutoffs. By default there is no distance cutoff.

**Batch size.** A full batch contains ``batching.batch_size * (N_neb + 2)`` images, 88 in
the configuration above. Reduce ``batching.batch_size`` to save memory without changing
the path resolution. Reactions can differ in size and composition. If the evaluator fixes
``charge`` and ``spin`` for the batch, a conflicting state in the molecule metadata or
the reactant's ``atoms.info`` stops the task.

**Differences from** ``reactive_sampling``. TorchSim optimizes with FIRE, while the ASE sampler
uses BFGS, so the same ``neb_steps`` relaxes a path by a different amount. The ASE sampler returns
the first image over a cutoff, counted from the reactant. There is no dimer search, so
remove ``reactive_sampling_method`` values that ask for one. Both keep the cell fixed, hold atoms
under ``FixAtoms`` in place and label images without constraints.

**Outcomes.** Check ``trajectory_outcome`` for each path. An ``"eligible"`` path returns an
image. A ``"completed"`` path reached convergence or the round limit without selecting one.
A ``"rejected"`` path had a round in which every image failed the distance check. A
``"failed"`` path records the reason in ``sampling_error`` and the other paths continue.
If every path fails, the task reports the first path's error.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Metadata
     - Meaning
   * - ``neb_image``
     - Index of the selected image, or ``None`` if none qualified. The reactant is 0 and
       the product is ``N_neb + 1``.
   * - ``neb_rounds``
     - Rounds the path ran.
   * - ``neb_converged``
     - Whether the path had converged when it stopped.
   * - ``neb_energies_eV``
     - The ensemble's mean energy of every image in the last round, from the reactant to
       the product. For a converged path, the highest minus the first estimates the barrier.

.. _samplers-pool-scoring:

Pool Scoring
------------

``pool_scoring_task`` evaluates each input once at step zero and applies
:doc:`acquisition` to the unchanged geometry. Use the
:ref:`builders-external-geometry` to supply structures. Keep the input files
fixed and write the new QM labels to a separate directory. ALF refuses
``sources`` that match the run's own ``h5_path``, since each stored label
would come back as a new frame.

For example, set these fields in the master configuration.

.. code-block:: json

   {
     "builder_task": "alframework.builders.external_geometry_builder.external_geometry_builder_task",
     "sampler_task": "alframework.samplers.pool_sampling.pool_scoring_task",
     "retraining": {"after": 2000, "counts": "sampled"}
   }

In the builder configuration, read all shards of a label store in a
:ref:`shuffled order <builders-repeated-frames>`. The order continues
across the bootstrap and later model generations.

.. code-block:: json

   {
     "sources": ["h5store/data-*.h5"],
     "selection_mode": "shuffled"
   }

This sampler configuration scores up to 64 structures per task. It rejects
contacts below 0.7 Å and uses energy and force spread cutoffs of 0.5 eV and
0.3 eV/Å. Each cohort of 500 structures uses one model generation and sends
up to 10 eligible frames to QM.

.. code-block:: json

   {
     "ase_calculator": "alframework.ml_interfaces.hippynn.HIPNN_ASE_load_ensemble",
     "batching": {"batch_size": 64, "partial_policy": "timeout", "max_wait_seconds": 5.0},
     "Escut": 0.5,
     "Fscut": 0.3,
     "distcut": 0.7,
     "acquisition": {"selection": {"mode": "cohort_top_k", "cohort_size": 500, "k": 10}}
   }

You can also set ``sizing.trajectories_per_sampler_task`` in the master
configuration and omit ``batching.batch_size`` in the sampler. For pool
scoring, this counts structures per task. Keep ``partial_policy`` and
``max_wait_seconds`` in the sampler's ``batching`` block.

* ``first_trigger`` (the default) sends every eligible, previously unsent
  frame to QM as results arrive.
* ``cohort_top_k`` selects up to ``k`` distinct, previously unsent frames
  when the cohort finishes. The default ``top_k`` selector takes the
  highest scores. To favor diverse geometries within one nonperiodic
  composition, set ``selector`` to ``"fps"`` and
  ``max_candidates_per_trajectory`` to ``1``.

For packed evaluation, use a ``batched_calculator`` with ``driver.engine``
set to ``"torchsim"`` or ``"alchemi"`` as in `Multi-Trajectory Sampling`_.
Pool scoring supports ground-state models. Leave out dynamics settings,
sampling windows, runtime screens, uncertainty bias and LAMMPS.
``final_frame``, ``trajectory_policy: "continue"``, ``adaptive_ntk`` and
``acquisition.force_atoms`` are unavailable.

**Repeated frames and restarts.** The external geometry builder identifies
each source frame by the file's SHA-256, HDF5 group and frame number. The
coordinator records these identities beside the status file before passing
frames to QM. For ``status.txt``, keep ``status-pool-frames.jsonl`` with it
across restarts. Active selection skips a frame while it waits for QM and
once its QM task ends, whether or not the label converged. If the run stops
or the worker is lost first, the frame can be selected again when the
builder returns to it. After three such attempts, selection skips it.

The status file counts the recorded frames in ``pool_frames_sent``. ALF
stops at startup if the record holds fewer, or if it belongs to an earlier
run whose status file and labels are gone. To start over in the same
directory, delete the record with the other outputs.

The record compares source identities only. Identical geometries at
different frame numbers or inputs without a source identity can be sent more
than once.

The bootstrap follows its usual seed and retry rules. Its frames also go
into the record so active selection skips them. For a fixed number of
distinct bootstrap seeds, use ``finite_bootstrap`` with shuffled sources
and keep ``bootstrap_set`` plus any spares within the pool size.

With the :ref:`retraining rule <batching-retraining>` above, ALF can retrain
once 2,000 sampled structures have resolved and at least one new label
has converged. A selected structure counts when its QM task finishes.

**When the pool runs out.** The builder can make more passes through the same
pool, since a new model can find other frames eligible. When the newest model
has scored every frame and none is left that it could select, ALF stops
building and waits for the remaining QM tasks. It trains on any new labels,
even fewer than ``retraining.after``, and scores the pool with the new model.
If that model selects nothing either, the run ends before
``maximum_stored_labels``. To continue with more structures, add files to
``sources`` and start the run again.

Related Examples
----------------

.. list-table::
   :header-rows: 1
   :widths: 30 45 25

   * - Example
     - Sampler task
     - Notes
   * - ``examples/simple_water``
     - ``alframework.samplers.mlmd_sampling.simple_mlmd_sampling_task``
     - HIPPYNN ensemble MLMD sampling.
   * - ``examples/simple_water_multi_builder``
     - ``alframework.samplers.batched_mlmd.mlmd_trajectories_task``
     - Up to five trajectories per task with TorchSim. See :ref:`water-batched-dynamics`.
   * - ``examples/large_scale``
     - ``alframework.samplers.batched_mlmd.mlmd_trajectories_task``
     - Batched TorchSim sampling for large runs.
   * - ``examples/surface_training``
     - ``alframework.samplers.batched_mlmd.mlmd_trajectories_task``
     - Fixed-cell slab dynamics with frozen atoms, the surface anomaly check, and
       frame selection by force spread on chosen atoms.
   * - ``examples/AcAc_excited_pyseqm`` and ``examples/CPP_excited_gpu4pyscf``
     - ``alframework.samplers.batched_mlmd.mlmd_trajectories_task``
     - Excited-state sampling with ALCHEMI and the bond check.
   * - ``examples/mace_fine_tuning`` and ``examples/uma_fine_tuning``
     - ``alframework.samplers.batched_mlmd.mlmd_trajectories_task``
     - TorchSim sampling with fine-tuned foundation models.
   * - ``examples/molten_salt``
     - ``alframework.samplers.mlmd_sampling.simple_mlmd_sampling_task``
     - MLMD sampling for periodic ionic systems.
   * - ``examples/UO2``
     - ``alframework.samplers.mlmd_sampling.simple_mlmd_sampling_task``
     - Uses ``use_potential_specific_code: "neurochem"``.
   * - ``examples/IL``
     - ``alframework.samplers.mlmd_sampling.simple_mlmd_sampling_task``
     - MLMD sampling for ionic-liquid style mixtures.
   * - ``examples/periodic_water``, ``examples/seeded_active_learning``, and ``examples/fine_tuning``
     - ``alframework.samplers.mlmd_sampling.simple_mlmd_sampling_task``
     - One trajectory per task with HIPPYNN models.
   * - ``examples/periodic_polymer_lammps``
     - ``alframework.samplers.batched_mlmd.mlmd_trajectories_task``
     - LAMMPS dynamics of periodic polymer boxes, dumping each atom's energy spread. See
       :doc:`samplers_lammps`.
   * - ``examples/reactive_sampling``
     - ``alframework.samplers.reactive_sampler.reactive_sampling``
     - NEB/dimer-style reaction-pathway sampling. ``master_config_batched.json`` uses
       ``alframework.samplers.batched_reactive.batched_reactive_task``.
   * - ``examples/reactive_sampling`` (``master_config_uccsdt_pool.json``)
     - ``alframework.samplers.pool_sampling.pool_scoring_task``
     - Selecting stored geometries for relabeling.

Sampler API Links
-----------------

Sampler task paths in ``sampler_task`` stay the same. Python code that imports
engines or shared helpers directly should use the paths below. Previous module
paths still import and emit a warning with the new path.

* :doc:`Samplers package API <../api_documentation/alframework.samplers>`
* :doc:`MLMD sampling module <../api_documentation/alframework.samplers.mlmd_sampling>`
* :doc:`Multi-trajectory MLMD module <../api_documentation/alframework.samplers.batched_mlmd>`
* :doc:`UDD sampling module <../api_documentation/alframework.samplers.udd_sampling>`
* :doc:`Batched reactive module <../api_documentation/alframework.samplers.batched_reactive>`
* :doc:`Acquisition module <../api_documentation/alframework.samplers.acquisition>`
* :doc:`Engine factory module <../api_documentation/alframework.samplers.engines.factory>`
* :doc:`ASE engine module <../api_documentation/alframework.samplers.engines.ase>`
* :doc:`TorchSim engine module <../api_documentation/alframework.samplers.engines.torchsim>`
* :doc:`ALCHEMI engine module <../api_documentation/alframework.samplers.engines.alchemi>`
* :doc:`Shared packed engine module <../api_documentation/alframework.samplers.engines.packed>`
* :doc:`Dynamics biases module <../api_documentation/alframework.samplers.engines.biases>` (wells and UDD)
* :doc:`LAMMPS engine module <../api_documentation/alframework.samplers.engines.lammps>`
* :doc:`ML-IAP ensemble module <../api_documentation/alframework.ml_interfaces.mliap>`
* :doc:`Velocity initialization module <../api_documentation/alframework.tools.velocities>`
* :doc:`Geometry module <../api_documentation/alframework.tools.geometry>`
* :doc:`Reactive sampler module <../api_documentation/alframework.samplers.reactive_sampler>`
* :doc:`Pool scoring module <../api_documentation/alframework.samplers.pool_sampling>`
* :doc:`Pool ledger module <../api_documentation/alframework.tools.pool_ledger>`
* :doc:`ASE ensemble calculator module <../api_documentation/alframework.samplers.ASE_ensemble_constructor>`

.. toctree::
   :maxdepth: 1

   samplers_lammps

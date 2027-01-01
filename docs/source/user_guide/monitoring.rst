Monitoring A Run
================

An ALF run is a long-lived coordinator process and the Parsl tasks it starts. This page lists where to
look while it runs, and what each source tells you.

The Coordinator's Output
------------------------

When it starts, the coordinator prints ALF's version (with its git commit when ALF runs from a checkout),
the capacity report, and any warnings, such as configuration keys that nothing reads (see
:ref:`configuration-check`). Then every loop, every ``poll_interval`` seconds (60 by default), it prints
the state of each task queue: builders, samplers, QM, and ML, with counts of queued, running, and
finished tasks. With the multi-node training tasks, lines starting ``Training 0003:`` report a training's
members as they finish. When the run stops at its label budget, it prints what it stored and what it
dropped. Keep this output, for example by redirecting it to a file or running the coordinator under
``nohup``.

The Status File
---------------

``status_path`` in the master configuration, ``status.txt`` in most examples, is rewritten every loop.
It holds the current model, training, shard, and molecule IDs, the number of labels stored so far
(``lifetime_stored_labels``), and counts of failed tasks and structures by stage. A restart reads it,
so don't edit it while the coordinator runs. See :ref:`configuration-restarts`.

Rising failure counts are the first sign of trouble: ``lifetime_failed_QM_structures`` for labels that
didn't converge, and ``lifetime_failed_sampler_structures`` for trajectories that ended in error.
``lifetime_failed_ML_tasks`` counts trainings that gave no model, because the task or one of its
ensemble members failed. ALF prints which, and sampling continues with the older model.

Beside the status file, ``alf_versions.jsonl`` gets one line each time the coordinator starts the run: the
time, ALF's version and, from a git checkout, its commit and whether tracked files had uncommitted
changes. A run restarted on newer code lists every version it used, and the run report includes them.

.. _monitoring-adaptive:

Adaptive Builder Choices
~~~~~~~~~~~~~~~~~~~~~~~~

For the :ref:`adaptive builder <builders-adaptive>`, two status fields explain
why some recipes appear more often than others.

* ``adaptive_recipe_probabilities`` gives each recipe's draw probability.
* ``adaptive_recipe_counts`` gives ``[labels, trials]``. Labels count
  frames selected for QM. Both counts can be fractional because ALF
  multiplies them by ``adaptive_memory`` when it promotes a model.

With factors, both fields use ``{factor: {level: ...}}``. The probabilities
apply to individual levels before exclusions. A structure's metadata
records the selected combination in ``adaptive_recipe`` and its probability
after exclusions in ``adaptive_recipe_probability``.

If a recipe yields few labels, check for failed builds as well as rejected
or failed trajectories. ALF reports the first missing structure for each
choice. A whole builder task failure increments ``lifetime_failed_builder_tasks``.
The trajectory summary shows overall outcomes. To identify a particular
recipe, check ``adaptive_recipe`` in the sampler result's metadata.

.. _monitoring-revisit:

Saved Frames For Revisits
~~~~~~~~~~~~~~~~~~~~~~~~~

Keep the :ref:`revisit builder <builders-revisit>` directory with the status
file when you move a run. For ``status.txt``, the directory is
``status.txt.revisit_frames/``.

* ``model-<id>.json`` lists the saved frames available to a model, their
  ranking scores and the shards that contain their labels.
* ``selected-<shard>-<number>.pkl`` holds the sampled structures and
  builder metadata needed to start new trajectories.

Each ensemble member stores ``revisit_rows.json`` in its model directory.
On restart, ALF rebuilds older indexes (versions 1 and 2) from the saved
frames and these records. It includes a frame only if more than half of the
members trained on its row. Keep every member's records. If ALF cannot
verify all the splits when building an index, other recipes supply the
structures until a later model has eligible frames.

ALF removes older saved frames as it promotes models. Increasing ``recent_rounds``
cannot restore discarded frames. Enabling revisits partway through a run
only makes subsequently saved frames available. The label files alone
lack the information needed to reconstruct them.

Sampling
--------

With ``trajectory_summary_path`` set in the master configuration, the coordinator appends one row per
trajectory: how it ended, when, its peak uncertainties, and its electronic state. This is the file to
tune uncertainty cutoffs from: if almost every trajectory triggers at once, the cutoffs are too low for
the current model; if most run to the end without triggering, QM runs short of work. The progress plots
below are drawn from the same data. A rejected trajectory's ``reason`` says why:
``distcut``, when two atoms came closer than the sampler's ``distcut``, or the reason a topology or physical-force
screen gave.

The single-structure and multi-trajectory MLMD samplers also record the initial and final
kinetic temperatures and the last thermostat target as
``initial_kinetic_temperature_K``, ``kinetic_temperature_K`` and
``thermostat_temperature_K``. Compare these when short trajectories stop before
warming up; the target is not a measurement of the actual kinetic temperature.
See :ref:`samplers-initial-velocities` for optional thermal starts.

.. _monitoring-new-species:

New Species
~~~~~~~~~~~

To find possible products and intermediates, add ``species_tracking`` to the master
configuration. Tracking alone leaves sampling and labeling unchanged. For optional
QM calculations on the molecules you find, see :ref:`monitoring-species-checks`.

.. code-block:: json

   {"species_tracking": {"directory": "species"}}

ALF identifies the starting species from the structures it sends to the sampler.
For reactions it uses the reactant and product, excluding the transition state.
List additional reference files under ``known``, as in the
:ref:`reactive sampling example <reactive-tracking-example>`.
ALF marks a species as new when it first sees it in a sampler result and has no
match among the starting or reference species.

Run ``--check_config`` to check the settings and reference files. Then start the run
as usual. A new run starts writing to ``species/`` after the first usable frame.

**What to open first**

1. Open ``common_species.xyz`` to inspect recurring species, most frequent first.
   By default, a species qualifies if it appears in at least 1% of recorded frames.
   ALF removes the file when the list is empty.
2. Look up a species by name in ``species.json``. Its ``frames`` count tells you how
   many frames contained it. Three copies in one frame count once. Divide by the
   top-level ``frames`` to get its share. For example, a species seen in 5 of 500 frames
   meets the default threshold, even if all five came from an earlier model.
3. Open ``new_species.xyz`` to see rare species too. ALF appends one example of each
   new species and keeps it even if the species later becomes known. Molecules
   that cross a periodic boundary appear in one piece.

The counts describe how often ALF observed a species. They cannot establish a
reaction yield or lifetime. An NEB image can catch a bond forming or breaking,
and intermediates can disappear between recorded frames.

**Which frames count?** ALF reads at most one frame per sampler result, before
cohort selection. It uses the candidate returned for labeling or, if there is none,
the final geometry in the metadata of a completed or eligible trajectory. It skips
frames flagged for close contacts (``distcrit``), even when sent for labeling.
With ``returned_metadata`` set to ``"compact"``, only returned candidates are available.
Leave ``data_by_reference.sampler_frames`` off so the coordinator receives the frames.

**How ALF identifies species.** A name such as ``C2H6O-0b63df0d01`` combines the
formula with a code for which atoms are bonded. Conformers, stereoisomers, charge
states and spin states with the same connectivity share a name. ALF leaves a group
unnamed if a distance falls between the two bond thresholds, the group has more
than 1,000 atoms or it bonds to its own periodic images. These frames still count
toward the total. ``frames_with_unnamed`` counts frames with at least one such group.

In ``species.json``, ``source`` identifies a reference file (``known``), a starting
structure (``builder``) or a new species (``sampled``). For a new species, check
``first_molecule_id`` and ``started_from`` to find the first trajectory and its
starting species. ``first_model`` identifies the model that sampled the structure,
even if ALF trained a new model after building it. If the sampler returns no model
ID, ALF uses the number in the molecule ID or records ``null`` if neither is available.
Restarting preserves earlier ``first_model`` values.

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - Setting
     - Meaning
   * - ``directory``
     - Required output directory. Relative paths here and in ``known`` start at
       ``master_directory`` or, if omitted, the working directory.
   * - ``known``
     - Optional list of structure files, for example ``["references/*.xyz"]``.
       Each pattern must match at least one file. ALF reads all frames with ASE at startup.
   * - ``common_fraction``
     - Minimum share of recorded frames for ``common_species.xyz``. Set a value above 0
       and at most 1. The default is ``0.01`` (1%).
   * - ``bond_scales``
     - Two positive, nondecreasing multiples of the sum of the atoms' covalent radii.
       With the default ``[1.25, 1.35]``, distances up to 1.25 times the sum indicate
       a bond and distances at or above 1.35 times the sum indicate no bond.
   * - ``unbonded_elements``
     - Optional list of element symbols to treat as isolated atoms. For example,
       ``["Li"]`` prevents short contacts with solvent molecules from counting as bonds.
   * - ``confirm``
     - Optional settings for checking the species in ``common_species.xyz`` with QM. Off by
       default. See :ref:`monitoring-species-checks`.

**Restarting.** Reuse the directory to keep the counts from the same run. Choose a new
directory if you change ``bond_scales`` or ``unbonded_elements``. To mark a species
as known, add its example to a ``known`` file and restart. A later builder input can
also make it known.

Change ``common_fraction`` and restart to update ``common_species.xyz`` before sampling
resumes. Keep ``new_species.xyz`` alongside ``species.json`` so ALF can retrieve examples
that now qualify. If an example is missing, its counts remain in ``species.json`` and
ALF can add it to the short list when the species appears again.

**If counts look incomplete.** ALF spaces out writes as the record grows and saves
pending changes on normal exit. A crash can lose recent counts. ALF warns once
about recording errors. It skips a malformed frame and keeps the counts and examples
from other results in the same batch.

At 100,000 new species ALF warns and stops adding new ones while continuing to
count those already recorded. Identifying large molecules can slow the coordinator.
Check the :ref:`coordinator loop <monitoring-coordinator-loop>` on large runs.

.. _monitoring-species-checks:

Checking New Species With QM
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Use QM to check whether a new molecule keeps its bonds. The model relaxes the molecule,
and ALF then follows the QM forces to a nearby stationary point. Add ``confirm`` to
``species_tracking`` in the master configuration.
An empty object enables the checks with the default settings.

.. code-block:: json

   {"species_tracking": {"directory": "species", "confirm": {}}}

**Before you start.** Use a ground-state sampler with ``ase_calculator`` or
``batched_calculator``. Omit the entire ``data_by_reference`` block. The coordinator
needs both sampled frames and QM results, and ALF rejects a block with both
handoffs disabled. In :ref:`properties_list <configuration-property-names>`,
include energy (``energy`` or ``E0``) and forces (``forces`` or ``F0``). Set nonzero
multipliers to store them in eV and eV/Å. Use ``1.0`` for values already in those units.
If you declare ``label_units``, use the same units. Run ``--check_config`` before
starting or restarting. See :ref:`configuration-check`.

**Which molecules get checked?** When a model becomes current, ALF selects unconfirmed
species that meet ``common_fraction``, most frequent first. It skips single atoms and
species with a check in progress, even across model changes. Species that qualify
after selection wait for the next model. Each model can check a species once. Later
models can retry it while it still qualifies and has checks left.

1. The sampler relaxes one example of each selected molecule in isolation with
   BFGS. It uses the ensemble's mean forces without the sampler's bias.
2. ALF applies the tracking rules to the relaxed geometry. Only a converged
   relaxation with the original connectivity proceeds to QM.
3. The campaign's QM labeler performs a single-point calculation at the relaxed
   geometry. ALF confirms the species if :ref:`label storage <configuration-storable-labels>`
   accepts the result and the largest force magnitude on any atom is at most
   ``max_force_eV_A``.
4. If a force is larger, ALF moves the atoms by up to 0.1 Å along the QM forces and
   labels the new geometry. This repeats until the forces are small, a bond breaks or
   forms, or the check reaches ``max_qm_per_check``. The next model continues from the
   last geometry without relaxing it again.

ALF estimates the model's Hessian at the start, so a better model usually needs fewer
QM calculations. The steps always point downhill on the QM surface.

**Label budget.** Every accepted label along the way joins the training data and counts
toward :ref:`retraining <batching-retraining>` and ``maximum_stored_labels``. One model
can add up to ``max_checks_per_model`` times ``max_qm_per_check`` labels. Lower either
setting or raise ``common_fraction`` to reduce the work. Each model adds at most one
sampler task, which relaxes the molecules in sequence. BFGS gets expensive for large
molecules because its matrix diagonalization cost grows with the cube of the atom count.
The Hessian takes six model evaluations per atom. ALF skips it above 200 atoms, which
can take more QM calculations.

.. list-table::
   :header-rows: 1
   :widths: 32 68

   * - Setting in ``confirm``
     - Meaning
   * - ``max_force_eV_A``
     - Positive QM force limit in eV/Å. The default is ``0.1``. The relaxation
       targets half this value (``0.05`` eV/Å by default).
   * - ``max_checks_per_model``
     - Maximum number of species to try with one model. Positive integer, default ``10``.
   * - ``max_checks_per_species``
     - Maximum number of checks per species across all models. Positive integer,
       default ``3``. Recorded failures and relaxations that never reach QM count too.
   * - ``max_qm_per_check``
     - Maximum number of QM calculations in one check. Positive integer, default ``20``.
       Use ``1`` to check only the model's relaxed geometry.
   * - ``states``
     - Charge and multiplicity by formula or full species name. By default, ALF
       assumes neutral singlets, and doublets for molecules with an odd electron count.
   * - ``vacuum_A``
     - Positive length in Å added to the molecular extent along each axis when
       building a box. The default is ``15`` Å total per axis.

**Charge and spin.** ALF checks neutral molecules as singlets, or as doublets if they
have an odd number of electrons. When QM doesn't converge for a singlet, as is common for
diradicals, the check goes on as a triplet. ALF doesn't compare the energies of the two
states. Look at ``mult`` in the output to see which one it used.

Set ``states`` inside ``confirm`` for ions, for other multiplicities and to keep a
molecule in one state. This example requests triplet oxygen and the hydroxide ion.

.. code-block:: json

   {
     "species_tracking": {
       "directory": "species",
       "confirm": {"states": {"O2": {"mult": 3}, "OH": {"charge": -1}}}
     }
   }

A full name from ``species.json`` overrides a formula for that connectivity.
Give ``charge`` (default ``0``) and ``mult`` (default ``1``) in the value. Leave
the charge out of the formula. List each formula once, since ``OH`` and ``HO``
refer to the same atoms.

Choose a state the model and QM method both support. Specifying a state cannot
make a model distinguish charges or spins it ignores. Such a model trains on the labels
of every state together. The labeler must take the state from each structure, return the
requested ``charge`` and ``mult`` in the molecule metadata and preserve elements,
atom order, positions, cell and periodicity. A mismatch or missing state makes
that check fail and excludes its label from training. Other labels in the batch
are processed independently.

**Runs with a cell.** ALF centers the molecule in its own box. If the original
frame was periodic along any axis, the box is periodic along all three. For a
charged molecule ALF uses the longest side for all three axes. Increase ``vacuum_A``
if your model requires each side to exceed twice its cutoff. Check that the
campaign's QM settings suit an isolated molecule. With ``kpoint_spacing_A_inv``
the box gets one k-point per axis. Fixed meshes and smearing still apply.
VASP's ``slab_dipole_correction`` skips these molecules.

**Interpreting results.** A confirmed species kept its bonds on the way down to a
geometry with small QM forces. Small forces cannot distinguish a minimum from a saddle
point or establish stability in the original solvent, on a surface or relative to other
species. A check that ends with large forces ran out of calculations. It does not rule
out a nearby QM minimum.

A ``changed`` check does not rule one out either. A molecule in a shallow minimum can
keep its bonds from one starting geometry and lose them from another. If ``qm_calls`` is
zero, only the model changed it, and a better model may not. Raise
``max_checks_per_species`` and restart to give such a molecule more checks.

Look beside ``species.json`` for two files. In ``species_checks.json``, look up a
species by name to see its checks, oldest first. Each entry records the model,
charge, multiplicity, force limit, number of QM calculations (``qm_calls``) and
``outcome``. For confirmed species,
``confirmed_species.xyz`` contains the relaxed geometry, charge, multiplicity,
QM energy (``qm_energy_eV``) and largest QM force magnitude (``qm_max_force_eV_A``).

.. list-table::
   :header-rows: 1
   :widths: 24 76

   * - Outcome
     - Meaning
   * - ``confirmed``
     - Storage accepted the label and every QM force magnitude met the limit.
   * - ``large_force``
     - At least one QM force magnitude still exceeded the limit after ``max_qm_per_check``
       calculations.
   * - ``changed``
     - The molecule split, rearranged or had unclear bonds. See ``became`` for the
       resulting species (``null`` for an unnamed group). If ``qm_calls`` is zero, this
       happened in the model's relaxation, and otherwise on the way down in QM.
   * - ``not_relaxed``
     - The model relaxation kept the connectivity but missed its force target
       after 500 optimizer steps.
   * - ``failed``
     - A model evaluation failed or QM returned no usable label. See ``error``.
   * - ``running``
     - The check has QM forces and needs another calculation.
   * - ``pending``
     - QM returned forces. ALF is waiting for label storage to accept or reject the result.

**Restarting.** Changes to ``species_tracking`` take effect on restart. Keep
``species_checks.json`` with the run. ALF reconciles pending results with :ref:`held
labels <configuration-restarts>`, goes on with unfinished checks from their last QM
geometry and can retry checks without a saved label. If ALF cannot save a QM result to
the check record, it retries before publishing the label shard. If that fails, restore
write access and restart with the held labels in place.

ALF can rebuild ``confirmed_species.xyz`` from saved geometries after an interrupted
export. Keep the original XYZ file for older checks without coordinates. If an
older example lacks the ``boxed`` or ``periodic`` flag, ALF keeps its counts and
waits for another observation before checking it.

You can adjust check budgets and add states for species that have never been
checked. For saved checks, keep the original charge, multiplicity and
``max_force_eV_A``. ALF stops if they differ or an older check lacks the force
limit. To repeat checks, move ``species_checks.json`` and any ``confirmed_species.xyz``
outside the tracking directory. Keep ``species.json`` and the example files.
Repeating checks can spend more of the label budget.

.. _samplers-progress-plots:

Progress Plots
~~~~~~~~~~~~~~

Progress plots show how sampling changes as the model improves, with one box per model.
They work with all samplers, in batches, and with several electronic states. To turn them
on, add this to the master config:

.. code-block:: json

   {
     "plotting_utility": "alframework.tools.plotting.analysis_plot",
     "plot_dir": "status_plots/",
     "trajectory_summary_path": "status_plots/trajectories.jsonl",
     "update_plots_every": 30
   }

With ``trajectory_summary_path``, the coordinator appends one small row per trajectory to
that file, from metadata it already receives, and plots read only that file. Each row has the
trajectory's outcome, state, times, and its last and peak ``Es``, ``Fs``, and ``Fsmax``, plus
``gap_std`` and ``peak_gap_std`` when ``gap_uncertainty`` is set, and with adjacent pairs,
``gap_lower_state`` for the pair whose spread was largest on the last frame. Those peaks are what to
compare with the cutoffs when tuning them. Prefer this to
``meta_dir``, particularly in large runs. ``meta_dir`` writes one file per trajectory into one
directory per task by default (see ``metadata_files`` and ``meta_dir_layout``), and plots then
reread all of them on each update. Without ``trajectory_summary_path``, plots read ``meta_dir`` if
it's set.

ALF writes these to ``plot_dir``, as ``analysis-plot-<name>.png``:

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - Name
     - Shows
   * - ``outcomes``
     - The share of each model's trajectories that were completed (ran to the end), eligible (gave QM
       a candidate), rejected, or failed. It's only available from samplers that record an outcome,
       which includes the multi-trajectory sampler. ``task_failed`` means a whole batched task failed.
   * - ``simtime``, ``log_simtime``
     - Simulated time per trajectory. This should grow as the model improves.
   * - ``realtime``, ``log_realtime``
     - Wall time per trajectory.
   * - ``Es``, ``Fs``, ``Fsmax``
     - Energy and force uncertainty, using each trajectory's peak when it's recorded. The title
       says which. With the sampler's cutoffs, a line marks each trigger threshold (``Escut``,
       ``Fscut``, and ``3 * Fscut`` for ``Fsmax``), and the title says what share of the latest
       model's trajectories passed it.
   * - ``gap_std``
     - Excited states with ``gap_uncertainty``: the spread of the gap, with ``gap_std_cut``.
   * - ``<name>-state<N>``
     - The same box plots for each selected state, when a run has more than one, however many.
   * - ``sampling-cost``
     - Simulated time spent per QM candidate, and the share of simulated time in trajectories
       that gave none. It shows what a cutoff costs in sampling, mostly with
       ``"trajectory_policy": "stop"``.
   * - ``rejections``
     - Each model's rejected trajectories by the reason recorded for them.
   * - ``cutoff-tuning``
     - With the cutoffs: for the latest four models, the share of trajectories whose peak would pass
       the thresholds if every cutoff were multiplied by a factor from 0.25 to 4, for the signals
       that trigger QM together and one by one. Trajectories stopped at their first trigger have
       peaks cut short, so above a factor of 1 the shares are lower bounds.
   * - ``trigger-time``
     - With the cutoffs: for the latest model, the simulated time when each trajectory stopped
       against its peak uncertainty over the threshold. Early triggers mean the model fails fast.

Plots are by ALF iteration (the model in use). Box plots show the middle half of each model's trajectories
with the median, whiskers from the 5th to
the 95th percentile, and a tick at the largest value, so a long tail doesn't hide the rest. The
cutoffs, ``Escut``, ``Fscut`` and ``gap_std_cut``, are read from the sampler config. Which signals
trigger QM follows the sampler's ``acquisition.eligibility``: energy and both force signals by default,
and the gap only when ``"gap"`` is listed (see :doc:`acquisition`). With a cutoff of ``0`` or none,
its line and the cutoff-tuning and trigger-time plots are left out.

A dashed line marks the first model in each sampling window. A plot with no data is skipped, and
ALF prints which ones it skipped.

What ``simtime`` means depends on ``trajectory_policy``. With ``stop``, trajectories stop at the
first frame that triggers, so it's the time until uncertainty got too high. With ``continue``, they
keep going, so it's the time until a screen rejected them or ``maxt``, and it can't exceed ``maxt``.

Each update rereads the whole summary file, so updates take longer and use more memory on the
coordinator's node as the run grows.

Each update runs in a new Python process (``python -m alframework.tools.progress_plots``), not in a
fork of the coordinator, so its memory doesn't grow with the labels the coordinator holds. That
process imports ``plotting_utility`` by its dotted name, using the coordinator's import path, and
receives the plot settings as JSON. A custom plotting utility must therefore be a function in an
importable module, not one defined in the script that starts ALF. If the previous update is still
running when the next one is due, ALF skips the new one and prints that it did.

Labels And Data
---------------

Stored labels are in the HDF5 shards under ``h5_dir``, one shard per retraining. Finished labels that
aren't stored yet wait in ``held_labels_dir``, so a crash doesn't lose them. QM tasks write each
structure's input, output, and scratch files under ``QM_scratch_dir``; look there when labels fail.

Training
--------

Each training writes an ensemble directory under ``model_path``, with one ``model-NN`` directory per
member. In each, ``training_log.txt`` has the epoch-by-epoch losses, and the final test errors, which are
the best quick check of model quality. HIPPYNN members also write ``training_summary.json`` with the same
numbers for reading by a program: ``final_metric`` (each split's metrics for the best model, from the final
test), ``metric`` (the best value of each metric), ``epoch_metric`` (each epoch's metrics), ``epoch_seconds``,
``epochs`` and ``split_counts``. Multi-node trainings also write a ``placement-*.json`` record per
member attempt: host, GPU, and start and end times. See :ref:`ml-multinode-training`.

Task Timeline
-------------

To measure how long each stage takes, set ``ALF_TASK_TIMELINE_DIR`` to a directory on shared storage in the
workers' environment (``worker_init``). ALF's builder, sampler, QM, and ML tasks then each append one JSON
line as they end, to ``<host>-<pid>.jsonl`` in that directory, so no two workers write to the same file.
Each line has ``stage``, ``task``, ``items`` (the number of structures), ``start`` and ``end`` (Unix
seconds), ``seconds``, ``outcome`` (``ok``, or the exception's class name), ``host``, ``pid``, the
Slurm job and Parsl block, pool and rank, and ``gpu_peak_gb``: the most GPU memory PyTorch had allocated
during the task, on the device that used the most, or ``null`` in a worker that doesn't use a GPU through
PyTorch. A task whose peak stands out from the others' shows what grew before a GPU ran out of memory. A stage's time is then its first task's start to its last
task's end, without the time a block spends idle. Tasks in your own modules are recorded if they are
declared with ``alframework.tools.tasks.alf_task`` (see :doc:`extending`), or decorated with
``alframework.tools.task_timeline.timed(stage)`` under ``@python_app``. With the variable
unset, nothing is written, and a line that can't be written is skipped without failing the task.

A task can also time its own parts with ``with alframework.tools.task_timeline.phase(name):``. Its line then
has ``phases``, seconds per part, and ``phase_imports``, the modules each part imported, which shows a part
spending its time on first imports. QM tasks that read sampled frames by reference (``data_by_reference``)
record ``read_frames``, ``load_labeler`` and ``label``, and ``write_labels`` when they also write their labels by
reference.

.. _monitoring-coordinator-loop:

Coordinator Loop
----------------

At scale the coordinator itself can be what a run waits for: it submits every task, collects every result
and writes the held labels, one pass of its loop after another. To see where its time goes, set
``coordinator_loop_path`` in the master configuration, such as ``"coordinator_loop.csv"``. Each pass then
appends one CSV row: its ``loop`` (``bootstrap`` or ``active``), ``start`` and ``seconds`` without its
sleep, the seconds in each phase (reloading the configuration files, submitting and collecting builders,
submitting and collecting sampling, submitting QM, holding finished labels, storing a shard, collecting
training results, progress plots, printing and writing status, checking the executors, and retiring
by-reference files), the ``sleep`` that followed, the QM results it held, and how much work was in flight
at its end. It is off by default, adds a few timer calls per pass when on, and a row that can't be written
stops the timing without stopping the run. A restarted coordinator appends to the same file.

When passes get longer and their sleeps no longer leave the loop idle, the coordinator limits the run, and
the busiest phase is where to look.

.. _monitoring-run-report:

Run Report
----------

A run report gathers these records into figures and one JSON summary. Make one for any run, finished or
still running, from its directory:

.. code-block:: bash

   python -m alframework.tools.run_report RUN_DIR [--out DIR] [--master master_config.json] [--timeline DIR]

It writes to ``RUN_DIR/run_report`` by default. To have the coordinator refresh it as the run goes, set
``"run_report": true`` in the master configuration (and ``run_report_dir`` to write elsewhere): each
progress-plot update (``update_plots_every``) then also remakes the report, in its own process, and skips an
update while the previous one still runs. It needs no plotting utility.

A *cycle* below is the model the run had when a task started, the same number as a trajectory's
``model``.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - File
     - Shows
   * - ``run-report-stages.png``
     - Tasks running in each stage over the run, with the waits for Parsl blocks shaded (from a block's
       submission to its stage's next task: the scheduler's queue and the block's startup) and a line where
       each model finished.
   * - ``run-report-task-times.png``
     - Each stage's task times per cycle, shortest to longest. A long top whisker is a straggler the whole
       stage waited for.
   * - ``run-report-spread.png``
     - The ensemble's energy, force and (excited states) gap spread per cycle, using each trajectory's peak:
       the median and 90th percentile, or one line per selected state when a run has several, and a panel for each
       uncertainty the model reports of its own (:ref:`acquisition-own-uncertainty`). Then the share
       of trajectories that gave QM a candidate, and the sampling GPU time per candidate, from the cycle's
       sampler tasks in the task timeline. All should fall as the models improve.
   * - ``run-report-labels.png``
     - Labels stored for each training round, and in total. The shard stored when a label budget stops the
       run is hatched and isn't counted as a round, since no model trained on it.
   * - ``run-report-training.png``
     - The last epoch's time and the final test errors per training round, one point per member, or for
       excited states, each state's energy and force errors as one line per state.
   * - ``run-report-health.png``
     - Each stage's peak GPU memory per task, the coordinator's memory over the run, and failed tasks.
   * - ``run-report-loop.png``
     - With ``coordinator_loop_path``: the share of the coordinator's loop time each phase took over the
       run, waiting included, and each pass's time without waiting.
   * - ``run_report.json``
     - The numbers behind the figures, plus each stage's task count, failures and time percentiles, the
       gaps between stages in each cycle, the block waits, hosts whose median task time is at least
       1.5 times their stage's, and the ALF version of each coordinator start.

It reads the task timeline (``task_timeline_dir`` in the master configuration, else
``ALF_TASK_TIMELINE_DIR``, else ``RUN_DIR/task_timeline``), Parsl's ``runinfo`` submit scripts, the
trajectory summary, the label shards (``h5_path``), the members' ``training_summary.json`` and, with
``ALF_LIGHTNING_STATS=1``, their per-rank ``lightning_stats``, the coordinator's memory samples
(``coordinator_memory_sample``), its loop timing (``coordinator_loop_path``), and ``alf_versions.jsonl``.
A figure whose records are missing is skipped, and ``run_report.json`` lists it under ``skipped``.

Parsl
-----

Parsl's own logs are under the ``runinfo`` directory of the run, one directory per coordinator start. A
block that fails to start, a worker that dies, or a scheduler error shows up there first. See
:doc:`parsl`.

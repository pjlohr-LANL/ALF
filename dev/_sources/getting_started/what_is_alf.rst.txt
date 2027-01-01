What Is ALF
===========

The **Active Learning Framework (ALF)** builds training datasets for machine-learned interatomic
potentials (MLIPs). It runs an active-learning loop: the current models drive sampling, frames
where their uncertainty is high are labeled with quantum chemistry, and the models are retrained on
the growing dataset, without a person in the loop. Uncertainty comes from an ensemble's disagreement
or from one model's own estimate.

ALF coordinates four kinds of task:

* **Builders** make starting structures.
* **Samplers** run molecular dynamics or search reaction paths and pick structures to label.
* **QM interfaces** compute reference energies, forces, and other properties.
* **ML interfaces** train or fine-tune one model or an ensemble.

**A run goes like this:**

1. Build starting structures (the bootstrap) and label them with the QM code of your choice.
2. Train an initial model or ensemble on those labels.
3. Sample new structures with molecular dynamics driven by the current model or ensemble.
4. Send frames whose uncertainty passes the acquisition criteria to QM for labeling.
5. Store converged labels in HDF5 shards.
6. Retrain once enough new converged labels have arrived (``retraining``), then sample with
   the updated models. Sampling and labeling continue during training.
7. Repeat until ``maximum_stored_labels`` is reached, or until you stop the run. The final models
   are used for production simulations outside ALF.

What ALF Can Do
---------------

* **Build starting structures.** Preview molecules, :ref:`metal complexes <builders-metal-complex>`,
  condensed phases, crystals with defects, surfaces with adsorbates and ligand-capped quantum dots
  with ``--test_builder``. See :doc:`../user_guide/builders`.
* **Steer sampling.** Use uncertainty-driven dynamics, confining potentials or gap-seeking.
  Switch methods as the dataset grows with :ref:`sampling windows <samplers-sampling-windows>`.
  For reactions, :ref:`optimize several paths together <samplers-batched-reactive>`.
* **Choose what to label.** Set thresholds or rank frames within a trajectory or across
  trajectories. See :doc:`../user_guide/acquisition` and :doc:`../user_guide/uncertainty_sources`.
* **Compute reference labels.** Choose a :doc:`QM interface <../user_guide/qm_interfaces>`,
  including :ref:`ADF and BAND through AMS <qm-ams>`, or use a foundation model as a
  :doc:`teacher <../user_guide/teacher_student>`.
* **Choose what to train on.** Use the full training split or :ref:`select a subset <training-selection>`
  for each ensemble member while keeping all stored labels.
* **Start from existing models.** :doc:`Fine-tune <../user_guide/fine_tuning>` a HIPPYNN
  ensemble or a foundation model such as MACE or UMA.
* **Model excited states.** Train multi-state models on TDDFT or semi-empirical labels.
  See :doc:`../user_guide/excited_states` for energy gaps and nonadiabatic coupling vectors.
* **Run at scale.** :doc:`Batch trajectories and QM calculations <../user_guide/batching>`,
  distribute ensemble members across nodes or train a member on several GPUs.
  See :doc:`../user_guide/parsl` and :doc:`../user_guide/running_at_scale`.

.. figure:: ../_static/alf.png
   :alt: Core ALF workflow from initial sampling (bootstrapping) to production-ready MLIP.
   :align: center
   :width: 85%

   Core ALF workflow from initial sampling (bootstrapping) to production-ready MLIP.



Overview Of The Workflow
------------------------

ALF uses a master process to orchestrate tasks and data flow between the core
stages. The process is typically launched with:

.. code-block:: bash

   python -m alframework --master master_config.json

The ``master_config.json`` file points to the other configuration files and task
definitions needed for each stage, so you can choose their names. In practice,
ALF uses five JSON files. The examples name them like this:

1. Master configuration --- ``master_config.json``
2. Builder configuration --- ``builder_config.json``
3. Sampler configuration --- ``mlmd_config.json``
4. ML configuration --- ``hippynn_config.json``
5. QM configuration --- ``orca_config.json``

.. figure:: ../_static/alf_architecture.png
   :alt: Overview of ALF's code structure.
   :align: center
   :width: 85%

   Overview of ALF's code structure.



Execution Model
---------------

ALF is integrated with Parsl for task execution, so jobs can be launched on
local resources or queued cluster resources depending on your Parsl config.
The master configuration names the Parsl config to use. Each example includes a
``parsl_configs.py`` template to edit for your system; start from one of these.

By default each task handles one structure. When a dynamics engine or QM code
can process many structures together, :doc:`../user_guide/batching` groups them
into wider tasks.

Testing Individual Stages
-------------------------

Before a run, validate the configuration, preview structures, and check a
single reference calculation:

.. code-block:: bash

   python -m alframework --master master_config.json --check_config
   python -m alframework --master master_config.json --test_builder
   python -m alframework --master master_config.json --test_qm

Use ``--test_ml`` once labeled training shards exist and ``--test_sampler``
once a model has been trained. See :ref:`stage-test-commands`.

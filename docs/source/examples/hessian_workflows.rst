.. _hessian-workflows:

Curvature Scoring And Hessian Training
======================================

**To find frames where the model is uncertain about energy curvature, keep
your energy and force labels.** A neural tangent kernel (NTK) can estimate
that uncertainty from one trained model. Ask QM for second derivatives
only if you want to train on curvature or include Hessian observations in
the NTK basis.

Choose a path through the CPU water example, then follow the
:ref:`common setup <water-hessian-setup>`.

.. list-table::
   :header-rows: 1
   :widths: 35 27 38

   * - Workflow
     - QM labels
     - What to look for
   * - :ref:`water-curvature-score`
     - Energy and forces
     - Two curvature scores in the trajectory metadata
   * - :ref:`water-hessian-training`
     - Add Hessian-vector products or a full Hessian
     - Product errors in the HIPPYNN training log
   * - :ref:`water-hessian-updates`
     - Continue the training example with the same labels
     - Up to two selections per five trajectories

.. _water-hessian-setup:

Start From The CPU Example
--------------------------

Install both extras once from the root of the ALF checkout.

.. code-block:: bash

   python -m pip install -e ".[full,torchsim]"

Start each of the first two workflows from the checkout root with a fresh
copy of :doc:`simple_water_multi_builder`. This keeps the two sets of labels
in separate directories.

.. code-block:: bash

   run_dir=$(mktemp -d)
   cp -R examples/simple_water_multi_builder/. "$run_dir/"
   cd "$run_dir"
   pwd

In the directory printed by ``pwd``, make two changes before running ALF.

* In ``master_config_cpu.json``, set ``"maximum_stored_labels": 15`` to stop
  after the initial fit on 15 water dimers.
* In ``hippynn_config_cpu.json``, add ``"record_ntk_training_split": true``
  to save the training rows used to prepare each model's basis.

For each JSON fragment below, add or replace the keys shown and keep the
rest of the file. Both samplers use member 0 of the two trained models.
For your own system, choose scales from validation errors and calibrate
cutoffs on held-out structures.

.. _water-curvature-score:

Score Curvature Without Hessian Labels
--------------------------------------

After :ref:`setup <water-hessian-setup>`, leave the QM settings unchanged.
Train the models, then fit the basis for member 0 with an energy scale of
0.05 eV and a force scale of 0.1 eV/Å.

.. code-block:: bash

   python -m alframework --master master_config_cpu.json --check_config
   OMP_NUM_THREADS=1 python -m alframework --master master_config_cpu.json
   python -m alframework.ml_interfaces.hippynn.ntk_basis prepare models_cpu/model-0000 \
       --member 0 --device cpu --energy-scale 0.05 --force-scale 0.1
   ls models_cpu/model-0000/model-00/ntk_basis.npz

In ``mlmd_config_cpu.json``, switch to the NTK loader and use four random
projections at each check. The sampler stops when the RMS uncertainty per
component of a Hessian-vector product first exceeds 0.5 eV/Å². The
example's ``distcut`` still rejects a frame if two atoms come closer than
0.7 Å.

.. code-block:: json

   {
     "batched_calculator": "alframework.ml_interfaces.hippynn.ntk_basis.load_hippynn_ground_state_ntk",
     "batched_calculator_options": {"member": 0, "hessian_probes": 4},
     "acquisition": {
       "strategy": "largest",
       "terms": {"curvature": {"uncertainty": "ntk_hvp_rms", "cutoff": 0.5}},
       "eligibility": ["curvature"]
     }
   }

Test one trajectory without sending frames to QM.

.. code-block:: bash

   python -m alframework --master master_config_cpu.json --check_config
   OMP_NUM_THREADS=1 python -m alframework --master master_config_cpu.json --test_sampler

Look for ``ntk_hessian`` and ``ntk_hvp_rms`` in the trajectory metadata
under ``sampling_cpu/task-*/``. The sampler computes both
:ref:`curvature scores <ntk-curvature-scores>` from the same projections.
If no frame crosses the cutoff, the trajectory ends without a selection.

.. _water-hessian-training:

Train On Hessian Products
--------------------------

Start from a fresh copy with the :ref:`two common settings <water-hessian-setup>`.
For a Hessian H and a dimensionless direction v, the product H·v gives the
negative directional derivative of the forces in eV/Å². This example stores
two such products and their directions per frame.

Replace ``properties_list`` in ``master_config_cpu.json``.

.. code-block:: json

   {
     "properties_list": {
       "E0": ["energy", "system", 1.0],
       "F0": ["forces", "atomic", 1.0],
       "hvp": ["products", "atomic", 1.0],
       "hvp_probes": ["directions", "atomic", 1.0]
     }
   }

In ``qm_config_pyscf_cpu.json``, request direct products from molecular
PySCF. The probe count here determines what goes into the training data.

.. code-block:: json

   {
     "hessian": {"method": "native_hvp"},
     "hessian_probes": {"count": 2, "seed": 0}
   }

In ``hippynn_config_cpu.json``, use the **stored dataset names**. These
are the first strings in the lists for ``hvp`` and ``hvp_probes``.

.. code-block:: json

   {
     "hvp_key": "products",
     "hvp_probe_key": "directions"
   }

Check for ``2 products via native_hvp`` in the configuration report, then
test one label.

.. code-block:: bash

   python -m alframework --master master_config_cpu.json --check_config
   OMP_NUM_THREADS=1 python -m alframework --master master_config_cpu.json --test_qm

In ``qm_test.h5``, the ``products`` and ``directions`` datasets each have
shape ``[1, 6, 2, 3]`` for one frame, six atoms, two probes and three
Cartesian components. Start training and check the log for the mean absolute
and root mean squared product errors, both in eV/Å².

.. code-block:: bash

   OMP_NUM_THREADS=1 python -m alframework --master master_config_cpu.json
   grep -E 'HVPMAE|HVPRMSE' models_cpu/model-0000/model-00/training_log.txt

**To try a full Hessian**, use a separate copy and make three changes to
the product example before running the same commands.

* In ``master_config_cpu.json``, replace ``hvp`` and ``hvp_probes`` with
  ``"hessian": ["H", "atomic_matrix", 1.0]``.
* In ``qm_config_pyscf_cpu.json``, set ``hessian.method`` to ``"native"``
  and remove ``hessian_probes``.
* In ``hippynn_config_cpu.json``, replace ``hvp_key`` and ``hvp_probe_key``
  with ``"hessian_key": "H"``.

With full Hessians, HIPPYNN draws a new direction at each evaluation and
reports the same two metrics. See :ref:`qm-hessian-labels` for other labelers and
:ref:`hippynn-hessian-training` for probe counts and loss weights.

.. _water-hessian-updates:

Rank Candidates With Adaptive NTK
---------------------------------

Continue in the directory where you trained on products. ALF screens
trajectories by force uncertainty, then ranks the candidates by curvature
uncertainty. After the first pick, it estimates how much uncertainty would
remain if QM labeled that frame and uses the updated scores for the second
pick. Both choices use the same trained model.

Include Hessian rows in the basis by supplying a Hessian scale of 0.5 eV/Å².
For a fine-tuned model, :ref:`hippynn-ntk-rows` explains how to fit these
rows automatically.

.. code-block:: bash

   python -m alframework.ml_interfaces.hippynn.ntk_basis prepare models_cpu/model-0000 \
       --member 0 --device cpu --energy-scale 0.05 --force-scale 0.1 \
       --hessian-scale 0.5 --sketch-dim 128

In ``mlmd_config_cpu.json``, take the first frame from each trajectory whose
RMS force uncertainty exceeds 0.005 eV/Å. With ``hessian_probes`` set to
zero, the coordinator ranks candidates using the eight Hessian projections
computed for each update.

.. code-block:: json

   {
     "batched_calculator": "alframework.ml_interfaces.hippynn.ntk_basis.load_hippynn_ground_state_ntk",
     "batched_calculator_options": {"member": 0, "hessian_probes": 0, "pick_hessian_probes": 8},
     "acquisition": {
       "strategy": "largest",
       "terms": {"force": {"uncertainty": "ntk_force_rms", "cutoff": 0.005}},
       "eligibility": ["force"],
       "selection": {
         "mode": "cohort_top_k", "selector": "adaptive_ntk", "ntk_score": "hvp_rms",
         "cohort_size": 5, "k": 2, "max_candidates_per_trajectory": 1
       }
     }
   }

To admit a candidate when **either** the force or curvature cutoff is
exceeded, set ``batched_calculator_options.hessian_probes`` to 4, add the
``curvature`` term from :ref:`water-curvature-score` to ``terms`` and set
``"eligibility": ["force", "curvature"]``.

In ``master_config_cpu.json``, raise the stopping threshold to 17 labels
and request another fit after two new labels.

.. code-block:: json

   {
     "maximum_stored_labels": 17,
     "retraining": {"after": 2}
   }

.. code-block:: bash

   python -m alframework --master master_config_cpu.json --check_config
   OMP_NUM_THREADS=1 python -m alframework --master master_config_cpu.json

ALF chooses up to two frames per five trajectories. Follow the cumulative
``selected`` count in the coordinator's ``cohorts`` output. If too few frames
pass the cutoff, ALF samples further cohorts. The trajectory files under
``sampling_cpu/`` record force scores before the coordinator makes its choices.

Before sampling with the next model, rerun the basis preparation command
with ``models_cpu/model-0001``. See :ref:`adaptive-ntk-selection` for the
ranking rules and :ref:`hessian-probe-settings` for the probe counts.

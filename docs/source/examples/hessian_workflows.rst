.. _hessian-workflows:

Curvature Scoring And Hessian Training
======================================

The neural tangent kernel (NTK) estimates how uncertain a model is about
energy curvature, even when it trained on energies and forces alone. You
need Hessian labels to train on curvature or to include those observations
in the NTK basis.

.. list-table::
   :header-rows: 1
   :widths: 48 25 27

   * - Goal
     - QM labels
     - Start here
   * - Screen frames by curvature uncertainty
     - Energy and forces
     - :ref:`water-curvature-score`
   * - Train HIPPYNN on curvature
     - Add products or a full Hessian
     - :ref:`water-hessian-training`
   * - Account for the curvature learned from each adaptive pick
     - Same Hessian form as training
     - :ref:`water-hessian-updates`

.. _water-hessian-setup:

Start From The CPU Example
--------------------------

Use :doc:`simple_water_multi_builder` with the ``full`` and ``torchsim``
extras installed. From the ALF checkout, make a fresh copy for each of the
first two paths. The third continues the second.

.. code-block:: bash

   run_dir=$(mktemp -d)
   cp -R examples/simple_water_multi_builder/. "$run_dir/"
   cd "$run_dir"

Apply each JSON fragment to the named file. Replace or add the keys shown and
keep the rest of the file. In both paths, set ``"maximum_stored_labels": 15``
in ``master_config_cpu.json`` so ALF stops after the initial training round.
Add ``"record_ntk_training_split": true`` to ``hippynn_config_cpu.json``
so you can prepare a basis for the trained model.

The scales and thresholds below illustrate the workflow. For a new model,
choose scales from validation errors and calibrate the cutoffs on held-out
structures. Both samplers use member 0.

.. _water-curvature-score:

Score Curvature Without Hessian Labels
--------------------------------------

After :ref:`setup <water-hessian-setup>`, keep the example's energy and force
labels. Train the models, then fit the
basis with energy and force scales of 0.05 eV and 0.1 eV/Å.

.. code-block:: bash

   python -m alframework --master master_config_cpu.json --check_config
   OMP_NUM_THREADS=1 python -m alframework --master master_config_cpu.json
   python -m alframework.ml_interfaces.hippynn.ntk_basis prepare models_cpu/model-0000 \
       --member 0 --device cpu --energy-scale 0.05 --force-scale 0.1

In ``mlmd_config_cpu.json``, use four random projections at each check.
A frame is eligible when the RMS uncertainty per component of a
Hessian-vector product exceeds 0.5 eV/Å².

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

Run one trajectory. It can finish without a selection if no frame crosses
the cutoff. The sampler computes both :ref:`curvature scores <ntk-curvature-scores>`
from the same projections. The QM task still computes only energy and forces.

.. code-block:: bash

   python -m alframework --master master_config_cpu.json --check_config
   OMP_NUM_THREADS=1 python -m alframework --master master_config_cpu.json --test_sampler

Look for ``ntk_hessian`` and ``ntk_hvp_rms`` in the trajectory metadata
under ``sampling_cpu/task-*/``. This test does not send frames to QM.

.. _water-hessian-training:

Train On Hessian Products
--------------------------

Start from a fresh copy with the :ref:`two common settings <water-hessian-setup>`. To store two
products per frame, replace ``properties_list`` in ``master_config_cpu.json``.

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

Check for ``2 products via native_hvp`` in the configuration report. Test one
label before starting the run. In ``qm_test.h5``, the ``products`` and
``directions`` datasets each have shape ``[1, 6, 2, 3]`` for one frame,
six atoms, two probes and three Cartesian components. Training reports
``HVPMAE`` and ``HVPRMSE``.

.. code-block:: bash

   python -m alframework --master master_config_cpu.json --check_config
   OMP_NUM_THREADS=1 python -m alframework --master master_config_cpu.json --test_qm
   OMP_NUM_THREADS=1 python -m alframework --master master_config_cpu.json

To use a full matrix in a separate run, replace both product entries with
``"hessian": ["H", "atomic_matrix", 1.0]``, set ``hessian.method`` to
``"native"``, remove the QM ``hessian_probes`` block and replace both ML keys
with ``"hessian_key": "H"``. See :ref:`qm-hessian-labels` for other labelers
and :ref:`hippynn-hessian-training` for the loss settings.

.. _water-hessian-updates:

Update Curvature After Each Pick
--------------------------------

Continue the run trained on products. Include Hessian rows when preparing
the basis by supplying a Hessian scale (here 0.5 eV/Å²). For a fine-tuned
model, :ref:`hippynn-ntk-rows` explains how to fit these rows
automatically.

.. code-block:: bash

   python -m alframework.ml_interfaces.hippynn.ntk_basis prepare models_cpu/model-0000 \
       --member 0 --device cpu --energy-scale 0.05 --force-scale 0.1 \
       --hessian-scale 0.5 --sketch-dim 128

In ``mlmd_config_cpu.json``, screen frames by force uncertainty in eV/Å.
Rank eligible frames by curvature uncertainty, then update the remaining
scores after each pick. With zero scoring probes the ranking reuses the
eight Hessian update projections. Use a positive scoring count if you also
want to screen on ``ntk_hvp_rms``.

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

In ``master_config_cpu.json``, raise the label budget and train again after
two new labels.

.. code-block:: json

   {
     "maximum_stored_labels": 17,
     "retraining": {"after": 2}
   }

.. code-block:: bash

   python -m alframework --master master_config_cpu.json --check_config
   OMP_NUM_THREADS=1 python -m alframework --master master_config_cpu.json

ALF chooses up to two frames per five trajectories. Follow ``selected``
in the coordinator's ``cohorts`` output. If too few frames pass the cutoff,
ALF samples further cohorts. The trajectory files under ``sampling_cpu/``
record the force scores before the coordinator makes its choices.

Before sampling with the next model, rerun the basis preparation command
with ``models_cpu/model-0001``. See :ref:`adaptive-ntk-selection` for the
ranking rules and :ref:`hessian-probe-settings` for the probe counts.
